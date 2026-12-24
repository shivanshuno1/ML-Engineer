"""LangGraph multi-agent AutoML pipeline (leak-free).

  context -> eda -> pre_advice -> preprocess -> feat_advice -> feat_scale -> feat_select
          -> model_analyze -> model_ask -> model_train

* The train/test split happens FIRST (context agent). Every fitted step (imputation values,
  outlier bounds, scalers, encoders, PCA/selection) is learned on the training split only.
* The user's choices are stored as a JSON "recipe" and compiled into one sklearn Pipeline
  (pipeline_steps.build_pipeline) that is cross-validated, tuned and exported.
* Advice agents ask the LLM for per-column strategies (validated, heuristic fallback);
  the human confirms/edits through interrupt() forms.
"""
import base64
import json
import math
import operator
import os
import re
import sys
import warnings
from typing import Annotated, TypedDict

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from sklearn.base import clone
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, SGDRegressor
from sklearn.metrics import (auc, balanced_accuracy_score, classification_report, confusion_matrix,
                             accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_curve)
from sklearn.model_selection import (KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

# ═════════ pipeline steps (inlined so this project needs no extra module file) ═════════
import json
import os
import tempfile
import zipfile

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler


# ===== BEGIN pipeline_steps =====
SK_SCALERS = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler,
              "RobustScaler": RobustScaler, "MaxAbsScaler": MaxAbsScaler}


def _is_num(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def outlier_bounds(x, method, k=1.5, z=3.0, wp=0.05):
    x = x.dropna()
    if method.startswith("IQR"):
        q1, q3 = x.quantile([.25, .75]); i = q3 - q1
        return q1 - k * i, q3 + k * i
    if method.startswith("Z-score"):
        mu, sd = x.mean(), x.std()
        return mu - z * sd, mu + z * sd
    return x.quantile(wp), x.quantile(1 - wp)  # Winsorization


def filter_rows(df, target, rows):
    """Row-level cleaning applied to TRAINING data only (never to test data).
    Uses only each row's own values or bounds computed on the training frame itself."""
    d = df
    if rows.get("dup"):
        d = d.drop_duplicates()
    if rows.get("cc"):
        d = d.dropna()
    elif rows.get("drop_cols"):
        d = d.dropna(subset=[c for c in rows["drop_cols"] if c in d.columns])
    keep = pd.Series(True, index=d.index)
    p = rows.get("params", {})
    for c, m in rows.get("removal", {}).items():
        if c in d.columns and "removal" in m:
            lo, hi = outlier_bounds(d[c], m, p.get("iqr_k", 1.5), p.get("z_thresh", 3.0), p.get("win_pct", 0.05))
            keep &= ~((d[c] < lo) | (d[c] > hi)).fillna(False)
    return d.loc[keep]


class Imputer(BaseEstimator, TransformerMixin):
    """strategies: {col: mean|median|mode|constant 0|constant 'Missing'|knn|leave as is}.
    Columns with no explicit strategy get a median/mode fallback learned on the training data."""

    def __init__(self, strategies=None):
        self.strategies = strategies

    def fit(self, X, y=None):
        st = self.strategies or {}
        self.fill_, knn_cols = {}, []
        for c in X.columns:
            s, m, num = X[c], st.get(c), _is_num(X[c])
            mode = s.mode()
            md = mode.iloc[0] if len(mode) else (0 if num else "Missing")
            if m == "leave as is":
                continue
            if m == "knn" and num:
                knn_cols.append(c)
            elif m == "mean" and num:
                self.fill_[c] = float(s.mean())
            elif m == "constant 0":
                self.fill_[c] = 0
            elif m == "constant 'Missing'":
                self.fill_[c] = "Missing"
            elif m == "mode":
                self.fill_[c] = md
            else:  # median, or fallback for anything else
                self.fill_[c] = float(s.median()) if num and not np.isnan(s.median()) else md
        self.knn_cols_ = knn_cols
        self.knn_num_ = [c for c in X.columns if _is_num(X[c])] if knn_cols else []
        self.knn_ = KNNImputer().fit(X[self.knn_num_]) if knn_cols else None
        return self

    def transform(self, X):
        X = X.copy()
        if self.knn_cols_:
            Z = pd.DataFrame(self.knn_.transform(X[self.knn_num_]), columns=self.knn_num_, index=X.index)
            for c in self.knn_cols_:
                X[c] = Z[c]
        for c, v in self.fill_.items():
            if c in X.columns:
                X[c] = X[c].fillna(v)
        return X


class OutlierTreater(BaseEstimator, TransformerMixin):
    """Capping / winsorization with bounds learned on training data. (Row *removal* is done by
    filter_rows on the training set only, because a transformer cannot drop rows.)"""

    def __init__(self, methods=None, iqr_k=1.5, z_thresh=3.0, win_pct=0.05):
        self.methods, self.iqr_k, self.z_thresh, self.win_pct = methods, iqr_k, z_thresh, win_pct

    def fit(self, X, y=None):
        self.bounds_ = {c: outlier_bounds(X[c], m, self.iqr_k, self.z_thresh, self.win_pct)
                        for c, m in (self.methods or {}).items()
                        if c in X.columns and m not in (None, "none") and "removal" not in m}
        return self

    def transform(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            if c in X.columns:
                X[c] = X[c].clip(lo, hi)
        return X


class ScalerStep(BaseEstimator, TransformerMixin):
    """methods: {col: StandardScaler|MinMaxScaler|RobustScaler|MaxAbsScaler|MeanNormalization|None}"""

    def __init__(self, methods=None):
        self.methods = methods

    def fit(self, X, y=None):
        self.fitted_ = {}
        for c, m in (self.methods or {}).items():
            if c not in X.columns or m in (None, "None"):
                continue
            if m == "MeanNormalization":
                rng = float(X[c].max() - X[c].min())
                self.fitted_[c] = ("mean_norm", float(X[c].mean()), rng or 1.0)
            else:
                self.fitted_[c] = ("sk", SK_SCALERS[m]().fit(X[[c]]), None)
        return self

    def transform(self, X):
        X = X.copy()
        for c, (kind, a, b) in self.fitted_.items():
            if c in X.columns:
                X[c] = (X[c] - a) / b if kind == "mean_norm" else a.transform(X[[c]]).ravel()
        return X


class OneHot(BaseEstimator, TransformerMixin):
    """Fixed-column one-hot encoder (unknown categories -> all zeros; numeric NaN -> train median)."""

    def __init__(self, drop_first=True, max_cats=30):
        self.drop_first, self.max_cats = drop_first, max_cats

    def fit(self, X, y=None):
        self.num_ = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        self.cat_ = [c for c in X.columns if c not in self.num_]
        self.median_ = X[self.num_].astype(float).median().fillna(0) if self.num_ else pd.Series(dtype=float)
        self.cats_ = {}
        for c in self.cat_:
            vc = X[c].dropna().astype(str).value_counts().index[: self.max_cats]
            vals = sorted(vc)
            self.cats_[c] = vals[1:] if (self.drop_first and len(vals) > 1) else vals
        self.columns_ = self.num_ + [f"{c}_{v}" for c in self.cat_ for v in self.cats_[c]]
        return self

    def transform(self, X):
        out = {c: X[c].astype(float).fillna(self.median_[c]) for c in self.num_}
        for c in self.cat_:
            sv = X[c].astype(str)
            for v in self.cats_[c]:
                out[f"{c}_{v}"] = (sv == v).astype(float)
        return pd.DataFrame(out, index=X.index)[self.columns_]


class FeatureReducer(BaseEstimator, TransformerMixin):
    """PCA (extraction) | SelectKBest | VarianceThreshold | None — fitted on training data only."""

    def __init__(self, method="None", variance=0.95, k=10, threshold=0.0, task="classification"):
        self.method, self.variance, self.k, self.threshold, self.task = method, variance, k, threshold, task

    def fit(self, X, y=None):
        m = self.method
        self.keep_ = list(X.columns)
        if m.startswith("PCA"):
            self.scaler_ = StandardScaler().fit(X)
            self.pca_ = PCA(n_components=float(self.variance), svd_solver="full").fit(self.scaler_.transform(X))
        elif m.startswith("SelectKBest"):
            f = f_classif if self.task == "classification" else f_regression
            sel = SelectKBest(f, k=min(int(self.k), X.shape[1])).fit(X, y)
            self.keep_ = list(X.columns[sel.get_support()])
            self.scores_ = pd.Series(sel.scores_, index=X.columns)
        elif m.startswith("Variance"):
            vt = VarianceThreshold(float(self.threshold)).fit(X)
            if vt.get_support().any():
                self.keep_ = list(X.columns[vt.get_support()])
        return self

    def transform(self, X):
        if self.method.startswith("PCA"):
            Z = self.pca_.transform(self.scaler_.transform(X))
            return pd.DataFrame(Z, index=X.index, columns=[f"PC{i + 1}" for i in range(Z.shape[1])])
        return X[self.keep_]


def build_pipeline(recipe, task, model=None, include_reduce=True):
    """recipe -> one sklearn Pipeline: impute -> outliers -> scale -> encode -> [reduce] -> model."""
    p = recipe.get("params", {})
    steps = [("impute", Imputer(recipe.get("impute"))),
             ("outliers", OutlierTreater(recipe.get("cap"), p.get("iqr_k", 1.5), p.get("z_thresh", 3.0), p.get("win_pct", 0.05))),
             ("scale", ScalerStep(recipe.get("scale"))),
             ("encode", OneHot())]
    red = recipe.get("reduce") or {}
    if include_reduce and red.get("method", "None") != "None":
        steps.append(("reduce", FeatureReducer(task=task, **red)))
    if model is None:
        model = LogisticRegression(max_iter=2000) if task == "classification" else LinearRegression()
    steps.append(("model", model))
    return Pipeline(steps)
# ===== END pipeline_steps =====

_STEPS_HEADER = r'''"""Leak-free, picklable preprocessing steps.

Every statistic (fill values, outlier bounds, scaler params, category lists, PCA axes)
is learned in fit() and therefore only from the data the pipeline is fitted on.
`build_pipeline(recipe, ...)` assembles them into ONE sklearn Pipeline, so
cross-validation / hyper-parameter search re-fit every step inside each fold.
"""
import json
import os
import tempfile
import zipfile

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

'''


def _steps_source():
    """Source of the steps above → shipped as pipeline_steps.py inside the export bundle."""
    txt = open(os.path.abspath(__file__), encoding="utf-8").read()
    a, b = txt.index("# ===== BEGIN pipeline_steps ====="), txt.index("# ===== END pipeline_steps =====")
    return _STEPS_HEADER + "\n" + txt[a:b]


# ───────────── export bundle ─────────────
_PREDICT = '''"""Predict with the exported pipeline.  usage: python predict.py new_data.csv"""
import sys, joblib, pandas as pd
FEATURES = __FEATURES__
pipe = joblib.load("pipeline.joblib")   # needs pipeline_steps.py next to this file
df = pd.read_csv(sys.argv[1])
out = df.copy(); out["prediction"] = pipe.predict(df[FEATURES])
out.to_csv("predictions.csv", index=False); print(out.head())
'''

_TRAIN = '''"""Re-train the exported recipe from a raw CSV.  usage: python train_from_recipe.py data.csv TARGET"""
import json, sys, joblib, pandas as pd
from sklearn.model_selection import train_test_split
import sklearn.ensemble as E, sklearn.linear_model as L, sklearn.svm as V
import sklearn.neighbors as N, sklearn.tree as T, sklearn.neural_network as M
from pipeline_steps import build_pipeline, filter_rows

cfg = json.load(open("recipe.json")); recipe, task = cfg["recipe"], cfg["meta"]["task"]
ns = {}
for mod in (E, L, V, N, T, M):
    ns.update(vars(mod))
model = eval(__MODEL__, ns)
df = pd.read_csv(sys.argv[1]); target = sys.argv[2]
df = df.dropna(subset=[target])
train, test = train_test_split(df, test_size=0.2, random_state=42)
train = filter_rows(train, target, recipe["rows"])          # row cleaning: training data only
X, y = train.drop(columns=[target]), train[target]
if task == "classification":
    y = y.astype(str)
pipe = build_pipeline(recipe, task, model).fit(X, y)
joblib.dump(pipe, "pipeline_retrained.joblib")
print("score on held-out split:", pipe.score(test.drop(columns=[target]), test[target].astype(str) if task == "classification" else test[target]))
'''


def export_zip(path, pipe, recipe, meta):
    model = pipe.named_steps["model"]
    import joblib
    with tempfile.TemporaryDirectory() as d:
        joblib.dump(pipe, f"{d}/pipeline.joblib")
        json.dump({"recipe": recipe, "meta": meta}, open(f"{d}/recipe.json", "w"), indent=2, default=str)
        open(f"{d}/predict.py", "w").write(_PREDICT.replace("__FEATURES__", json.dumps(meta["features"])))
        open(f"{d}/train_from_recipe.py", "w").write(_TRAIN.replace("__MODEL__", json.dumps(" ".join(repr(model).split()))))
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in ("pipeline.joblib", "recipe.json", "predict.py", "train_from_recipe.py"):
                z.write(f"{d}/{f}", f)
            z.writestr("pipeline_steps.py", _steps_source())
    return path


# make pickles refer to "pipeline_steps.<Class>" so the export bundle can load them anywhere
for _c in (Imputer, OutlierTreater, ScalerStep, OneHot, FeatureReducer):
    _c.__module__ = "pipeline_steps"
sys.modules.setdefault("pipeline_steps", sys.modules[__name__])

warnings.filterwarnings("ignore")
MAX_PLOT_COLS = 8


class S(TypedDict, total=False):
    run_dir: str
    user_text: str
    target: str
    task_pref: str
    test_size: float
    task: str
    context: str
    imbalance: float
    id_cols: list
    raw_train_path: str   # raw training split
    raw_test_path: str    # raw test split (never used to fit anything)
    train_f_path: str     # raw training rows after row-level cleaning
    train_path: str       # current-stage processed train / test (for display + next agent)
    test_path: str
    recipe: dict
    pre_plan: dict
    out_plan: dict
    plan_source: str
    scale_plan: dict
    nature: str
    model_advice: dict
    model_choice: dict
    reports: Annotated[list, operator.add]


# ───────────────────────── helpers ─────────────────────────
def rd(p): return pd.read_pickle(p)
def safe(c): return re.sub(r"\W+", "_", str(c))[:40]


def save_stage(tr, te, out, name):
    tr.to_pickle(f"{out}/{name}_train.pkl"); te.to_pickle(f"{out}/{name}_test.pkl")
    both = tr if tr.index.equals(te.index) else pd.concat([tr.assign(_split="train"), te.assign(_split="test")])
    both.to_csv(f"{out}/{name}.csv", index=False)
    return f"{out}/{name}_train.pkl", f"{out}/{name}_test.pkl", f"{out}/{name}.csv"


def save_table(df, path):
    df.to_csv(path, index=False)
    return path


def save_fig(fig, path):
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return path


def report(agent, title, text="", images=None, tables=None, files=None, html=None):
    return {"agent": agent, "title": title, "text": text, "images": images or [],
            "tables": tables or [], "files": files or [], "html": html}


def num_cols(df, exclude=()):
    return [c for c in df.select_dtypes("number").columns if c not in exclude]


def outlier_frac(s):
    s = s.dropna()
    if len(s) < 4:
        return 0.0
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return float(((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).mean())


def features(df, t):
    return df.drop(columns=[t]) if t else df


def infer_task(df, target, pref="Auto"):
    if pref and pref != "Auto":
        return pref.lower()
    y = df[target]
    return "regression" if (pd.api.types.is_numeric_dtype(y) and y.nunique() > 15) else "classification"


def split_xy(df, t, task):
    y = df[t].astype(str) if task == "classification" else df[t].astype(float)
    return df.drop(columns=[t]), y


def get_llm():
    try:
        gkey = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if gkey:
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
                                          google_api_key=gkey, temperature=0.2)
        if os.getenv("ANTHROPIC_API_KEY"):
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"), max_tokens=900)
        if os.getenv("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-4o-mini"))
    except Exception:
        pass
    return None


def ask_llm(prompt, image=None, fallback=""):
    llm = get_llm()
    if llm is None:
        return fallback
    content = [{"type": "text", "text": prompt}]
    if image:
        b64 = base64.b64encode(open(image, "rb").read()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    try:
        out = llm.invoke([HumanMessage(content=content)]).content
        if isinstance(out, list):
            out = "".join(p.get("text", "") for p in out if isinstance(p, dict))
        return out
    except Exception as e:
        return f"{fallback}\n\n_(LLM call failed: {e})_"


def llm_json(prompt):
    """Ask the LLM for a JSON object. Returns dict, or None (no key / bad output) → caller falls back."""
    txt = ask_llm(prompt, fallback="")
    m = re.search(r"\{.*\}", txt or "", re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
        return out if isinstance(out, dict) else None
    except Exception:
        return None


def dist_plots(dfs, cols, out, prefix):
    paths = []
    for c in cols[:MAX_PLOT_COLS]:
        fig, ax = plt.subplots(len(dfs), 3, figsize=(13, 3.1 * len(dfs)), squeeze=False)
        for i, (lab, d) in enumerate(dfs.items()):
            x = d[c].dropna()
            if x.empty:
                continue
            sns.histplot(x, ax=ax[i, 0], color="#4c72b0"); ax[i, 0].set_title(f"{lab} · histogram")
            if x.nunique() > 1:
                sns.kdeplot(x, fill=True, ax=ax[i, 1], color="#55a868")
            ax[i, 1].set_title(f"{lab} · KDE")
            sns.boxplot(x=x, ax=ax[i, 2], color="#c44e52"); ax[i, 2].set_title(f"{lab} · boxplot")
        fig.suptitle(c, y=1.02, fontweight="bold")
        paths.append(save_fig(fig, f"{out}/{prefix}_{safe(c)}.png"))
    return paths


def cv_splitter(y, task, k=5):
    if task == "classification":
        k = int(max(2, min(k, y.value_counts().min())))
        return StratifiedKFold(k, shuffle=True, random_state=0)
    return KFold(k, shuffle=True, random_state=0)


def scoring_for(task): return "balanced_accuracy" if task == "classification" else "r2"


def cv_recipe_score(recipe, task, train_f, t, with_reduce):
    """Leak-free CV: the WHOLE recipe is re-fitted inside each fold."""
    X, y = split_xy(train_f, t, task)
    try:
        sc = cross_val_score(build_pipeline(recipe, task, include_reduce=with_reduce), X, y,
                             cv=cv_splitter(y, task), scoring=scoring_for(task))
        return float(sc.mean()), float(sc.std())
    except Exception:
        return float("nan"), float("nan")


# ───────────────────────── Agent 1: context + split ─────────────────────────
def detect_id_columns(df, target):
    """Columns that identify rows rather than describe them: every value unique, no gaps, and either
    text (e.g. D1, D2, ...) or a plain 0..n / 1..n integer counter or a column literally named *id*.
    One-hot encoding such a column lets the model memorise rows instead of learning from the features."""
    n, ids = len(df), []
    if n < 5:
        return ids
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        if s.isna().any() or s.nunique() != n:
            continue
        if pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            ids.append(c)
        elif pd.api.types.is_integer_dtype(s):
            steps = s.sort_values().diff().dropna()
            if (steps == 1).all() or re.search(r"(^|[^a-z])id$", str(c).lower()):
                ids.append(c)
    if len(ids) >= df.shape[1] - 1:   # never drop every feature
        return []
    return ids


def context_agent(s: S):
    out, t = s["run_dir"], s["target"]
    df = rd(f"{out}/raw.pkl")
    PH = {"?", "na", "n/a", "nan", "null", "", "-", "--"}  # hidden missing-value markers
    n_ph = 0
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        if not (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])):
            continue
        mask = df[c].notna() & df[c].astype(str).str.strip().str.lower().isin(PH)
        if mask.any():
            n_ph += int(mask.sum())
            df.loc[mask, c] = np.nan
            conv = pd.to_numeric(df[c], errors="coerce")
            if conv.notna().sum() == df[c].notna().sum():
                df[c] = conv
    if t:
        df = df.dropna(subset=[t])
    id_cols = detect_id_columns(df, t)
    if id_cols:
        df = df.drop(columns=id_cols)
    task = infer_task(df, t, s.get("task_pref", "Auto")) if t else "clustering"
    strat = df[t] if task == "classification" and df[t].value_counts().min() >= 2 else None
    if t:
        tr, te = train_test_split(df, test_size=float(s.get("test_size", 0.2)), random_state=42, stratify=strat)
    else:
        tr, te = df, df      # clustering uses every row; there is no held-out score
    raw_tr, raw_te = f"{out}/raw_train.pkl", f"{out}/raw_test.pkl"
    tr.to_pickle(raw_tr); te.to_pickle(raw_te)
    imb, imb_txt = 1.0, ""
    id_txt = (f"\n\n🆔 **Dropped identifier column(s) {', '.join(f'`{c}`' for c in id_cols)}**: every row has a unique value, so a model "
              "could only memorise rows from it.") if id_cols else ""
    if task == "classification":
        vc = tr[t].value_counts(); imb = float(vc.max() / vc.min())
        imb_txt = f"\n\nClass balance (train): {dict(vc)} → imbalance ratio **{imb:.1f}**" + (" ⚠ imbalanced" if imb >= 2.5 else "")
    goal = f"Target `{t}` → **{task}**." if t else "No target → **clustering**."
    fb = (f"**Your description:** {s.get('user_text') or '(none given)'}\n\n"
          f"{len(df)} rows × {df.shape[1]} columns. {goal}")
    prompt = (f"You are a data-science context agent. User description:\n\"{s.get('user_text')}\"\n\n"
              f"Columns/dtypes:\n{df.dtypes.astype(str).to_string()}\nTarget: {t} (task: {task}).\n"
              "In <=120 words: what the data represents, likely pitfalls (leakage, ID columns, imbalance).")
    ctx = ask_llm(prompt, fallback=fb)
    note = f"\n\nConverted **{n_ph}** placeholder value(s) ('?', 'NA', 'null', '-' …) into real missing values." if n_ph else ""
    split_note = (f"\n\n🔒 **Leak-free protocol:** data split first → **{len(tr)} train / {len(te)} test** rows. "
                  "Every imputation value, outlier bound, scaler, encoder and PCA is fitted on the training split only; "
                  "the test split is only ever *transformed*.")
    if not t:
        split_note = f"\n\n**Unsupervised run:** all {len(df)} rows are used; there is no train/test split."
    recipe = {"rows": {"dup": False, "cc": False, "drop_cols": [], "removal": {}, "params": {}},
              "params": {"iqr_k": 1.5, "z_thresh": 3.0, "win_pct": 0.05},
              "impute": {}, "cap": {}, "scale": {}, "reduce": {"method": "None"}}
    return {"task": task, "context": ctx, "imbalance": imb, "id_cols": id_cols, "raw_train_path": raw_tr, "raw_test_path": raw_te,
            "train_path": raw_tr, "test_path": raw_te, "recipe": recipe,
            "reports": [report("Context Agent", "Understanding your dataset & train/test split", ctx + note + id_txt + imb_txt + split_note)]}


# ───────────────────────── Agent 2: EDA (training split) ─────────────────────────
def eda_agent(s: S):
    df, out = rd(s["raw_train_path"]), s["run_dir"]
    nums = num_cols(df)
    summ = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values,
                         "missing": df.isna().sum().values, "missing_%": (df.isna().mean() * 100).round(2).values,
                         "unique": df.nunique().values})
    summ["outlier_%"] = [round(outlier_frac(df[c]) * 100, 2) if c in nums else None for c in df.columns]
    tbl = save_table(summ, f"{out}/eda_summary.csv")
    imgs, miss = [], summ[summ.missing > 0]
    if len(miss):
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(miss) + 1.5))
        sns.barplot(data=miss, y="column", x="missing_%", ax=ax, color="#dd8452"); ax.set_title("Missing values by column (%)")
        imgs.append(save_fig(fig, f"{out}/eda_missing.png"))
    imgs += dist_plots({"train": df}, nums, out, "eda")
    html, note = None, ""
    try:
        from ydata_profiling import ProfileReport
        ProfileReport(df, title="Profiling Report (training split)", minimal=len(df) > 20000 or df.shape[1] > 40).to_file(f"{out}/profile.html")
        html = f"{out}/profile.html"
    except Exception:
        try:
            body = ("<h1>Basic profiling report</h1><h2>Summary</h2>" + summ.to_html(index=False) +
                    "<h2>Numeric describe()</h2>" + df.describe().T.to_html())
            open(f"{out}/profile.html", "w", encoding="utf-8").write(f"<html><body style='font-family:sans-serif'>{body}</body></html>")
            html = f"{out}/profile.html"
        except Exception:
            pass
        note = "\n\n_ydata-profiling not installed for this Python version – showing a basic pandas report instead._"
    txt = (f"EDA runs on the **training split** only. **{len(miss)}** column(s) with missing values, "
           f"**{int(df.duplicated().sum())}** duplicate rows. Plots for the first {min(len(nums), MAX_PLOT_COLS)} numeric columns." + note)
    files = [("⬇ Profiling report (HTML)", html)] if html else []
    return {"reports": [report("EDA Agent", "Automatic EDA", txt, imgs, [("Column summary", tbl)], files, html)]}


# ───────────────────────── Agent 3: preprocessing ─────────────────────────
NUM_OPTS = ["mean", "median", "mode", "constant 0", "knn", "drop rows", "leave as is"]
CAT_OPTS = ["mode", "constant 'Missing'", "drop rows", "leave as is"]
OUT_OPTS = ["none", "IQR capping", "IQR removal", "Z-score capping", "Z-score removal", "Winsorization (percentile)"]


def preprocess_advice(s: S):
    df, t = rd(s["raw_train_path"]), s["target"]
    plan, oplan, prof = {}, {}, {}
    for c in df.columns[df.isna().any()]:
        n = int(df[c].isna().sum())
        if pd.api.types.is_numeric_dtype(df[c]):
            of, sk = outlier_frac(df[c]), float(df[c].skew())
            sug = "median" if (of > 0.02 or abs(sk) > 1) else "mean"
            why, opts = f"{of:.1%} outliers, skew {sk:.2f} → {sug}", NUM_OPTS
        else:
            sug, why, opts = "mode", "categorical → most frequent value", CAT_OPTS
        plan[str(c)] = {"dtype": str(df[c].dtype), "missing": n, "pct": round(100 * n / len(df), 2),
                        "suggested": sug, "reason": why, "options": opts}
        prof[str(c)] = {"dtype": str(df[c].dtype), "missing_pct": plan[str(c)]["pct"]}
    for c in num_cols(df, [t]):
        x = df[c].dropna()
        if x.nunique() <= 2 or len(x) < 4:
            continue
        q1, q3 = x.quantile([.25, .75]); i = q3 - q1
        iqr_n = int(((x < q1 - 1.5 * i) | (x > q3 + 1.5 * i)).sum())
        sd = x.std()
        z_n = int((((x - x.mean()) / sd).abs() > 3).sum()) if sd > 0 else 0
        pct = round(100 * iqr_n / len(x), 2)
        sug = "none" if pct < 5 else "Winsorization (percentile)"   # never alter data for a handful of points
        oplan[str(c)] = {"iqr_n": iqr_n, "z_n": z_n, "pct": pct, "skew": round(float(x.skew()), 2),
                         "suggested": sug, "options": OUT_OPTS, "reason": ""}
        prof.setdefault(str(c), {})["outlier_pct"] = pct
        prof[str(c)]["skew"] = oplan[str(c)]["skew"]
    src = "heuristic"
    if prof:
        prompt = (f"You are a data-preprocessing agent. Dataset: {s.get('user_text')!r}. Task: {s['task']}.\n"
                  f"Column profiles (train split): {json.dumps(dict(list(prof.items())[:40]))}\n"
                  f"For each column choose 'impute' (only if it has missing_pct>0) from numeric options {NUM_OPTS} or "
                  f"categorical options {CAT_OPTS}, and 'outlier' (numeric only) from {OUT_OPTS}, plus a 'why' (<=15 words). "
                  "Prefer median/winsorization for skewed or outlier-heavy columns. Do not remove rows unless clearly justified; prefer 'none' for outliers when they are <5% of values or may be genuine extremes. "
                  'Return ONLY JSON: {"<column>": {"impute": ..., "outlier": ..., "why": ...}}')
        prop = llm_json(prompt) or {}
        used = False
        for c, v in plan.items():
            p = prop.get(c) or {}
            if p.get("impute") in v["options"]:
                v["suggested"], v["reason"], used = p["impute"], "🤖 " + str(p.get("why", ""))[:110], True
        for c, v in oplan.items():
            p = prop.get(c) or {}
            if p.get("outlier") in OUT_OPTS:
                v["suggested"], used = p["outlier"], True
                v["reason"] = "🤖 " + str(p.get("why", ""))[:110]
        src = "LLM" if used else "heuristic"
    lines = [f"- `{c}` impute → **{v['suggested']}** ({v['reason']})" for c, v in plan.items()]
    lines += [f"- `{c}` outliers → **{v['suggested']}** ({v['iqr_n']} IQR outliers)" for c, v in oplan.items() if v["suggested"] != "none"]
    txt = f"**Proposed by the {'🤖 LLM agent' if src == 'LLM' else 'rule-based agent'}** (you confirm/edit next):\n\n" + ("\n".join(lines) or "Nothing needs fixing.")
    return {"pre_plan": plan, "out_plan": oplan, "plan_source": src,
            "reports": [report("Preprocessing Agent", "Proposed cleaning strategy", txt)]}


def preprocess_agent(s: S):
    out, t = s["run_dir"], s["target"]
    ans = interrupt({"kind": "preprocess", "plan": s["pre_plan"], "outliers": s["out_plan"], "source": s["plan_source"]})
    raw_tr, raw_te = rd(s["raw_train_path"]), rd(s["raw_test_path"])
    params = {"iqr_k": float(ans.get("iqr_k", 1.5)), "z_thresh": float(ans.get("z_thresh", 3)), "win_pct": float(ans.get("win_pct", 0.05))}
    strat, outs = ans.get("strategies", {}), ans.get("outliers", {})
    rows = {"dup": bool(ans.get("drop_duplicates")), "cc": bool(ans.get("complete_case")),
            "drop_cols": [c for c, m in strat.items() if m == "drop rows"],
            "removal": {c: m for c, m in outs.items() if "removal" in m}, "params": params}
    impute = {c: m for c, m in strat.items() if m != "drop rows"}
    cap = {c: m for c, m in outs.items() if m != "none" and "removal" not in m}
    recipe = dict(s["recipe"]); recipe.update(rows=rows, params=params, impute=impute, cap=cap)

    tr_f = filter_rows(raw_tr, t, rows)                                  # train rows only
    pre = Pipeline([("impute", Imputer(impute)), ("outliers", OutlierTreater(cap, **params))]).fit(features(tr_f, t))
    if not t:
        raw_te = tr_f
    tr_o, te_o = pre.transform(features(tr_f, t)), pre.transform(features(raw_te, t))
    if t:
        tr_o[t], te_o[t] = tr_f[t], raw_te[t]
    f_path = f"{out}/train_f.pkl"; tr_f.to_pickle(f_path)
    ptr, pte, csv = save_stage(tr_o, te_o, out, "preprocessed")

    log = []
    if rows["dup"]: log.append(f"Duplicates dropped (train): {len(raw_tr) - len(raw_tr.drop_duplicates())}")
    if rows["cc"]: log.append("Complete case analysis on the training rows (test rows are imputed, never dropped)")
    log += [f"Imputation `{c}` → {m} (value learned on train)" for c, m in impute.items() if c in s["pre_plan"]]
    log += [f"Drop training rows with null in `{c}`" for c in rows["drop_cols"]]
    for c, m in outs.items():
        if m != "none" and c in raw_tr.columns:
            lo, hi = outlier_bounds(tr_f[c], m, params["iqr_k"], params["z_thresh"], params["win_pct"])
            n = int(((tr_f[c] < lo) | (tr_f[c] > hi)).sum())
            log.append(f"Outliers `{c}` → {m}: {n} train value(s) beyond [{lo:.3g}, {hi:.3g}]" + (" (rows removed from train only)" if "removal" in m else " (bounds applied to train+test)"))
    changed = list(dict.fromkeys([c for c in s["pre_plan"] if c in num_cols(raw_tr)] + [c for c, m in outs.items() if m != "none"])) or num_cols(raw_tr, [t])
    imgs = dist_plots({"Before (train)": raw_tr, "After (train)": tr_o}, changed, out, "cmp_pre")
    txt = ("**Applied (fit on train only):**\n\n" + "\n".join(f"- {l}" for l in log) if log else "No changes selected.") + (
        f"\n\nTrain rows {len(raw_tr)} → {len(tr_o)}; test rows {len(raw_te)} → {len(te_o)}. Remaining nulls: train {int(tr_o.isna().sum().sum())}, test {int(te_o.isna().sum().sum())}.")
    return {"recipe": recipe, "train_f_path": f_path, "train_path": ptr, "test_path": pte,
            "reports": [report("Preprocessing Agent", "Cleaning result & before/after comparison", txt, imgs,
                               files=[("⬇ Download preprocessed data (CSV, has _split column)", csv)])]}


# ───────────────────────── Agent 4: feature engineering ─────────────────────────
SCALER_OPTS = ["StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "MeanNormalization", "None"]


def feature_advice(s: S):
    df, t = rd(s["train_path"]), s["target"]
    plan = {}
    for c in num_cols(df, [t]):
        x = df[c].dropna()
        if x.nunique() <= 2 or x.empty:
            continue
        mn, mx, mu, sd = float(x.min()), float(x.max()), float(x.mean()), float(x.std())
        if (mn >= 0 and mx <= 1) or (abs(mu) < 0.1 and 0.9 < sd < 1.1):
            continue
        sk, of = float(x.skew()), outlier_frac(x)
        if of > 0.05: rec, why = "RobustScaler", f"{of:.0%} IQR outliers → median/IQR scaling is robust"
        elif abs(sk) < 0.5: rec, why = "StandardScaler", f"near-symmetric (skew {sk:.2f}) → z-score"
        elif mn >= 0 and (x == 0).mean() > 0.5: rec, why = "MaxAbsScaler", "mostly zeros → preserves sparsity"
        else: rec, why = "MinMaxScaler", f"skewed (skew {sk:.2f}), few outliers → bounded rescale"
        plan[str(c)] = {"min": round(mn, 3), "max": round(mx, 3), "mean": round(mu, 3), "std": round(sd, 3),
                        "skew": round(sk, 2), "outlier_%": round(of * 100, 1), "recommended": rec, "reason": why}
    src, tbl, txt = "heuristic", None, "All numeric features already look scaled."
    if plan:
        prompt = (f"You are a feature-engineering agent. Context: {s.get('context')!r}. Task: {s['task']}. Unscaled columns: "
                  f"{json.dumps(plan)}\nChoose a scaler per column from {SCALER_OPTS} and a 'why' (<=15 words); consider "
                  'outliers, skew and that linear/SVM/KNN/MLP/PCA are scale-sensitive. Return ONLY JSON: {"<col>": {"scaler": ..., "why": ...}}')
        prop = llm_json(prompt) or {}
        for c, v in plan.items():
            p = prop.get(c) or {}
            if p.get("scaler") in SCALER_OPTS:
                v["recommended"], v["reason"], src = p["scaler"], "🤖 " + str(p.get("why", ""))[:110], "LLM"
        tdf = pd.DataFrame(plan).T.reset_index().rename(columns={"index": "column"})
        tbl = [("Unscaled columns & recommended scaler", save_table(tdf, f"{s['run_dir']}/unscaled.csv"))]
        txt = (f"**Proposed by the {'🤖 LLM agent' if src == 'LLM' else 'rule-based agent'}:**\n\n" +
               "\n".join(f"- `{c}` → **{v['recommended']}**: {v['reason']}" for c, v in plan.items()))
    return {"scale_plan": plan, "reports": [report("Feature Engineering Agent", "Unscaled columns & scaler advice", txt, tables=tbl)]}


def feature_scaling(s: S):
    out, t, plan = s["run_dir"], s["target"], s["scale_plan"]
    if not plan:
        return {}
    ans = interrupt({"kind": "scale", "plan": plan, "options": SCALER_OPTS})
    tr, te = rd(s["train_path"]), rd(s["test_path"])
    methods = {c: m for c, m in ans.items() if m != "None"}
    sc = ScalerStep(methods).fit(features(tr, t))                    # fit on train only
    tr_s, te_s = sc.transform(features(tr, t)), sc.transform(features(te, t))
    if t:
        tr_s[t], te_s[t] = tr[t], te[t]
    recipe = dict(s["recipe"]); recipe["scale"] = methods
    ptr, pte, csv = save_stage(tr_s, te_s, out, "scaled")
    cols = (list(methods) + [c for c in num_cols(tr, [t]) if c not in methods])[:2]
    imgs = []
    if len(cols) == 2:
        x, y = cols
        hue = tr[t] if s["task"] == "classification" and tr[t].nunique() <= 10 else None
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for a, d, lab in zip(ax, (tr, tr_s), ("Before scaling (train)", "After scaling (train)")):
            sns.scatterplot(x=d[x], y=d[y], hue=hue, ax=a, s=18); a.set_title(lab)
        imgs.append(save_fig(fig, f"{out}/scatter_scale.png"))
    txt = "**Scalers fitted on train, applied to train + test:** " + (", ".join(f"`{c}`→{m}" for c, m in methods.items()) or "none")
    return {"recipe": recipe, "train_path": ptr, "test_path": pte,
            "reports": [report("Feature Engineering Agent", "Scaling impact", txt, imgs, files=[("⬇ Download scaled data (CSV)", csv)])]}


def feature_selection(s: S):
    out, t, task = s["run_dir"], s["target"], s["task"]
    tr, te = rd(s["train_path"]), rd(s["test_path"])
    n_enc = OneHot().fit(tr.drop(columns=[t])).columns_
    ans = interrupt({"kind": "select", "n_features": len(n_enc), "features": [str(c) for c in n_enc][:60]})
    m = ans["method"]
    red = {"method": m, "variance": float(ans["variance"]), "k": int(ans["k"]), "threshold": float(ans["threshold"])}
    recipe = dict(s["recipe"]); recipe["reduce"] = red
    train_f = rd(s["train_f_path"])
    b_mean, b_std = cv_recipe_score({**recipe, "reduce": {"method": "None"}}, task, train_f, t, with_reduce=False)
    a_mean, a_std = cv_recipe_score(recipe, task, train_f, t, with_reduce=True)
    X, y = split_xy(tr, t, task)
    stage = Pipeline([("encode", OneHot())] + ([("reduce", FeatureReducer(task=task, **red))] if m != "None" else []))
    Xt = stage.fit_transform(X, y)                                         # fit on train only
    Xe = stage.transform(te.drop(columns=[t]))
    imgs, desc = [], f"{m}: {Xt.shape[1]} features kept of {len(n_enc)}."
    if m.startswith("PCA"):
        p = stage.named_steps["reduce"].pca_
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(range(1, len(p.explained_variance_ratio_) + 1), np.cumsum(p.explained_variance_ratio_), marker="o")
        ax.axhline(red["variance"], ls="--", c="grey"); ax.set_xlabel("components"); ax.set_ylabel("cumulative variance")
        imgs.append(save_fig(fig, f"{out}/pca_var.png"))
    elif m.startswith("SelectKBest"):
        sc = stage.named_steps["reduce"].scores_.nlargest(20)
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(sc) + 1.5)); sc.iloc[::-1].plot.barh(ax=ax); ax.set_title("Top univariate scores (train)")
        imgs.append(save_fig(fig, f"{out}/kbest.png"))
    ftr, fte = Xt.assign(**{t: y}), Xe.assign(**{t: split_xy(te, t, task)[1]})
    ptr, pte, csv = save_stage(ftr, fte, out, "features_final")
    metric = "CV balanced accuracy" if task == "classification" else "CV R²"
    res = pd.DataFrame({"stage": ["Before", "After"], "features": [len(n_enc), Xt.shape[1]],
                        metric: [f"{b_mean:.4f} ± {b_std:.4f}", f"{a_mean:.4f} ± {a_std:.4f}"]})
    txt = desc + f"\n\nScores come from 5-fold CV of the **whole recipe** (imputer → outliers → scaler → encoder → reducer → LogisticRegression/LinearRegression) re-fitted inside every fold — no leakage."
    return {"recipe": recipe, "train_path": ptr, "test_path": pte,
            "reports": [report("Feature Engineering Agent", f"Feature step: {m}", txt, imgs,
                               [("Leak-free cross-validated score", save_table(res, f"{out}/fs_scores.csv"))],
                               [("⬇ Download final feature set (CSV, has _split column)", csv)])]}


# ───────────────────────── Agent 5: ML algorithm selection ─────────────────────────
def _d(v): return None if not v else int(v)


MODEL_SPECS = {
    "classification": {
        "LogisticRegression": {"params": {"max_iter": ("int", 200, 10, 10000), "C": ("float", 1.0, 0.0001, 1000.0)}, "make": lambda p: LogisticRegression(**p)},
        "SVC": {"params": {"C": ("float", 1.0, 0.0001, 1000.0), "kernel": ("choice", "rbf", ["rbf", "linear", "poly", "sigmoid"])}, "make": lambda p: SVC(**p)},
        "KNN": {"params": {"n_neighbors": ("int", 5, 1, 100)}, "make": lambda p: KNeighborsClassifier(**p)},
        "DecisionTree": {"params": {"max_depth": ("int", 5, 0, 50)}, "make": lambda p: DecisionTreeClassifier(max_depth=_d(p["max_depth"]), random_state=0)},
        "RandomForest": {"params": {"n_estimators": ("int", 200, 10, 2000), "max_depth": ("int", 0, 0, 50)},
                         "make": lambda p: RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=_d(p["max_depth"]), random_state=0)},
        "GradientBoosting": {"params": {"n_estimators": ("int", 100, 10, 2000), "learning_rate": ("float", 0.1, 0.001, 1.0)}, "make": lambda p: GradientBoostingClassifier(random_state=0, **p)},
        "MLP": {"params": {"hidden_units": ("int", 64, 2, 512), "max_iter": ("int", 300, 10, 5000), "learning_rate_init": ("float", 0.001, 0.0001, 0.5)},
                "make": lambda p: MLPClassifier(hidden_layer_sizes=(p["hidden_units"],), max_iter=p["max_iter"], learning_rate_init=p["learning_rate_init"], random_state=0)},
    },
    "regression": {
        "LinearRegression": {"params": {}, "make": lambda p: LinearRegression()},
        "Ridge": {"params": {"alpha": ("float", 1.0, 0.0001, 1000.0)}, "make": lambda p: Ridge(**p)},
        "SGDRegressor": {"params": {"max_iter": ("int", 1000, 10, 20000), "alpha": ("float", 0.0001, 1e-6, 1.0)}, "make": lambda p: SGDRegressor(random_state=0, **p)},
        "SVR": {"params": {"C": ("float", 1.0, 0.0001, 1000.0), "kernel": ("choice", "rbf", ["rbf", "linear", "poly"])}, "make": lambda p: SVR(**p)},
        "KNN": {"params": {"n_neighbors": ("int", 5, 1, 100)}, "make": lambda p: KNeighborsRegressor(**p)},
        "RandomForest": {"params": {"n_estimators": ("int", 200, 10, 2000), "max_depth": ("int", 0, 0, 50)},
                         "make": lambda p: RandomForestRegressor(n_estimators=p["n_estimators"], max_depth=_d(p["max_depth"]), random_state=0)},
        "GradientBoosting": {"params": {"n_estimators": ("int", 100, 10, 2000), "learning_rate": ("float", 0.1, 0.001, 1.0)}, "make": lambda p: GradientBoostingRegressor(random_state=0, **p)},
        "MLP": {"params": {"hidden_units": ("int", 64, 2, 512), "max_iter": ("int", 300, 10, 5000), "learning_rate_init": ("float", 0.001, 0.5, 0.5)},
                "make": lambda p: MLPRegressor(hidden_layer_sizes=(p["hidden_units"],), max_iter=p["max_iter"], learning_rate_init=p["learning_rate_init"], random_state=0)},
    },
}
MODEL_SPECS["regression"]["MLP"]["params"]["learning_rate_init"] = ("float", 0.001, 0.0001, 0.5)

TUNE = {  # RandomizedSearchCV spaces (applied as model__<param> on the FULL pipeline)
    "classification": {
        "LogisticRegression": {"C": [0.01, 0.1, 1, 10, 100]},
        "SVC": {"C": [0.1, 1, 10, 100], "gamma": ["scale", "auto"]},
        "KNN": {"n_neighbors": [3, 5, 7, 11, 15, 21]},
        "DecisionTree": {"max_depth": [3, 5, 8, 12, None]},
        "RandomForest": {"n_estimators": [100, 200, 400], "max_depth": [None, 5, 10, 20]},
        "GradientBoosting": {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1, 0.3], "max_depth": [2, 3, 5]},
        "MLP": {"hidden_layer_sizes": [(32,), (64,), (128,), (64, 32)], "alpha": [1e-4, 1e-3, 1e-2]},
    },
    "regression": {
        "Ridge": {"alpha": [0.01, 0.1, 1, 10, 100]}, "SGDRegressor": {"alpha": [1e-5, 1e-4, 1e-3, 1e-2]},
        "SVR": {"C": [0.1, 1, 10, 100], "epsilon": [0.01, 0.1, 0.5]}, "KNN": {"n_neighbors": [3, 5, 7, 11, 15, 21]},
        "RandomForest": {"n_estimators": [100, 200, 400], "max_depth": [None, 5, 10, 20]},
        "GradientBoosting": {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1, 0.3], "max_depth": [2, 3, 5]},
        "MLP": {"hidden_layer_sizes": [(32,), (64,), (128,), (64, 32)], "alpha": [1e-4, 1e-3, 1e-2]},
    },
}


def suggest_models(task, nature):
    lin = nature == "linear"
    if task == "classification":
        return ["LogisticRegression", "SVC", "KNN"] if lin else ["RandomForest", "GradientBoosting", "MLP", "SVC"]
    return ["LinearRegression", "Ridge", "SGDRegressor"] if lin else ["RandomForest", "GradientBoosting", "MLP", "SVR"]


def model_analyze(s: S):
    out, t, task = s["run_dir"], s["target"], s["task"]
    df = rd(s["train_path"])
    X, y = split_xy(df, t, task)
    rawf = rd(s["train_f_path"]).drop(columns=[t])
    use_raw = 2 <= rawf.shape[1] <= 3 and all(pd.api.types.is_numeric_dtype(rawf[c]) and not pd.api.types.is_bool_dtype(rawf[c]) for c in rawf.columns)
    if use_raw:   # few features → show the data exactly as it is (no PCA rotation, no scaling)
        P, labels, what = rawf.values.astype(float), [str(c) for c in rawf.columns], "original features"
    else:
        Xs = StandardScaler().fit_transform(X)
        k_ = max(2, min(3, X.shape[1]))
        P = PCA(n_components=min(k_, X.shape[1])).fit_transform(Xs)
        if P.shape[1] < k_:
            P = np.c_[P, np.zeros(len(P))]
        labels, what = [f"PC{i + 1}" for i in range(P.shape[1])], "PCA projection"
    n = P.shape[1]
    idx = np.random.RandomState(0).choice(len(P), min(len(P), 3000), replace=False)
    col = pd.factorize(y)[0] if task == "classification" else y.values
    fig = plt.figure(figsize=(13, 5.5) if n == 3 else (7, 5.5))
    if n == 3:
        a3 = fig.add_subplot(121, projection="3d")
        a3.scatter(P[idx, 0], P[idx, 1], P[idx, 2], c=col[idx], cmap="viridis", s=12, alpha=.8)
        a3.set_title(f"3D {what} (train)"); a3.set_xlabel(labels[0]); a3.set_ylabel(labels[1]); a3.set_zlabel(labels[2])
    a2 = fig.add_subplot(122) if n == 3 else fig.add_subplot(111)
    sc = a2.scatter(P[idx, 0], P[idx, 1], c=col[idx], cmap="viridis", s=14, alpha=.8)
    a2.set_title(f"2D {what} (coloured by target)"); a2.set_xlabel(labels[0]); a2.set_ylabel(labels[1]); fig.colorbar(sc, ax=a2)
    img = save_fig(fig, f"{out}/nature.png")
    Xa, ya = X.iloc[idx], y.iloc[idx]
    if task == "classification":
        cv = int(min(3, ya.value_counts().min()))
        lin = cross_val_score(LogisticRegression(max_iter=2000), Xa, ya, cv=cv).mean() if cv >= 2 else np.nan
        nl = cross_val_score(RandomForestClassifier(100, random_state=0), Xa, ya, cv=cv).mean() if cv >= 2 else np.nan
        metric = "accuracy"
    else:
        lin = cross_val_score(LinearRegression(), Xa, ya, cv=3, scoring="r2").mean()
        nl = cross_val_score(RandomForestRegressor(100, random_state=0), Xa, ya, cv=3, scoring="r2").mean()
        metric = "R²"
    nature = "non-linear" if (np.isfinite(nl) and np.isfinite(lin) and nl - lin > 0.05) else "linear"
    stats = f"Linear model CV {metric}: **{lin:.3f}** · Random-forest CV {metric}: **{nl:.3f}** → data looks **{nature}**."
    fb = stats + f"\n\nTask: **{task}**. Suggested: {', '.join(suggest_models(task, nature))}."
    verdict = ask_llm(f"You see a PCA projection of a tabular dataset (target `{t}`, task {task}). {stats} In <=120 words: is the structure "
                      "linear or non-linear, are classes separable/clustered, and which algorithms would you try?", image=img, fallback=fb)
    imb = float(s.get("imbalance", 1.0))
    adv = {"models": suggest_models(task, nature), "balance": imb >= 2.5, "tune": False,
           "why": "rule-based: model family from linear-vs-RF gap" + ("; class_weight because of imbalance" if imb >= 2.5 else ""), "source": "heuristic"}
    prop = llm_json(f"Task {task}; data nature {nature}; {len(X)} train rows, {X.shape[1]} features; class imbalance ratio {imb:.1f}. "
                    f"Available models: {list(MODEL_SPECS[task])}. Pick 2-4 models to compare, whether to balance classes (classification only) and "
                    'whether hyper-parameter tuning is worthwhile. Return ONLY JSON: {"models": [...], "balance": bool, "tune": bool, "why": "<=25 words"}')
    if prop and isinstance(prop.get("models"), list):
        ms = [m for m in prop["models"] if m in MODEL_SPECS[task]]
        if ms:
            adv = {"models": ms, "balance": bool(prop.get("balance", False)) and task == "classification",
                   "tune": bool(prop.get("tune", False)), "why": "🤖 " + str(prop.get("why", ""))[:200], "source": "LLM"}
    return {"nature": nature, "model_advice": adv,
            "reports": [report("ML Algorithm Agent", "Nature of the data & model advice", stats + "\n\n" + verdict +
                               f"\n\n**Model proposal ({adv['source']}):** {', '.join(adv['models'])} · balance classes: {adv['balance']} · tune: {adv['tune']}\n\n_{adv['why']}_", [img])]}


def model_ask(s: S):
    ans = interrupt({"kind": "model", "task": s["task"], "nature": s["nature"], "advice": s["model_advice"], "imbalance": s.get("imbalance", 1.0)})
    return {"model_choice": ans}


def _roc(m, Xte, yte, path):
    try:
        classes = list(m.classes_)
        sc = np.asarray(m.predict_proba(Xte) if hasattr(m, "predict_proba") else m.decision_function(Xte))
        fig, ax = plt.subplots(figsize=(6, 5))
        if len(classes) == 2:
            s1 = sc[:, 1] if sc.ndim == 2 else sc
            fpr, tpr, _ = roc_curve(yte == classes[1], s1); a = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=2, label=f"AUC = {a:.3f} (positive class: {classes[1]})")
        else:
            Y, aucs = label_binarize(yte, classes=classes), []
            for i, c in enumerate(classes):
                if Y[:, i].sum() == 0:
                    continue
                fpr, tpr, _ = roc_curve(Y[:, i], sc[:, i]); aucs.append(auc(fpr, tpr)); ax.plot(fpr, tpr, label=f"{c} (AUC {aucs[-1]:.2f})")
            a = float(np.mean(aucs))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title(f"ROC curve — test set (AUC {a:.3f})"); ax.legend(loc="lower right", fontsize=8)
        return save_fig(fig, path), float(a)
    except Exception:
        plt.close("all")
        return None, None


def _boundary(make, X, y, path, title):
    Xs = StandardScaler().fit_transform(X)
    Z = PCA(2).fit_transform(Xs) if X.shape[1] >= 2 else np.c_[Xs, np.zeros(len(Xs))]
    idx = np.random.RandomState(0).choice(len(Z), min(len(Z), 3000), replace=False)
    Z, yc = Z[idx], pd.factorize(y.iloc[idx])[0]
    m = make().fit(Z, yc)
    xx, yy = np.meshgrid(np.linspace(Z[:, 0].min() - .5, Z[:, 0].max() + .5, 250), np.linspace(Z[:, 1].min() - .5, Z[:, 1].max() + .5, 250))
    zz = m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.contourf(xx, yy, zz, alpha=.25, cmap="viridis"); ax.scatter(Z[:, 0], Z[:, 1], c=yc, cmap="viridis", s=12, edgecolor="k", linewidth=.2)
    ax.set_title(title); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    return save_fig(fig, path)


def _recipe_txt(r):
    sc = {c: m for c, m in (r.get("scale") or {}).items() if m != "None"}
    cap = {c: m for c, m in (r.get("cap") or {}).items() if m != "none"}
    red = (r.get("reduce") or {}).get("method", "None")
    f = lambda d: ", ".join(f"`{c}`: {m}" for c, m in d.items()) or "**none**"
    return (f"**Steps applied before the model:** scaling → {f(sc)} · outlier capping → {f(cap)} · feature step → "
            f"{'**none**' if red == 'None' else red} · one-hot encoding for categorical columns")


def raw_linear_params(pipe, Xr, m):
    """Map a linear model's coefficients from the model-input space (scaled / encoded / PCA) back to the
    ORIGINAL numeric features:  w_raw = A·w,  b_raw = c·w + b  where  transform(x) ≈ x·A + c  (least squares).
    Exact for affine steps (scalers, PCA); approximate if outlier clipping bites (r2 < 1)."""
    if not hasattr(m, "coef_") or not all(pd.api.types.is_numeric_dtype(Xr[c]) and not pd.api.types.is_bool_dtype(Xr[c]) for c in Xr.columns):
        return None
    Xr = Xr.loc[~Xr.isna().any(axis=1)]          # complete rows only (imputation is not an affine map)
    if len(Xr) < Xr.shape[1] + 2:
        return None
    F = np.asarray(pipe[:-1].transform(Xr), dtype=float)
    A = np.c_[Xr.values.astype(float), np.ones(len(Xr))]
    sol = np.linalg.lstsq(A, F, rcond=None)[0]
    r2 = 1 - ((F - A @ sol) ** 2).sum() / (((F - F.mean(0)) ** 2).sum() + 1e-12)
    W = np.atleast_2d(m.coef_)
    if W.shape[1] != F.shape[1]:
        return None
    return (sol[:-1] @ W.T).T, sol[-1] @ W.T + np.atleast_1d(m.intercept_), float(r2)


def _line_txt(w, b, c0, c1):
    w, b = np.ravel(w), float(np.ravel(b)[0])
    out = f"`intercept_ = {b:.5g}`, `coef_ = {w.round(5).tolist()}`"
    if abs(w[1]) > 1e-12:
        out += f"\n\n`m = -coef[0]/coef[1] = {-w[0] / w[1]:.6g}`, `b = -intercept/coef[1] = {-b / w[1]:.6g}`"
    if abs(w[0]) > 1e-12:
        out += f"\n\nWhere the boundary crosses the {c0}-axis ({c1}=0): `{c0} = -intercept/coef[0] = {-b / w[0]:.6g}`"
        if abs(w[1]) / abs(w[0]) < 0.05:
            out += (f"\n\n⚠ The boundary is almost vertical ({c1} barely matters), so `m` and `b` are numerically unstable — they swing wildly with "
                    f"`C`, the sample and the split even though the line barely moves. Compare the {c0} crossing instead.")
    return out


def _boundary_raw(pipe, Xr, yr, Xe, ye, path, title, line=None, line2=None, line3=None):
    """Decision regions in the ORIGINAL two feature axes, using the full fitted pipeline."""
    c0, c1 = list(Xr.columns)
    allx = pd.concat([Xr, Xe])
    pad = lambda lo, hi: (lo - .05 * (hi - lo or 1), hi + .05 * (hi - lo or 1))
    (x0, x1), (y0, y1) = pad(allx[c0].min(), allx[c0].max()), pad(allx[c1].min(), allx[c1].max())
    xx, yy = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 300))
    classes = list(pipe[-1].classes_)
    zz = pd.Series(pipe.predict(pd.DataFrame({c0: xx.ravel(), c1: yy.ravel()}))).map({c: i for i, c in enumerate(classes)}).values.reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.contourf(xx, yy, zz, alpha=.2, cmap="viridis", levels=np.arange(len(classes) + 1) - .5)
    cm = lambda y_: pd.Series(y_.values).map({c: i for i, c in enumerate(classes)}).values
    ax.scatter(Xr[c0], Xr[c1], c=cm(yr), cmap="viridis", s=22, edgecolor="k", linewidth=.3, label="train")
    ax.scatter(Xe[c0], Xe[c1], c=cm(ye), cmap="viridis", s=45, marker="^", edgecolor="k", linewidth=.6, label="test")
    if line is not None:
        xs = np.array([x0, x1]); ax.plot(xs, line[0] * xs + line[1], "r--", lw=2, label=f"{c1} = {line[0]:.4g}·{c0} + {line[1]:.4g}")
    if line2 is not None:
        xs = np.array([x0, x1]); ax.plot(xs, line2[0] * xs + line2[1], "k:", lw=2, label=f"plain raw fit: {c1} = {line2[0]:.4g}·{c0} + {line2[1]:.4g}")
    if line3 is not None:
        xs = np.array([x0, x1]); ax.plot(xs, line3[0] * xs + line3[1], "g-.", lw=2, label=f"ALL rows fit: {c1} = {line3[0]:.4g}·{c0} + {line3[1]:.4g}")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xlabel(c0); ax.set_ylabel(c1); ax.set_title(title); ax.legend(loc="best", fontsize=8)
    return save_fig(fig, path)


def model_train(s: S):
    out, t, task, ch = s["run_dir"], s["target"], s["task"], s["model_choice"]
    recipe = s["recipe"]
    Xr, yr = split_xy(rd(s["train_f_path"]), t, task)       # raw training rows (after row cleaning)
    Xe, ye = split_xy(rd(s["raw_test_path"]), t, task)      # raw test rows — only ever transformed
    cv = cv_splitter(yr, task, int(ch.get("cv", 5)))
    scoring = scoring_for(task)
    rows, reports, pipes, cvs = [], [], {}, {}
    for name, params in ch["selected"].items():
        spec = MODEL_SPECS[task][name]
        est = spec["make"](params)
        if ch.get("balance") and "class_weight" in est.get_params():
            est.set_params(class_weight="balanced")
        pipe = build_pipeline(recipe, task, est)
        lines = [_recipe_txt(recipe), f"**Hyper-parameters:** `{params}`" + (" · class_weight=balanced" if ch.get("balance") and "class_weight" in est.get_params() else "")]
        if ch.get("balance") and task == "classification" and "class_weight" not in est.get_params():
            lines.append(f"⚠ Class balancing was requested, but {name} has no `class_weight` option, so it was **not** applied to this model.")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            if ch.get("tune") and name in TUNE[task]:
                grid = {f"model__{k}": v for k, v in TUNE[task][name].items()}
                size = math.prod(len(v) for v in grid.values())
                srch = RandomizedSearchCV(pipe, grid, n_iter=min(int(ch.get("n_iter", 8)), size), cv=cv, scoring=scoring, random_state=0, refit=True).fit(Xr, yr)
                pipe, cv_mean, cv_std = srch.best_estimator_, float(srch.best_score_), float(srch.cv_results_["std_test_score"][srch.best_index_])
                lines.append(f"**Tuned** (RandomizedSearchCV, {srch.n_iter} candidates, full pipeline re-fitted per fold): best `{ {k.replace('model__', ''): v for k, v in srch.best_params_.items()} }` → CV {cv_mean:.3f} (best-of-search, slightly optimistic)")
            else:
                sc = cross_val_score(pipe, Xr, yr, cv=cv, scoring=scoring)
                cv_mean, cv_std = float(sc.mean()), float(sc.std()); pipe.fit(Xr, yr)
        notes = sorted({str(x.message)[:160] for x in w})[:3]
        cvs[name] = cv_mean
        m = pipe[-1]
        Xtr_t, Xte_t = pipe[:-1].transform(Xr), pipe[:-1].transform(Xe)
        pred = m.predict(Xte_t)
        lp = raw_linear_params(pipe, Xr, m)
        raw_2d = Xr.shape[1] == 2 and all(pd.api.types.is_numeric_dtype(Xr[c]) and not pd.api.types.is_bool_dtype(Xr[c]) for c in Xr.columns)
        plain = None
        if hasattr(m, "coef_") and raw_2d and task == "classification" and not Xr.isna().any().any():
            try:
                plain = clone(m).fit(Xr, yr)     # same hyper-parameters, raw features — like fitting in a notebook
            except Exception:
                plain = None
        full = None
        if plain is not None:
            try:
                full = clone(m).fit(pd.concat([Xr, Xe]), pd.concat([yr, ye]))   # ALL rows, notebook-style reference (not for evaluation)
            except Exception:
                full = None
        pipes[name] = pipe
        joblib.dump(pipe, f"{out}/pipeline_{name}.joblib")
        imgs, tables = [], []
        it = getattr(m, "n_iter_", None)
        if it is not None:
            it = int(np.max(it)); mi = params.get("max_iter")
            lines.append(f"**Iterations/epochs used:** {it}" + (f" of max_iter={mi}" if mi else ""))
            if mi and it >= mi:
                lines.append("⚠ Hit `max_iter` – may not have converged; increase it.")
        lines += [f"⚠ {n_}" for n_ in notes]
        if task == "classification":
            acc, bacc, f1m = accuracy_score(ye, pred), balanced_accuracy_score(ye, pred), f1_score(ye, pred, average="macro")
            tr_acc = m.score(Xtr_t, yr)
            roc_img, roc_auc = _roc(m, Xte_t, ye, f"{out}/roc_{name}.png")
            rows.append({"model": name, "test_balanced_acc": round(bacc, 4), "test_accuracy": round(acc, 4), "macro_F1": round(f1m, 4),
                         "ROC_AUC": None if roc_auc is None else round(roc_auc, 4), "cv_balanced_acc": f"{cv_mean:.3f} ± {cv_std:.3f}", "train_accuracy": round(tr_acc, 4)})
            if tr_acc - acc > 0.10:
                lines.append(f"⚠ Possible overfitting: train acc {tr_acc:.2f} vs test {acc:.2f}.")
            labels = sorted(yr.unique())
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(confusion_matrix(ye, pred, labels=labels), annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
            ax.set_title(f"{name} · confusion matrix (test)"); ax.set_xlabel("predicted"); ax.set_ylabel("actual")
            imgs.append(save_fig(fig, f"{out}/cm_{name}.png"))
            if roc_img:
                imgs.append(roc_img)
            rep = pd.DataFrame(classification_report(ye, pred, output_dict=True, zero_division=0)).T.round(3).reset_index().rename(columns={"index": "class"})
            tables.append((f"{name} · classification report (test)", save_table(rep, f"{out}/rep_{name}.csv")))
            try:
                if raw_2d:   # exactly 2 original features → draw in the original axes (+ the boundary line)
                    line = None
                    if lp is not None and lp[0].shape[0] == 1 and lp[2] > 0.99 and abs(lp[0][0][1]) > 1e-12:
                        line = (-lp[0][0][0] / lp[0][0][1], -lp[1][0] / lp[0][0][1])
                    line2 = None
                    if plain is not None and plain.coef_.shape[0] == 1 and abs(plain.coef_[0][1]) > 1e-12:
                        line2 = (-plain.coef_[0][0] / plain.coef_[0][1], -plain.intercept_[0] / plain.coef_[0][1])
                    line3 = None
                    if full is not None and full.coef_.shape[0] == 1 and abs(full.coef_[0][1]) > 1e-12:
                        line3 = (-full.coef_[0][0] / full.coef_[0][1], -full.intercept_[0] / full.coef_[0][1])
                    imgs.append(_boundary_raw(pipe, Xr, yr, Xe, ye, f"{out}/bnd_{name}.png", f"{name} · decision regions (original features)", line, line2, line3))
                else:
                    imgs.append(_boundary(lambda: clone(m), Xtr_t, yr, f"{out}/bnd_{name}.png", f"{name} · decision regions (2-PC projection)"))
            except Exception:
                pass
        else:
            r2, rmse, mae = r2_score(ye, pred), mean_squared_error(ye, pred) ** .5, mean_absolute_error(ye, pred)
            rows.append({"model": name, "test_R2": round(r2, 4), "RMSE": round(rmse, 4), "MAE": round(mae, 4), "cv_R2": f"{cv_mean:.3f} ± {cv_std:.3f}"})
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            ax[0].scatter(ye, pred, s=12); lo, hi = float(min(ye.min(), pred.min())), float(max(ye.max(), pred.max()))
            ax[0].plot([lo, hi], [lo, hi], "r--"); ax[0].set_title(f"{name} · predicted vs actual (test)"); ax[0].set_xlabel("actual"); ax[0].set_ylabel("predicted")
            sns.histplot(ye - pred, kde=True, ax=ax[1]); ax[1].set_title("residuals")
            imgs.append(save_fig(fig, f"{out}/pred_{name}.png"))
        if hasattr(m, "coef_"):
            coef = np.atleast_2d(m.coef_)
            idx = list(m.classes_) if (task == "classification" and coef.shape[0] == len(m.classes_)) else ["coef"]
            cdf = pd.DataFrame(coef, index=idx, columns=Xtr_t.columns)
            cdf["intercept"] = np.atleast_1d(m.intercept_)[: len(cdf)]
            lines.append("**Intercept & coefficients — model-input space** (after scaling/encoding" + ("/PCA" if "reduce" in pipe.named_steps else "") +
                         f"; binary → positive class = `{list(m.classes_)[1] if task == 'classification' and len(m.classes_) == 2 else ''}`):\n\n```\n" +
                         f"intercept_ = {np.round(np.atleast_1d(m.intercept_), 5).tolist()}\ncoef_      = {np.round(coef, 5).tolist()}\n```")
            if lp is not None:
                Wr, br, r2f = lp
                rdf = pd.DataFrame(Wr, index=idx[: len(Wr)] if len(idx) == len(Wr) else ["coef"] * len(Wr), columns=Xr.columns)
                rdf["intercept"] = br
                tables.append((f"{name} · coefficients & intercept in ORIGINAL feature units", save_table(rdf.round(6).reset_index().rename(columns={"index": "class"}), f"{out}/coef_raw_{name}.csv")))
                lines.append("**Intercept & coefficients — ORIGINAL feature units** (what you'd get fitting on the raw columns; "
                             f"affine-map fit R² = {r2f:.4f}{'' if r2f > 0.999 else ' — approximate because outlier clipping is non-linear'}):\n\n```\n" +
                             f"intercept_ = {np.round(br, 5).tolist()}\ncoef_      = {np.round(Wr, 5).tolist()}\n```")
                if Wr.shape[0] == 1 and Wr.shape[1] == 2 and abs(Wr[0][1]) > 1e-12:
                    mm, bb = -Wr[0][0] / Wr[0][1], -br[0] / Wr[0][1]
                    c0, c1 = list(Xr.columns)
                    lines.append(f"**Decision boundary (original axes):** `m = -coef[0]/coef[1] = {mm:.6g}`, `b = -intercept/coef[1] = {bb:.6g}` → "
                                 f"`{c1} = {mm:.6g}·{c0} + {bb:.6g}`")
            tables.append((f"{name} · coefficient matrix", save_table(cdf.round(4).reset_index().rename(columns={"index": "class"}), f"{out}/coef_{name}.csv")))
            if cdf.shape[1] <= 40:
                fig, ax = plt.subplots(figsize=(max(6, .55 * cdf.shape[1]), max(2.5, .6 * len(cdf))))
                sns.heatmap(cdf.drop(columns="intercept"), annot=cdf.shape[1] <= 15, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
                ax.set_title(f"{name} · coefficients (rows = class)")
                imgs.append(save_fig(fig, f"{out}/coefh_{name}.png"))
        if plain is not None:
            pw, pb = np.atleast_2d(plain.coef_), np.atleast_1d(plain.intercept_)
            pdf = pd.DataFrame(pw, columns=Xr.columns); pdf["intercept"] = pb
            tables.append((f"{name} · PLAIN fit on raw features (notebook-style)", save_table(pdf.round(6), f"{out}/coef_plain_{name}.csv")))
            txt = (f"**Plain fit on the raw features** (same hyper-parameters, no scaling/clipping — what `LogisticRegression().fit(X, y)` gives in a notebook):\n\n"
                   f"```\nintercept_ = {np.round(pb, 5).tolist()}\ncoef_      = {np.round(pw, 5).tolist()}\n```")
            if pw.shape == (1, 2) and abs(pw[0][1]) > 1e-12:
                c0, c1 = list(Xr.columns)
                txt += f"\n`m = -coef[0]/coef[1] = {-pw[0][0] / pw[0][1]:.6g}`, `b = -intercept/coef[1] = {-pb[0] / pw[0][1]:.6g}` → `{c1} = m·{c0} + b`"
            txt += ("\n\n_Why the pipeline numbers can differ:_ L2 regularisation (`C`) is not scale-invariant, so scaling/clipping the features changes the "
                    "fitted line (strongly so on separable data). Pick scaler **None** and outliers **none** to make them identical.")
            if full is not None and full.coef_.shape == (1, 2):
                c0, c1 = list(Xr.columns)
                txt += (f"\n\n**Same hyper-parameters fitted on ALL {len(Xr) + len(Xe)} rows (no train/test split — this is what a notebook `LogisticRegression().fit(X, y)` on the whole file gives):**\n\n"
                        + _line_txt(full.coef_, full.intercept_, c0, c1))
            lines.append(txt)
        if hasattr(m, "feature_importances_"):
            fi = pd.Series(m.feature_importances_, index=Xtr_t.columns).nlargest(15)
            fig, ax = plt.subplots(figsize=(6, .3 * len(fi) + 1.5)); fi.iloc[::-1].plot.barh(ax=ax); ax.set_title(f"{name} · feature importance")
            imgs.append(save_fig(fig, f"{out}/fi_{name}.png"))
        if hasattr(m, "loss_curve_"):
            fig, ax = plt.subplots(figsize=(5, 3.5)); ax.plot(m.loss_curve_); ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title(f"{name} · training loss")
            imgs.append(save_fig(fig, f"{out}/loss_{name}.png"))
        reports.append(report("ML Algorithm Agent", f"Model: {name}", "\n\n".join(lines), imgs, tables,
                              [(f"⬇ {name} fitted pipeline (.joblib)", f"{out}/pipeline_{name}.joblib")]))
    res = pd.DataFrame(rows)
    key = "test_balanced_acc" if task == "classification" else "test_R2"
    res["_cv"] = res["model"].map(cvs)
    res = res.sort_values("_cv", ascending=False).drop(columns="_cv")   # pick by CV, so the test set stays an unbiased final check
    best = res.iloc[0]["model"]
    meta = {"task": task, "target": t, "features": list(Xr.columns), "best_model": best, "metrics": res.iloc[0].to_dict(),
            "classes": sorted(yr.unique()) if task == "classification" else None}
    zpath = export_zip(f"{out}/export_{best}.zip", pipes[best], recipe, meta)
    summ = ask_llm(f"Task {task}, data nature {s['nature']}. Held-out test results (leak-free, 5-fold CV on train alongside):\n{res.to_string(index=False)}\n"
                   "In <=100 words say which model is best, whether over/under-fitting is visible, and next steps.",
                   fallback=f"Best model by cross-validation: **{best}** (held-out test {key} = {res.iloc[0][key]}).")
    head = report("ML Algorithm Agent", "Leaderboard & export", summ +
                  "\n\nModels are **ranked by cross-validation on the training split**, so the untouched test split stays an unbiased final check (it is reported, never used to choose). "
                  "Test metrics come from pushing it through the fitted pipeline; CV columns come from re-fitting the whole pipeline per fold.",
                  tables=[("Model comparison", save_table(res, f"{out}/leaderboard.csv"))],
                  files=[(f"⬇ Export bundle for best model ({best}): pipeline.joblib + pipeline_steps.py + predict.py + train_from_recipe.py + recipe.json", zpath)])
    return {"reports": [head] + reports}


# ───────────────────────── unsupervised: clustering ─────────────────────────
CLUSTER_ALGOS = ["KMeans", "Agglomerative", "DBSCAN"]


def cluster_ask(s: S):
    ans = interrupt({"kind": "cluster", "algorithms": CLUSTER_ALGOS})
    return {"model_choice": ans}


def cluster_train(s: S):
    out, ch = s["run_dir"], s["model_choice"]
    raw = rd(s["train_f_path"])                                # original units, for cluster profiles
    X = OneHot(drop_first=False).fit_transform(rd(s["train_path"]))
    X = X.loc[:, X.nunique() > 1]
    if X.shape[1] == 0 or len(X) < 4:
        raise ValueError("Clustering needs at least 4 rows and one column that varies.")
    Z = StandardScaler().fit_transform(X) if ch.get("standardize", True) else X.values.astype(float)
    if np.isnan(Z).any():
        raise ValueError("Missing values remain. Choose an imputation method instead of 'leave as is'.")
    if ch.get("pca") and Z.shape[1] > 2:
        Z = PCA(n_components=0.95, svd_solver="full").fit_transform(Z)

    def score(lab):
        keep = lab != -1                                       # DBSCAN noise is not a cluster
        k = len(set(lab[keep]))
        if k < 2 or k >= keep.sum():
            return None
        A, l = Z[keep], lab[keep]
        return (k, float(silhouette_score(A, l, sample_size=min(len(l), 5000), random_state=0)),
                float(davies_bouldin_score(A, l)), float(calinski_harabasz_score(A, l)))

    runs, notes = [], []
    ks = range(2, min(int(ch.get("max_k", 8)), len(Z) - 1) + 1)
    for name in ch["selected"]:
        if name == "KMeans":
            runs += [(name, f"k={k}", KMeans(k, n_init=10, random_state=0).fit_predict(Z)) for k in ks]
        elif name == "Agglomerative":
            if len(Z) > 10000:
                notes.append("Agglomerative skipped: it needs too much memory above 10,000 rows.")
                continue
            runs += [(name, f"k={k}", AgglomerativeClustering(k).fit_predict(Z)) for k in ks]
        else:
            m = int(ch.get("min_samples", 5))
            d = NearestNeighbors(n_neighbors=min(m, len(Z))).fit(Z).kneighbors(Z)[0][:, -1]
            eps = float(ch.get("eps", 0)) or float(np.quantile(d, 0.9)) or 0.5
            runs.append((name, f"eps={eps:.3g}, min_samples={m}", DBSCAN(eps=eps, min_samples=m).fit_predict(Z)))
    rows, labels = [], []
    for name, setting, lab in runs:
        sc = score(lab)
        if sc:
            rows.append({"model": name, "setting": setting, "clusters": sc[0], "silhouette": round(sc[1], 4),
                         "davies_bouldin": round(sc[2], 4), "calinski_harabasz": round(sc[3], 1),
                         "noise_rows": int((lab == -1).sum())})
            labels.append(lab)
    if not rows:
        return {"reports": [report("Clustering Agent", "Leaderboard & export",
                "No run produced at least 2 clusters. Try KMeans, or change the DBSCAN settings. " + " ".join(notes))]}
    res = pd.DataFrame(rows).sort_values("silhouette", ascending=False)
    best, lab = res.iloc[0], labels[res.index[0]]

    P = PCA(2).fit_transform(Z) if Z.shape[1] >= 2 else np.c_[Z, np.zeros(len(Z))]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sc = ax.scatter(P[:, 0], P[:, 1], c=lab, cmap="viridis", s=14)
    ax.set_title(f"{best['model']} ({best['setting']}) - 2D view"); fig.colorbar(sc, ax=ax, label="cluster (-1 = noise)")
    img = save_fig(fig, f"{out}/clusters.png")

    labelled = raw.assign(cluster=lab)
    csv = save_table(labelled, f"{out}/clustered.csv")
    g = labelled.groupby("cluster")
    prof = g.size().to_frame("rows")
    nums = [c for c in num_cols(raw) if c != "cluster"]
    if nums:
        prof = prof.join(g[nums].mean().round(3))
    for c in [c for c in raw.columns if c not in nums]:
        prof[f"{c} (most common)"] = g[c].agg(lambda v: v.mode().iloc[0] if len(v.mode()) else None)
    txt = (f"Best by silhouette: **{best['model']}** ({best['setting']}), {best['clusters']} clusters, silhouette {best['silhouette']}. "
           "Silhouette ranges from -1 to 1, higher is better; check the cluster profiles make sense too. " + " ".join(notes))
    return {"reports": [report("Clustering Agent", "Leaderboard & export", txt, [img],
                               [("Model comparison", save_table(res, f"{out}/leaderboard.csv")),
                                ("Cluster profiles", save_table(prof.reset_index(), f"{out}/profiles.csv"))],
                               [("⬇ Download data with cluster labels (CSV)", csv)])]}


# ───────────────────────── graph ─────────────────────────
def build_graph():
    g = StateGraph(S)
    order = [("context", context_agent), ("eda", eda_agent), ("pre_advice", preprocess_advice), ("preprocess", preprocess_agent),
             ("feat_advice", feature_advice), ("feat_scale", feature_scaling), ("feat_select", feature_selection),
             ("model_analyze", model_analyze), ("model_ask", model_ask), ("model_train", model_train)]
    for n, f in order:
        g.add_node(n, f)
    g.add_edge(START, order[0][0])
    g.add_node("cluster_ask", cluster_ask)
    g.add_node("cluster_train", cluster_train)
    for (a, _), (b, _) in zip(order, order[1:]):
        if a != "feat_scale":
            g.add_edge(a, b)
    g.add_conditional_edges("feat_scale", lambda s: "cluster_ask" if s["task"] == "clustering" else "feat_select",
                            ["cluster_ask", "feat_select"])
    g.add_edge("cluster_ask", "cluster_train")
    g.add_edge("cluster_train", END)
    g.add_edge(order[-1][0], END)
    return g.compile(checkpointer=MemorySaver())