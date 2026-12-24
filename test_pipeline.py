import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import joblib, numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.linear_model import LogisticRegression
from agents import Imputer, OutlierTreater, ScalerStep, OneHot, build_pipeline
from benchmark import run_pipeline


def test_imputer_uses_only_fit_data():
    tr = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0]}); te = pd.DataFrame({"a": [np.nan, 1000.0]})
    imp = Imputer({"a": "mean"}).fit(tr)
    assert imp.transform(te)["a"].iloc[0] == 2.0           # train mean, not influenced by test's 1000


def test_scaler_and_outlier_bounds_come_from_train():
    tr = pd.DataFrame({"a": np.arange(100.0)}); te = pd.DataFrame({"a": [10_000.0]})
    assert ScalerStep({"a": "MinMaxScaler"}).fit(tr).transform(te)["a"].iloc[0] > 50   # not squashed to 1 by test data
    assert OutlierTreater({"a": "IQR capping"}).fit(tr).transform(te)["a"].iloc[0] < 200


def test_onehot_unknown_category_and_fixed_columns():
    enc = OneHot().fit(pd.DataFrame({"c": ["x", "y", "z"], "n": [1., 2., 3.]}))
    out = enc.transform(pd.DataFrame({"c": ["w"], "n": [np.nan]}))
    assert list(out.columns) == enc.columns_ and out.iloc[0].sum() == 2.0   # median(n) + zero dummies


def test_pipeline_pickle_roundtrip(tmp_path):
    d = load_breast_cancer(as_frame=True).frame; X, y = d.drop(columns="target"), d["target"].astype(str)
    recipe = {"scale": {c: "StandardScaler" for c in X.columns}, "impute": {}, "cap": {}, "reduce": {"method": "PCA (extraction)", "variance": 0.9}}
    p = build_pipeline(recipe, "classification", LogisticRegression(max_iter=500)).fit(X, y)
    joblib.dump(p, tmp_path / "p.joblib"); assert (joblib.load(tmp_path / "p.joblib").predict(X) == p.predict(X)).all()


def test_end_to_end_binary_with_hidden_missing_and_export():
    d = load_breast_cancer(as_frame=True).frame
    d.loc[::17, "mean radius"] = np.nan; d["noise"] = d["mean area"].astype(str); d.loc[::23, "noise"] = "?"
    res = run_pipeline(d, "target", models=["LogisticRegression", "RandomForest"])
    lb = pd.read_csv(f"{res['run_dir']}/leaderboard.csv")
    assert lb["test_balanced_acc"].min() > 0.85 and (lb["ROC_AUC"] > 0.9).all()
    assert any(f.endswith(".zip") for r in res["reports"] for _, f in r["files"])


def test_plain_fit_matches_pipeline_when_no_scaling():
    X, y = make_classification(n_samples=100, n_features=2, n_informative=1, n_redundant=0, n_clusters_per_class=1, random_state=41, hypercube=False, class_sep=30)
    df = pd.DataFrame(X, columns=["f1", "f2"]); df["target"] = y
    res = run_pipeline(df, "target", models=["LogisticRegression"], overrides={"scale": {"f1": "None", "f2": "None"}})
    tr = pd.read_pickle(res["state"]["train_f_path"])
    lor = LogisticRegression(max_iter=200).fit(tr[["f1", "f2"]], tr["target"].astype(str))
    raw = pd.read_csv(f"{res['run_dir']}/coef_raw_LogisticRegression.csv")
    np.testing.assert_allclose(raw[["f1", "f2"]].values[0], lor.coef_[0], atol=1e-3)

# ───────────── tests for the later improvements ─────────────
from agents import detect_id_columns

PLAY_TENNIS = pd.DataFrame({
    "day": [f"D{i}" for i in range(1, 15)],
    "outlook": ["sunny", "sunny", "overcast", "rain", "rain", "rain", "overcast", "sunny", "sunny", "rain", "sunny", "overcast", "overcast", "rain"],
    "temperature": ["hot", "hot", "hot", "mild", "cool", "cool", "cool", "mild", "cool", "mild", "mild", "mild", "hot", "mild"],
    "humidity": ["high", "high", "high", "high", "normal", "normal", "normal", "high", "normal", "normal", "normal", "high", "normal", "high"],
    "wind": ["weak", "strong", "weak", "weak", "weak", "strong", "strong", "weak", "weak", "weak", "strong", "strong", "weak", "strong"],
    "play": ["no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", "yes", "yes", "yes", "yes", "no"],
})


def test_detect_id_columns():
    assert detect_id_columns(PLAY_TENNIS, "play") == ["day"]
    num = pd.DataFrame({"row": range(1, 21), "x": np.random.RandomState(0).randn(20), "target": [0, 1] * 10})
    assert detect_id_columns(num, "target") == ["row"]                       # 1..n counter
    cont = pd.DataFrame({"x": np.random.RandomState(0).randn(20), "target": [0, 1] * 10})
    assert detect_id_columns(cont, "target") == []                           # a continuous feature is never an ID
    only_id = pd.DataFrame({"name": list("abcdefgh"), "target": [0, 1] * 4})
    assert detect_id_columns(only_id, "target") == []                        # never drop every feature


def test_play_tennis_end_to_end_drops_day_and_ranks_by_cv():
    res = run_pipeline(PLAY_TENNIS, "play", models=["LogisticRegression", "DecisionTree"])
    assert res["state"]["id_cols"] == ["day"]
    assert "day" not in pd.read_pickle(res["state"]["train_f_path"]).columns
    lb = pd.read_csv(f"{res['run_dir']}/leaderboard.csv")
    cv_means = lb["cv_balanced_acc"].str.split(" ").str[0].astype(float)
    assert cv_means.iloc[0] == cv_means.max()                                # top row = best CV score, not best test score
    assert "_cv" not in lb.columns


def test_balance_request_warns_when_model_cannot_use_it():
    d = load_breast_cancer(as_frame=True).frame
    d = pd.concat([d[d.target == 1], d[d.target == 0].head(40)])             # imbalanced
    res = run_pipeline(d, "target", models=["KNN"], overrides={"model": {
        "selected": {"KNN": {"n_neighbors": 5}}, "balance": True, "tune": False, "n_iter": 4, "cv": 3}})
    assert any("was **not** applied" in r["text"] for r in res["reports"])