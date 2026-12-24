import os
import tempfile
import uuid

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from langgraph.types import Command

try:  # Streamlit Community Cloud: put GOOGLE_API_KEY in the app's Secrets
    for _k in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        if _k in st.secrets:
            os.environ[_k] = st.secrets[_k]
except Exception:
    pass

from agents import MODEL_SPECS, TUNE, build_graph  # noqa: E402

st.set_page_config(page_title="Multi-Agent AutoML", layout="wide")
st.title("🤖 ML ENGINEER ")


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()
ss = st.session_state
ss.setdefault("tid", str(uuid.uuid4()))
ss.setdefault("started", False)
cfg = {"configurable": {"thread_id": ss.tid}}


def run(inp):
    with st.spinner("Agents are working…"):
        graph.invoke(inp, cfg)
    st.rerun()


# ───────── sidebar ─────────
with st.sidebar:
    st.header("1 · Input")
    up = st.file_uploader("Dataset", type=["csv", "xlsx"])
    text = st.text_area("Describe your dataset / goal", height=130, placeholder="e.g. Hospital records; predict readmission…")
    if up:
        df0 = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
        task_pref = st.radio("Task", ["Auto", "Classification", "Regression", "Unsupervised"], horizontal=True)
        unsupervised = task_pref == "Unsupervised"
        if unsupervised:
            target = None
            st.info("Unsupervised: no target column is used.")
        else:
            target = st.selectbox("Target column", df0.columns, index=len(df0.columns) - 1)
        test_size = 0.2 if unsupervised else st.slider("Test split (held out BEFORE any fitting)", 0.1, 0.5, 0.2, 0.05)
        if st.button("🚀 Start pipeline", type="primary"):
            run_dir = tempfile.mkdtemp(prefix="automl_")
            df0.to_pickle(f"{run_dir}/raw.pkl")
            ss.tid, ss.started = str(uuid.uuid4()), True
            ss.unsupervised = unsupervised
            cfg = {"configurable": {"thread_id": ss.tid}}
            run({"run_dir": run_dir, "user_text": text, "target": target, "task_pref": task_pref,
                 "test_size": test_size, "reports": []})
    st.caption("Set GOOGLE_API_KEY (Gemini) / ANTHROPIC_API_KEY / OPENAI_API_KEY so the LLM proposes strategies. "
               "Without a key the agents use rule-based proposals. You always confirm before anything is applied.")


# ───────── rendering ─────────
def render_report(r, i, expanded):
    with st.expander(f"**{r['agent']}** — {r['title']}", expanded=expanded):
        if r["text"]:
            st.markdown(r["text"])
        for img in r["images"]:
            st.image(img, use_container_width=True)
        for title, p in r["tables"]:
            st.caption(title)
            st.dataframe(pd.read_csv(p), use_container_width=True)
        if r["html"] and os.path.exists(r["html"]):
            with st.expander("Embedded profiling report"):
                components.html(open(r["html"], encoding="utf-8").read(), height=650, scrolling=True)
        for j, (label, p) in enumerate(r["files"]):
            with open(p, "rb") as f:
                st.download_button(label, f.read(), file_name=os.path.basename(p), key=f"dl_{i}_{j}")


def param_widget(spec, label, key):
    kind = spec[0]
    if kind == "int":
        return int(st.number_input(label, spec[2], spec[3], spec[1], step=1, key=key))
    if kind == "float":
        return float(st.number_input(label, float(spec[2]), float(spec[3]), float(spec[1]), step=float(spec[1]) / 10 or 0.01, format="%g", key=key))
    return st.selectbox(label, spec[2], index=spec[2].index(spec[1]), key=key)


def render_form(p):
    k = p["kind"]
    badge = lambda src: "🤖 LLM proposal" if src == "LLM" else "📏 rule-based proposal"
    if k == "preprocess":
        st.subheader(f"🧹 Preprocessing Agent · {badge(p.get('source'))} — confirm or edit")
        st.caption("All statistics (fill values, outlier bounds) are learned on the TRAINING split only and then applied to the test split.")
        with st.form("pre"):
            st.markdown("#### 1 · Missing-value imputation")
            strat = {}
            if not p["plan"]:
                st.info("No missing values in the training split (placeholders like '?', 'NA', 'null' were already converted to NaN).")
            for c, i in p["plan"].items():
                strat[c] = st.selectbox(f"`{c}` · {i['dtype']} · {i['missing']} missing ({i['pct']}%)", i["options"],
                                        index=i["options"].index(i["suggested"]), help=i["reason"], key=f"pre_{c}")
                st.caption(i["reason"])
            cc = st.checkbox("Complete case analysis (drop training rows containing a null)")
            dd = st.checkbox("Drop duplicate rows (training only)")
            st.markdown("#### 2 · Outlier detection & treatment")
            c1, c2, c3 = st.columns(3)
            iqr_k = c1.number_input("IQR factor", 0.5, 5.0, 1.5, 0.1)
            z_t = c2.number_input("Z-score threshold", 1.0, 6.0, 3.0, 0.1)
            wp = c3.number_input("Winsorization percentile (each tail)", 0.001, 0.25, 0.05, 0.005, format="%.3f")
            outs = {}
            if p["outliers"]:
                st.caption("Capping/Winsorization clip train+test using bounds learned on train. Removal drops TRAIN rows only.")
                st.dataframe(pd.DataFrame(p["outliers"]).T[["iqr_n", "z_n", "pct", "skew"]]
                             .rename(columns={"iqr_n": "IQR outliers", "z_n": "|z|>3", "pct": "IQR %"}), use_container_width=True)
            for c, i in p["outliers"].items():
                outs[c] = st.selectbox(f"`{c}` · IQR outliers {i['iqr_n']} ({i['pct']}%) · |z|>3: {i['z_n']}", i["options"],
                                       index=i["options"].index(i["suggested"]), help=i.get("reason", ""), key=f"out_{c}")
            if st.form_submit_button("Apply preprocessing", type="primary"):
                run(Command(resume={"strategies": strat, "complete_case": cc, "drop_duplicates": dd, "outliers": outs,
                                    "iqr_k": iqr_k, "z_thresh": z_t, "win_pct": wp}))
    elif k == "scale":
        st.subheader("📏 Feature Engineering Agent — scaling (optional)")
        st.info("**Nothing is scaled unless you press “Apply selected scalers”.** The dropdowns only show the proposal. "
                "Press “Skip scaling” to keep every feature in its original units.")
        with st.form("scale"):
            ans = {}
            for c, i in p["plan"].items():
                ans[c] = st.selectbox(f"`{c}` — proposed: {i['recommended']} (mean {i['mean']}, std {i['std']}, skew {i['skew']}, outliers {i['outlier_%']}%)",
                                      p["options"], index=p["options"].index(i["recommended"]), help=i["reason"], key=f"sc_{c}")
                st.caption(i["reason"])
            b1, b2 = st.columns(2)
            go = b1.form_submit_button("Apply selected scalers", type="primary")
            skip = b2.form_submit_button("Skip scaling (keep original units)")
            if go:
                run(Command(resume=ans))
            if skip:
                run(Command(resume={c: "None" for c in ans}))
    elif k == "cluster":
        st.subheader("🔍 Clustering Agent")
        with st.form("cluster"):
            chosen = st.multiselect("Algorithms", p["algorithms"], default=p["algorithms"])
            max_k = st.slider("Largest number of clusters to try (KMeans, Agglomerative)", 2, 20, 8)
            eps = st.number_input("DBSCAN eps (0 = choose automatically)", 0.0, 1000.0, 0.0, 0.1)
            ms = st.number_input("DBSCAN min_samples", 2, 100, 5)
            std = st.checkbox("Standardize all features before clustering", value=True)
            pca = st.checkbox("Reduce with PCA (keep 95% of variance)")
            if st.form_submit_button("Run clustering", type="primary"):
                if chosen:
                    run(Command(resume={"selected": chosen, "max_k": max_k, "eps": eps, "min_samples": int(ms),
                                        "standardize": std, "pca": pca}))
                else:
                    st.warning("Select at least one algorithm.")
    elif k == "select":
        st.subheader("🧬 Feature selection / extraction")
        with st.form("sel"):
            methods = ["None", "PCA (extraction)", "SelectKBest (selection)", "VarianceThreshold (selection)"]
            if ss.get("unsupervised"):
                methods.remove("SelectKBest (selection)")  # it scores features against a target
            m = st.radio("Method", methods)
            var = st.slider("PCA: variance to retain", 0.5, 0.999, 0.95)
            kk = st.number_input("SelectKBest: k", 1, max(1, p["n_features"]), min(10, p["n_features"]))
            th = st.number_input("VarianceThreshold: threshold", 0.0, 10.0, 0.0, step=0.01)
            if st.form_submit_button("Run & score", type="primary"):
                run(Command(resume={"method": m, "variance": var, "k": int(kk), "threshold": th}))
    elif k == "model":
        adv = p["advice"]
        st.subheader(f"🧠 ML Algorithm Agent — data looks **{p['nature']}**; task **{p['task']}**")
        st.info(f"{badge(adv['source'])}: {adv['why']}")
        with st.form("model"):
            c1, c2, c3, c4 = st.columns(4)
            bal = c1.checkbox("Balance classes (class_weight)", value=adv["balance"], disabled=p["task"] != "classification",
                              help=f"Train imbalance ratio = {p['imbalance']:.1f}")
            tune = c2.checkbox("Tune hyper-parameters (RandomizedSearchCV)", value=adv["tune"])
            n_iter = c3.number_input("Search candidates", 2, 50, 8)
            cvk = c4.number_input("CV folds", 2, 10, 5)
            st.caption("⭐ = proposed. When tuning is on, the search space replaces the manual values for models that have one "
                       "(the whole pipeline is re-fitted in every fold).")
            chosen = {}
            for name, spec in MODEL_SPECS[p["task"]].items():
                star = "⭐ " if name in adv["models"] else ""
                with st.expander(f"{star}{name}", expanded=name in adv["models"]):
                    on = st.checkbox("Train this model", value=name in adv["models"], key=f"on_{name}")
                    vals = {pn: param_widget(ps, pn, f"{name}_{pn}") for pn, ps in spec["params"].items()}
                    if name in TUNE[p["task"]]:
                        st.caption("Tuning space: " + ", ".join(f"{a}∈{b}" for a, b in TUNE[p["task"]][name].items()))
                    if on:
                        chosen[name] = vals
            if st.form_submit_button("Train & evaluate", type="primary"):
                if chosen:
                    run(Command(resume={"selected": chosen, "balance": bal, "tune": tune, "n_iter": int(n_iter), "cv": int(cvk)}))
                else:
                    st.warning("Select at least one model.")


# ───────── main loop ─────────
if ss.started:
    snap = graph.get_state(cfg)
    reports = snap.values.get("reports", [])
    for i, r in enumerate(reports):
        render_report(r, i, expanded=i >= len(reports) - 3)
    pending = next((t.interrupts[0].value for t in snap.tasks if t.interrupts), None)
    if pending:
        st.divider()
        render_form(pending)
    elif not snap.next:
        st.success("Pipeline complete ✅ — grab the export bundle from the Leaderboard section.")
else:
    st.info("Upload a dataset, describe it, pick the task (and a target column, unless unsupervised) and press **Start pipeline**.")