"""Headless runner (auto-accepts every agent proposal). Used by tests and for benchmarks.
    python benchmark.py            # prints a markdown results table for 3 built-in datasets
"""
import tempfile
import uuid

import pandas as pd
from langgraph.types import Command

from agents import MODEL_SPECS, build_graph


def run_pipeline(df, target, text="", test_size=0.2, task_pref="Auto", select="None", tune=False,
                 models=None, cv=5, overrides=None):
    """Drive the LangGraph pipeline without a UI. `overrides` may hold per-kind resume dicts."""
    overrides = overrides or {}
    run_dir = tempfile.mkdtemp(prefix="automl_")
    df.to_pickle(f"{run_dir}/raw.pkl")
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    g.invoke({"run_dir": run_dir, "user_text": text, "target": target, "task_pref": task_pref,
              "test_size": test_size, "reports": []}, cfg)
    for _ in range(50):                      # a run has ~4 questions; never loop forever
        snap = g.get_state(cfg)
        p = next((t.interrupts[0].value for t in snap.tasks if t.interrupts), None)
        if p is None:
            return {"run_dir": run_dir, "state": snap.values, "reports": snap.values["reports"]}
        k = p["kind"]
        if k == "preprocess":
            r = {"strategies": {c: i["suggested"] for c, i in p["plan"].items()}, "complete_case": False, "drop_duplicates": False,
                 "outliers": {c: i["suggested"] for c, i in p["outliers"].items()}, "iqr_k": 1.5, "z_thresh": 3.0, "win_pct": 0.05}
        elif k == "scale":
            r = {c: i["recommended"] for c, i in p["plan"].items()}
        elif k == "select":
            r = {"method": select, "variance": 0.95, "k": 5, "threshold": 0.0}
        elif k == "cluster":
            r = {"selected": models or p["algorithms"]}   # other settings use their defaults
        else:
            sel = models or p["advice"]["models"]
            r = {"selected": {m: {pn: ps[1] for pn, ps in MODEL_SPECS[p["task"]][m]["params"].items()} for m in sel},
                 "balance": p["advice"]["balance"], "tune": tune, "n_iter": 6, "cv": cv}
        r = overrides.get(k, r)
        g.invoke(Command(resume=r), cfg)
    raise RuntimeError("pipeline kept asking questions (more than 50 interrupts)")


if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
    rows = []
    for name, loader, tgt in [("breast_cancer (binary)", load_breast_cancer, "target"), ("wine (3-class)", load_wine, "target"),
                              ("diabetes (regression)", load_diabetes, "target")]:
        d = loader(as_frame=True).frame
        res = run_pipeline(d, tgt, text=name, tune=False)
        lb = pd.read_csv(f"{res['run_dir']}/leaderboard.csv").iloc[0].to_dict()
        rows.append({"dataset": name, **lb})
    table = pd.DataFrame(rows)
    try:
        print(table.to_markdown(index=False))
    except ImportError:            # `tabulate` is optional
        print(table.to_string(index=False))