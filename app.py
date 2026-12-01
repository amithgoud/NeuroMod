"""Local Streamlit reader for locally generated NeuroMod artifacts."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from neuromod.config import FACTORS

st.set_page_config(page_title="NeuroMod", layout="wide")
st.title("NeuroMod")
profile = st.sidebar.selectbox("Experiment design", ["smoke", "pilot", "full", "reduced"], index=2)
page = st.sidebar.radio("Page", ["Overview", "Experiments", "Phase 1", "Phase 2", "Predictor", "SDG and conclusions"])
root = Path("artifacts") / profile
st.header(page)

if page == "Overview":
    st.write("A PyTorch classifier learns a controlled synthetic task under static modulation. "
             "Its measured validation loss becomes the target for a separate regression model. "
             "The feature gate uses known distractors and the learning multiplier scales the SGD learning rate.")
elif page == "SDG and conclusions":
    st.write("SDG 9 relevance is indirect through reproducible research into adaptive systems. "
             "Benchmark results apply to the controlled synthetic task.")
    if (root / "report.md").exists():
        st.download_button("Download report", (root / "report.md").read_bytes(), f"neuromod-{profile}.md")
elif not (root / "runs.csv").exists():
    st.info(f"Generate measured runs with python -m neuromod.cli experiment --config configs/{profile}.yaml")
elif page == "Experiments":
    runs = pd.read_csv(root / "runs.csv")
    for factor in FACTORS:
        levels = sorted(runs[factor].unique())
        chosen = st.multiselect(factor, levels, default=levels)
        runs = runs.loc[runs[factor].isin(chosen)]
    st.dataframe(runs)
    if not runs.empty:
        chosen = st.selectbox("Learning curve run", runs.run_id, format_func=lambda value: value[:12])
        curves = pd.read_csv(root / "curves.csv").query("run_id == @chosen")
        if not curves.empty:
            st.line_chart(curves.set_index("epoch")[["train_loss", "val_loss"]])
        else:
            st.info("No learning curve was recorded for this run.")
    if (root / "figures/baseline.png").exists():
        st.image(str(root / "figures/baseline.png"), caption="Matched baseline contrasts on development configurations")
elif not (root / "tables/analysis_status.json").exists():
    analysis_profile = "full" if profile == "reduced" else profile
    st.info(f"Run python -m neuromod.cli analyze --profile {analysis_profile} --output-dir {root.as_posix()}")
elif page in {"Phase 1", "Phase 2"}:
    st.caption(json.loads((root / "tables/analysis_status.json").read_text(encoding="utf-8"))["status"])
    names = (["descriptive", "coefficients", "ols_summary", "diagnostics", "bootstrap_intervals"] if page == "Phase 1"
             else ["cv_metrics", "holdout_metrics", "holdout_by_noise", "feature_selection", "permutation_importance"])
    for name in names:
        file = root / "tables" / (name + ".csv")
        if file.exists():
            st.subheader(name.replace("_", " ").capitalize())
            st.dataframe(pd.read_csv(file))
    for file in sorted((root / "figures").glob("*.png")):
        if (page == "Phase 2") == (file.stem == "holdout"):
            st.image(str(file))
else:
    meta_path = root / "models/metadata.json"
    if not meta_path.exists():
        st.info("Fit a surrogate using a completed pilot or full profile.")
        st.stop()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    grid = pd.DataFrame(meta["observed_grid"])
    st.caption(f"{meta['model']} · {meta['profile']} · {meta['train_runs']} fitting runs · "
               f"Grouped CV RMSE {meta['cv_rmse']:.5f}")
    values = {}
    for factor in FACTORS:
        low, high = float(grid[factor].min()), float(grid[factor].max())
        values[factor] = st.slider(factor, low, high, low, step=.001) if low < high else low
    import numpy as np

    def prediction(row, label):
        if any(not grid[key].min() <= value <= grid[key].max() for key, value in row.items()):
            st.warning(f"{label} lies outside the fitted factor ranges.")
            return
        observed = np.isclose(grid[list(FACTORS)], [row[key] for key in FACTORS]).all(axis=1).any()
        model = joblib.load(root / "models/winner.joblib")
        value = model.predict(pd.DataFrame([row], columns=FACTORS))[0]
        st.metric(label, f"{value:.5f}")
        if not observed:
            st.caption("Interpolation within fitted factor ranges.")

    prediction(values, "Predicted final validation loss")
    prediction(dict(values, gain=1, attention_suppression=0, learning_multiplier=1),
               "Predicted neutral baseline at the same noise")
