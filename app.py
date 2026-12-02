"""Local research dashboard for the measured NeuroMod experiments."""
import json
from pathlib import Path
from threading import Lock

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from neuromod.config import FACTORS
from neuromod.prediction import support

st.set_page_config(page_title="NeuroMod | Research dashboard", layout="wide")

PAGES = ("Project Overview", "Neural Modulation Simulator", "Dataset Explorer",
         "Statistical Analysis", "Machine Learning Comparison", "Performance Predictor",
         "Research Findings and Conclusions")
LABELS = dict(zip(FACTORS, ("Activation gain", "Attention suppression", "Learning-rate multiplier", "Distractor noise SD")))
TARGET = "final_val_loss"


@st.cache_data
def read_csv(path, stamp):
    return pd.read_csv(path)


@st.cache_resource
def load_model(path, stamp):
    return joblib.load(path)


@st.cache_resource
def training_lock():
    return Lock()


def table(name):
    path = root / name
    if path.is_file() and path.stat().st_size:
        try:
            return read_csv(path, path.stat().st_mtime_ns)
        except pd.errors.EmptyDataError:
            pass
    return pd.DataFrame()


def metadata(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def show_table(name, title):
    data = table(name)
    if not data.empty:
        st.subheader(title)
        st.dataframe(data, hide_index=True, width="stretch")
    return data


def figure(name, caption=None):
    path = root / "figures" / (name + ".png")
    if path.is_file():
        st.image(str(path), caption=caption)


def download(name, label):
    path = root / name
    if path.is_file():
        st.download_button(label, path.read_bytes(), file_name=path.name,
                           mime="text/csv" if path.suffix == ".csv" else "text/markdown")


def workflow():
    st.graphviz_chart("""
    digraph {
      rankdir=LR
      node [shape=box, style="rounded,filled", fillcolor="#DDEEF6", color="#39839C"]
      Benchmark -> "Model A: classifier" -> "Measured runs" -> "Model B: regression"
    }
    """)


def predictor(simulator=False):
    cfg = manifest["config"]
    model_path = root / "models/winner.joblib"
    meta = metadata(root / "models/metadata.json")
    status = metadata(root / "tables/analysis_status.json")
    ready = bool(meta and model_path.is_file() and status.get("status") == "Completed")
    controls = st.columns(2)
    settings = {}
    for i, factor in enumerate(FACTORS):
        levels = sorted(cfg[factor])
        default = dict(gain=1.0, attention_suppression=0.0, learning_multiplier=1.0, noise_std=0.0)[factor]
        with controls[i % 2]:
            if simulator:
                settings[factor] = st.select_slider(LABELS[factor], options=levels,
                                                    value=default if default in levels else levels[0])
            elif levels[0] < levels[-1]:
                settings[factor] = st.slider(LABELS[factor], float(levels[0]), float(levels[-1]),
                                             float(default if default in levels else levels[0]), .01)
            else:
                settings[factor] = levels[0]
                st.caption(f"{LABELS[factor]} fixed at {levels[0]:g}")

    if simulator:
        st.latex(r"20 \\to 64 \\to 32 \\to 2")
        st.latex(r"h=\\tanh(g(Wx+b)),\\quad x'_D=(1-s)(x_D+\\sigma Z),\\quad \\eta_{eff}=\\eta m")
        first, second = st.columns(2)
        first.metric("Effective SGD step size", f"{cfg['base_lr'] * settings['learning_multiplier']:.4f}")
        second.metric("Distractor signal retained", f"{1 - settings['attention_suppression']:.0%}")
        z = np.linspace(-3, 3, 200)
        st.line_chart(pd.DataFrame({"Preactivation": z, "Selected gain": np.tanh(settings["gain"] * z),
                                     "Neutral gain": np.tanh(z)}).set_index("Preactivation"))
        st.caption("Activation function illustration")
    if ready:
        st.subheader("Surrogate estimates")
        st.caption(f"{meta['model']} · {meta['train_runs']} development runs · grouped CV RMSE {meta['cv_rmse']:.5f}")
        grid = pd.DataFrame(meta["observed_grid"])[list(FACTORS)]
        model = load_model(model_path, model_path.stat().st_mtime_ns)
        neutral = dict(settings, gain=1.0, attention_suppression=0.0, learning_multiplier=1.0)
        for box, label, row in zip(st.columns(2), ("Predicted validation loss", "Predicted neutral at same noise"),
                                   (settings, neutral)):
            position = support(grid, [row[key] for key in FACTORS])
            if position == "Extrapolation":
                box.warning(f"{label} is outside joint development support.")
            else:
                value = model.predict(pd.DataFrame([row], columns=FACTORS))[0]
                box.metric(label, f"{value:.5f}")
                box.caption(position)
    else:
        st.info("Surrogate estimates are available after a completed analysis with a fitted model.")
    if simulator:
        st.subheader("Measured classifier runs")
        matching = runs.loc[runs.status.eq("success")]
        for col, value in settings.items():
            matching = matching.loc[np.isclose(matching[col], value)]
        if matching.empty:
            st.info("There are no successful measured runs for this setting in the selected design.")
            return
        seed = st.selectbox("Training seed", sorted(matching.seed.unique()))
        run = matching.loc[matching.seed.eq(seed)].iloc[0]
        baseline = runs.loc[runs.seed.eq(seed) & runs.noise_std.eq(run.noise_std)
                            & runs.gain.eq(1) & runs.attention_suppression.eq(0)
                            & runs.learning_multiplier.eq(1) & runs.status.eq("success")]
        st.metric("Measured final validation loss", f"{run.final_val_loss:.5f}")
        curves = table("curves.csv")
        if not curves.empty:
            selected = curves.loc[curves.run_id.eq(run.run_id)].set_index("epoch")
            lines = selected[["train_loss", "val_loss"]].rename(
                columns={"train_loss": "Selected train", "val_loss": "Selected validation"})
            if not baseline.empty:
                neutral_curve = curves.loc[curves.run_id.eq(baseline.iloc[0].run_id)].set_index("epoch")
                lines["Matched neutral validation"] = neutral_curve.val_loss
            st.line_chart(lines, x_label="Epoch", y_label="Cross entropy")
        with st.expander("Train a small demonstration classifier"):
            st.caption("This local demo uses 600 regenerated examples and five epochs. Its curve is measured "
                       "during the demo and stays separate from the experiment artifacts.")
            signature = (profile, seed, *settings.values())
            if st.button("Train demo classifier"):
                import torch

                from neuromod.data import benchmark
                from neuromod.train import train

                demo = dict(cfg, examples=600, epochs=5, data_seed=2027, device="cpu")
                with training_lock(), st.spinner("Training on CPU"):
                    torch.set_num_threads(1)
                    _, history, _ = train(demo, dict(settings, seed=int(seed), run_id="demo"),
                                          benchmark(demo["examples"], demo["data_seed"]))
                st.session_state["demo_trace"] = signature, history
            saved = st.session_state.get("demo_trace")
            if saved and saved[0] == signature:
                trace = pd.DataFrame(saved[1]).set_index("epoch")
                st.line_chart(trace[["train_loss", "val_loss"]], x_label="Epoch", y_label="Demo cross entropy")


available = [name for name in ("full", "reduced", "pilot", "smoke")
             if (Path("artifacts") / name / "tables" / "analysis_status.json").is_file()]
st.sidebar.title("NeuroMod")
profile = st.sidebar.selectbox("Experiment design", ["full", "reduced", "pilot", "smoke"],
                               index=("full", "reduced", "pilot", "smoke").index(available[0]) if available else 0)
page = st.sidebar.radio("Research dashboard", PAGES)
root = Path("artifacts") / profile
manifest = metadata(root / "manifest.json")
runs = table("runs.csv")
st.title(page)
st.caption(f"NeuroMod · {profile.capitalize()} experiment")

if page == PAGES[0]:
    st.subheader("Statistical and Machine Learning Analysis of Neuromodulation-Inspired Mechanisms")
    st.write("How do hidden activation gain, oracle distractor suppression and the SGD step size affect a classifier's final validation loss?")
    st.write("Biological circuits motivate the study of changing responsiveness and learning. NeuroMod uses fixed computational controls. "
             "It uses a synthetic task, with no simulation of neurotransmitters, hormones, emotions or consciousness.")
    workflow()
    a, b = st.columns(2)
    a.markdown("**Model A — Classifier**  \nLearns binary labels from synthetic examples. "
               "We measure final validation cross entropy at each setting.")
    b.markdown("**Model B — Surrogate**  \nPredicts Model A's measured validation cross entropy from four experimental factors. "
               "Whole configurations stay together during validation.")
    st.markdown("**Research questions**  \n"
                "How does gain change loss, and is the response curved? Does suppressing known distractors help as noise rises? "
                "Which learning multipliers accelerate threshold crossing? Are improvements consistent across seeds?")
    for name in ("full", "reduced", "pilot", "smoke"):
        file = Path("artifacts") / name / "tables" / "verification.json"
        verified = metadata(file)
        if verified:
            st.write(f"**{name.capitalize()}** · {verified['successful']}/{verified['runs']} successful runs, {verified['configurations']} configurations")
        elif (file.parents[1] / ".running").exists():
            st.write(f"**{name.capitalize()}** · Training in progress")
elif runs.empty or not manifest:
    st.info(f"Generate measured runs with python -m neuromod.cli experiment --config configs/{profile}.yaml --resume")
elif page in (PAGES[1], PAGES[5]):
    predictor(simulator=page == PAGES[1])
elif page == PAGES[2]:
    cfg = manifest["config"]
    st.write(f"The benchmark has {cfg['examples']:,} examples and 20 normal features. "
             "The first five enter the label rule. Added noise affects only the last 15.")
    st.latex(r"y=\\mathbf{1}[1.2x_0-0.9x_1+0.8x_2x_3+0.5\\sin(x_4)+\\epsilon>0]")
    indices = table("benchmark_splits.csv")
    if not indices.empty:
        st.dataframe(indices.groupby("split").size().rename("Examples"), width="stretch")
    selection = runs
    for box, factor in zip(st.columns(4), FACTORS):
        levels = sorted(runs[factor].unique())
        values = box.multiselect(LABELS[factor], levels, default=levels)
        selection = selection.loc[selection[factor].isin(values)]
    st.dataframe(selection, hide_index=True, width="stretch")
    st.download_button("Download filtered runs", selection.to_csv(index=False), "filtered_runs.csv", "text/csv")
    if not selection.empty and selection[TARGET].notna().any():
        chart = alt.Chart(selection).mark_bar().encode(
            x=alt.X(TARGET, bin=True, title="Measured final validation loss"), y=alt.Y("count()", title="Runs"))
        st.altair_chart(chart, width="stretch")
    chosen = st.radio("Development correlation", ["pearson", "spearman"], horizontal=True)
    figure(chosen)
    dictionary = Path("presentation_assets/DATA_DICTIONARY.md")
    if dictionary.is_file():
        with st.expander("Data dictionary"):
            st.markdown(dictionary.read_text(encoding="utf-8"))
elif page == PAGES[3]:
    st.write("The three OLS models fit development runs. Conventional intervals and tests treat errors as independent. "
             "The seed-block bootstrap preserves the matched design and has few distinct blocks.")
    show_table("tables/descriptive.csv", "Development descriptive statistics")
    model = st.selectbox("OLS specification", ["Simple", "Multiple", "Extended"])
    for file, label in [("coefficients", "Coefficients and conventional intervals"),
                         ("ols_summary", "Fit summary"), ("diagnostics", "Diagnostic tests"),
                         ("bootstrap_intervals", "Seed-block bootstrap intervals")]:
        frame = table(f"tables/{file}.csv")
        if not frame.empty:
            st.subheader(label)
            selected = frame.loc[frame.model.eq(model)]
            st.dataframe(selected, hide_index=True, width="stretch")
            if file == "bootstrap_intervals" and not selected.empty:
                axis = alt.Chart(selected)
                intervals = axis.mark_rule().encode(y="term:N", x=alt.X("lower:Q", title="Coefficient"),
                                                    x2="upper:Q")
                medians = axis.mark_point(filled=True).encode(y="term:N", x="median:Q")
                st.altair_chart(intervals + medians, width="stretch")
            if file == "diagnostics" and not selected.empty and "breusch_pagan_p" in selected:
                row = selected.iloc[0]
                st.caption(f"Breusch–Pagan p = {row.breusch_pagan_p:.3g}. A small value flags possible "
                           "variance differences under the conventional test assumptions. "
                           "Use the residual plots and seed-block intervals when interpreting the fit.")
    for suffix in ("diagnostics", "partial_residuals", "bootstrap"):
        figure(f"{model.lower()}_{suffix}")
    if not (root / "tables/coefficients.csv").is_file():
        st.info("OLS outputs are available for analyzed pilot, reduced and full experiments.")
elif page == PAGES[4]:
    show_table("tables/cv_metrics.csv", "Grouped cross-validation")
    hold = show_table("tables/holdout_metrics.csv", "Independent configuration holdout")
    if hold.empty:
        st.info("Run the analysis on a completed experiment to compare surrogates.")
        st.stop()
    metric = st.radio("Holdout comparison metric", ["rmse", "mae", "r2"], horizontal=True)
    st.bar_chart(hold.set_index("model")[[metric]], x_label="Model B", y_label=metric.upper())
    meta = metadata(root / "models/metadata.json")
    st.write(f"**Selected model** · {meta['model']}. {meta['selection']}.")
    predictions = table("tables/holdout_predictions.csv")
    model = st.selectbox("Holdout predictions", hold.model.tolist(),
                         index=hold.model.tolist().index(meta["model"]))
    selected = predictions.loc[predictions.model.eq(model)]
    low = min(selected[TARGET].min(), selected.predicted.min())
    high = max(selected[TARGET].max(), selected.predicted.max())
    diagonal = alt.Chart(pd.DataFrame({"x": [low, high], "y": [low, high]})).mark_line(
        color="#6b7785", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
    points = alt.Chart(selected).mark_circle(opacity=.65).encode(
        x=alt.X(TARGET, title="Measured validation loss", scale=alt.Scale(zero=False)),
        y=alt.Y("predicted", title="Predicted validation loss", scale=alt.Scale(zero=False)),
        tooltip=[TARGET, "predicted", "noise_std"])
    st.altair_chart(diagonal + points, width="stretch")
    show_table("tables/feature_selection.csv", "Training-only feature selection")
    importance = show_table("tables/permutation_importance.csv", "Configuration-level permutation importance")
    if not importance.empty:
        st.bar_chart(importance.groupby("factor").rmse_increase.mean(), y_label="Mean RMSE increase")
    st.caption("R² describes surrogate prediction. Classifier accuracy is reported in the run and test tables.")
elif page == PAGES[6]:
    summary = metadata(root / "tables/findings_summary.json")
    if summary.get("best"):
        best = summary["best"]
        st.write(f"The lowest mean measured validation loss was **{best['mean_loss']:.5f}** across "
                 f"{best['seeds']} seeds. It beat its matched neutral in "
                 f"{summary['best_beats_baseline']} of {summary['best_baseline_pairs']} seed pairs.")
        st.write({LABELS[key]: best[key] for key in FACTORS})
        st.write(f"Across all nonneutral settings with a matched control, "
                 f"{summary['modulated_beats_baseline']}/{summary['modulated_baseline_pairs']} "
                 "run pairs favored modulation on validation loss.")
    else:
        st.info("Matched research summaries are available after a completed factorial analysis.")
    for file, label in [("factor_contrasts", "Matched factor effects"),
                        ("gain_curvature", "Gain curvature vs endpoint line"),
                        ("attention_contrast_summary", "Suppression effects by noise"),
                        ("attention_noise_did", "Suppression × noise"),
                        ("mechanism_interactions", "Interactions among modulation controls"),
                        ("convergence_by_multiplier", "Threshold crossing by SGD multiplier"),
                        ("baseline_consistency", "Matched neutral comparisons by seed")]:
        findings = show_table(f"tables/{file}.csv", label)
        if file in {"factor_contrasts", "attention_noise_did", "mechanism_interactions"} and not findings.empty:
            st.caption("A negative loss difference favors the higher setting. For interaction contrasts, "
                       "it indicates the effect shifts toward lower loss at the higher conditioning level.")
    for name in ("factor_response", "matched_learning_curves", "final_paired_baseline"):
        figure(name)
    st.write("These effects are specific to this synthetic task, oracle feature assignments, fixed training budget and tested seeds. "
             "SDG 9 is relevant through reproducible methods for studying adaptive computing. "
             "Future work can evaluate learned gating, dynamic state and memory under separate protocols.")
    download("report.md", "Download AAT report")
    download("runs.csv", "Download measured runs")
    download("test_metrics.csv", "Download classifier test metrics")
