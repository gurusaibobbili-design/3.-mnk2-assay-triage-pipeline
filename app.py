"""
MNK2 Assay & Compound Triage dashboard (Streamlit).

Component 4 of the pipeline: a single page that walks a plate from raw reader export
to a go / no-go decision, in the order a screening scientist actually asks the
questions:

    1. QC        - can I trust this plate at all?  (Z', control CVs, edge effects)
    2. Curves    - what is each compound's IC50?   (4PL fits, interactive)
    3. Triage    - which ones do I progress?       (Lipinski + efficiency filters)
    4. Benchmark - is "potent" actually potent?    (vs 1,328 real ChEMBL compounds)

Analysis logic is imported from analyze_assay.py and mnk2_hit_triage.py so the
dashboard and the command-line scripts can never disagree.

Run:
    .\\.venv\\Scripts\\streamlit run app.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import analyze_assay as aa
import mnk2_hit_triage as triage

# ----------------------------------------------------------------- constants
REGISTRY = Path("compounds.csv")
CHEMBL_CSV = Path("results/chembl_mnk_bioactivity.csv")
SELECTIVITY_CSV = Path("results/chembl_mnk_selectivity.csv")
QSAR_PRED_CSV = Path("results/qsar_predictions.csv")
QSAR_METRICS_CSV = Path("results/qsar_metrics.csv")
UPLOAD_DIR = Path("data/uploads")
PRIMARY_TARGET = "CHEMBL4204"

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                 "#008a17", "#6a4ce2", "#ec4647"]
GOOD, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"

st.set_page_config(page_title="MNK2 Assay & Triage", page_icon="🧪", layout="wide")


# ----------------------------------------------------------------- data layer
@st.cache_data(show_spinner=False)
def run_analysis(paths):
    """Full plate analysis. Cached on the file paths."""
    return aa.analyze_plates([Path(p) for p in paths], verbose=False)


@st.cache_data(show_spinner=False)
def load_registry(path):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_chembl(path):
    return pd.read_csv(path) if Path(path).exists() else None


@st.cache_data(show_spinner=False)
def load_csv(path):
    return pd.read_csv(path) if Path(path).exists() else None


def build_triage(registry, summary):
    merged = registry.merge(summary, how="left",
                            left_on="compound_id", right_on="Compound")
    return triage.build_table(merged)


def curve_frame(fits, points_per_curve=200):
    """Dense fitted-curve points for plotting."""
    rows = []
    for cpd, fit in fits.items():
        if fit["Fit_Status"] != "OK":
            continue
        xs = np.logspace(np.log10(fit["Conc_Min_uM"]) - 0.3,
                         np.log10(fit["Conc_Max_uM"]) + 0.3, points_per_curve)
        ys = aa.four_pl(np.log10(xs), *fit["_popt"])
        rows.append(pd.DataFrame({"Compound": cpd, "Concentration (uM)": xs,
                                  "Activity (%)": ys}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def status_color(value, good, warn):
    return GOOD if value >= good else (WARN if value >= warn else BAD)


# ----------------------------------------------------------------- sidebar
st.sidebar.title("🧪 MNK2 Assay & Triage")
st.sidebar.caption("MNK2 (MKNK2) · PDB 6CJ5")

source = st.sidebar.radio("Plate data", ["Use project files", "Upload plate CSVs"])

if source == "Upload plate CSVs":
    uploads = st.sidebar.file_uploader("Reader export CSVs", type="csv",
                                       accept_multiple_files=True)
    if not uploads:
        st.info("Upload one or more plate reader CSVs in the sidebar to begin, "
                "or switch to **Use project files**.")
        st.stop()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for up in uploads:
        dest = UPLOAD_DIR / up.name
        dest.write_bytes(up.getbuffer())
        paths.append(str(dest))
else:
    paths = [str(p) for p in sorted(Path(".").glob(aa.DEFAULT_GLOB))]
    if not paths:
        st.error(f"No files matched `{aa.DEFAULT_GLOB}`. "
                 "Run `python generate_plate_data.py` first.")
        st.stop()

st.sidebar.success(f"{len(paths)} plate(s) loaded")
for p in paths:
    st.sidebar.caption(f"· {Path(p).name}")

try:
    res = run_analysis(tuple(paths))
except SystemExit as exc:
    st.error(f"Could not analyse these plates: {exc}")
    st.stop()

qc_rows, samples, fits, summary = (res["qc_rows"], res["samples"],
                                   res["fits"], res["summary"])

registry = load_registry(REGISTRY) if REGISTRY.exists() else None
table = build_triage(registry, summary) if registry is not None else None

tab_qc, tab_curves, tab_triage, tab_bench, tab_model = st.tabs(
    ["1 · Plate QC", "2 · Dose-response", "3 · Triage", "4 · ChEMBL benchmark",
     "5 · QSAR & selectivity"])


# ----------------------------------------------------------------- 1. QC
with tab_qc:
    st.subheader("Can I trust this plate?")
    st.caption("Z′ compares the assay window to its noise. "
               "**≥ 0.5 excellent · 0–0.5 marginal · ≤ 0 unusable.** "
               "A failing plate makes every IC50 below it meaningless — fix the "
               "controls or the dispensing and repeat before reading anything else.")

    for qc in qc_rows:
        st.markdown(f"**{qc['Plate_ID']}**")
        c1, c2, c3, c4 = st.columns(4)
        z = qc["Z_prime"]
        c1.metric("Z′-factor", f"{z:.3f}", qc["QC_Verdict"].split(" - ")[0],
                  delta_color="normal" if z >= 0.5 else "inverse")
        c2.metric("Signal / background", f"{qc['Signal_to_Background']:.0f}×")
        c3.metric("DMSO control CV", f"{qc['Pos_CV_pct']:.1f}%",
                  "n = %d" % qc["Pos_n"], delta_color="off")
        c4.metric("No-enzyme control CV", f"{qc['Neg_CV_pct']:.1f}%",
                  "n = %d" % qc["Neg_n"], delta_color="off")
        if z < aa.Z_PRIME_PASS:
            st.error("Z′ below 0.5 — do not report IC50s from this plate without a repeat.")

    st.divider()
    st.markdown("#### Plate heatmap — raw signal by well")
    st.caption("Look for systematic patterns: a dim outer ring means evaporation or "
               "edge effect, a dim column means a dispensing fault. Either biases "
               "IC50s even when Z′ passes.")

    plate_choice = st.selectbox("Plate", [q["Plate_ID"] for q in qc_rows])
    plate_wells = res["norm"][res["norm"][aa.COL_PLATE] == plate_choice]

    heat = alt.Chart(plate_wells).mark_rect(stroke="white", strokeWidth=2).encode(
        x=alt.X("Column:O", title="Column"),
        y=alt.Y("Row:O", title="Row", sort="ascending"),
        color=alt.Color(f"{aa.COL_SIGNAL}:Q", title="RLU",
                        scale=alt.Scale(scheme="blues")),
        tooltip=["Well", "Sample Type", "Compound",
                 alt.Tooltip(f"{aa.COL_CONC}:Q", title="Conc (µM)", format=".4g"),
                 alt.Tooltip(f"{aa.COL_SIGNAL}:Q", title="RLU", format=","),
                 alt.Tooltip(f"{aa.COL_ACTIVITY}:Q", title="Activity %", format=".1f")],
    ).properties(height=300)
    st.altair_chart(heat, width="stretch")

    with st.expander("Control statistics (raw)"):
        st.dataframe(pd.DataFrame(qc_rows).round(2), width="stretch")


# ----------------------------------------------------------------- 2. Curves
with tab_curves:
    st.subheader("What is each compound's IC50?")
    st.caption("4-parameter logistic fit to all replicate wells, normalised to each "
               "plate's own controls. Hover any point for the underlying values.")

    picked = st.multiselect("Compounds", sorted(fits), default=sorted(fits))
    if not picked:
        st.warning("Select at least one compound.")
    else:
        agg = (samples[samples[aa.COL_CPD].isin(picked)]
               .groupby([aa.COL_CPD, aa.COL_CONC])[aa.COL_ACTIVITY]
               .agg(["mean", "std"]).reset_index()
               .rename(columns={"mean": "Activity (%)", "std": "SD"}))
        agg["lo"] = agg["Activity (%)"] - agg["SD"]
        agg["hi"] = agg["Activity (%)"] + agg["SD"]

        scale = alt.Scale(domain=sorted(fits), range=SERIES_COLORS[:len(fits)])
        x_enc = alt.X(f"{aa.COL_CONC}:Q", title="Concentration (µM)",
                      scale=alt.Scale(type="log"))

        curves = curve_frame({k: v for k, v in fits.items() if k in picked})
        layers = []
        if not curves.empty:
            layers.append(alt.Chart(curves).mark_line(size=2).encode(
                x=x_enc,
                y=alt.Y("Activity (%):Q", title="MNK2 activity (% of DMSO)",
                        scale=alt.Scale(domain=[-10, 125])),
                color=alt.Color("Compound:N", scale=scale, title="Compound")))

        layers.append(alt.Chart(agg).mark_rule(size=1.2).encode(
            x=x_enc, y="lo:Q", y2="hi:Q",
            color=alt.Color("Compound:N", scale=scale)))
        layers.append(alt.Chart(agg).mark_point(size=90, filled=True,
                                                stroke="white", strokeWidth=1).encode(
            x=x_enc,
            y=alt.Y("Activity (%):Q", scale=alt.Scale(domain=[-10, 125])),
            color=alt.Color("Compound:N", scale=scale),
            shape=alt.Shape("Compound:N", title="Compound"),
            tooltip=[alt.Tooltip("Compound:N"),
                     alt.Tooltip(f"{aa.COL_CONC}:Q", title="Conc (µM)", format=".4g"),
                     alt.Tooltip("Activity (%):Q", format=".1f"),
                     alt.Tooltip("SD:Q", title="SD", format=".1f")]))
        layers.append(alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(
            strokeDash=[4, 4], color="#b3b3b3").encode(y="y:Q"))

        st.altair_chart(alt.layer(*layers).properties(height=430)
                        .resolve_scale(color="shared"), width="stretch")

    show = ["Compound", "Fit_Status", "IC50_nM", "IC50_95CI_Low_uM",
            "IC50_95CI_High_uM", "pIC50", "Hill_Slope", "Top_pct", "Bottom_pct",
            "R_squared", "Max_Inhibition_pct", "Plate_Z_prime", "Flags"]
    st.dataframe(summary[[c for c in show if c in summary.columns]].round(3),
                 width="stretch", hide_index=True)

    inactive = summary[summary["Fit_Status"].astype(str).str.startswith("INACTIVE")]
    if len(inactive):
        names = ", ".join(inactive["Compound"])
        st.warning(f"**{names}** never reached 50% inhibition at the top dose. "
                   "Reported as *IC50 > top dose*, not as a fitted number — an "
                   "unconstrained 4PL would still return a confident-looking value "
                   "fitted to noise.")


# ----------------------------------------------------------------- 3. Triage
with tab_triage:
    st.subheader("Which compounds do I progress?")
    if table is None:
        st.error(f"`{REGISTRY}` not found — needed for SMILES and docking scores.")
    else:
        st.caption("Lipinski Ro5 flags oral-absorption risk: MW ≤ 500, AlogP ≤ 5, "
                   "HBD ≤ 5, HBA ≤ 10. A high-AlogP compound often looks potent in a "
                   "biochemical assay and then fails in cells through poor solubility.")

        f1, f2, f3 = st.columns(3)
        max_ic50 = f1.slider("Max IC50 (µM)", 0.01, 100.0, 100.0, step=0.01)
        max_viol = f2.slider("Max Ro5 violations", 0, 4, 4)
        max_logp = f3.slider("Max AlogP", 0.0, 8.0, 8.0, step=0.1)
        hide_inactive = st.checkbox("Hide compounds with no measurable IC50", value=False)

        view = table.copy()
        mask = ((view["IC50_uM"].fillna(np.inf) <= max_ic50)
                & (view["Lipinski_Violations"].fillna(99) <= max_viol)
                & (view["AlogP"].fillna(99) <= max_logp))
        if hide_inactive:
            mask &= ~view["pIC50_Censored"]
        view = view[mask]

        cols = ["Rank", "Compound", "Role", "Docking_Score_kcal_mol", "IC50_Display",
                "pIC50", "MW", "AlogP", "HBD", "HBA", "RotB", "TPSA", "QED",
                "Lipinski_Violations", "Lipinski_Ro5_Pass", "Veber_Pass",
                "LE", "LLE", "Composite_Score", "Triage_Call", "Triage_Reason"]
        st.dataframe(view[[c for c in cols if c in view.columns]].round(3),
                     width="stretch", hide_index=True)
        st.caption(f"{len(view)} of {len(table)} compounds shown.")

        counts = table["Triage_Call"].value_counts()
        cc = st.columns(len(counts)) if len(counts) else []
        for col, (call, n) in zip(cc, counts.items()):
            col.metric(call, n)

        st.download_button("Download this view as CSV",
                           view.to_csv(index=False).encode("utf-8"),
                           "mnk2_triage_filtered.csv", "text/csv")

        flagged = table[~table["SMILES_Provenance"].astype(str).str.startswith("VERIFIED")]
        if len(flagged):
            with st.expander(f"⚠ {len(flagged)} structure(s) have no external "
                             "reference — read the provenance before reporting",
                             expanded=True):
                for _, r in flagged.iterrows():
                    st.markdown(f"- **{r['Compound']}** — {r['SMILES_Provenance']}")


# ----------------------------------------------------------------- 4. Benchmark
with tab_bench:
    st.subheader("Is \"potent\" actually potent?")
    chembl = load_chembl(CHEMBL_CSV)
    if chembl is None:
        st.info(f"`{CHEMBL_CSV}` not found. Run "
                "`python fetch_chembl_bioactivity.py` to pull real MNK1/MNK2 data.")
    elif table is None:
        st.error(f"`{REGISTRY}` not found.")
    else:
        mnk2 = chembl[chembl["target_chembl_id"] == PRIMARY_TARGET]
        vals = mnk2["Median_pIC50"].dropna()

        c1, c2, c3 = st.columns(3)
        c1.metric("Published MNK2 compounds", f"{len(mnk2):,}")
        c2.metric("Literature median pIC50", f"{vals.median():.2f}")
        c3.metric("Most potent published", f"{mnk2['Median_IC50_nM'].min():.2f} nM")

        st.caption("A 20 nM compound sounds strong in isolation. Against the published "
                   "MNK2 landscape it is merely median — potency alone will not "
                   "differentiate a lead, so selectivity and DMPK become the "
                   "deciding experiments.")

        hist = alt.Chart(mnk2).mark_bar(color="#9dc8f7", stroke="white",
                                        strokeWidth=0.6).encode(
            x=alt.X("Median_pIC50:Q", bin=alt.Bin(step=0.25),
                    title="pIC50 (higher = more potent; 6 = 1 µM, 9 = 1 nM)"),
            y=alt.Y("count()", title="Number of ChEMBL compounds"),
            tooltip=[alt.Tooltip("count()", title="Compounds")])

        ours = table[table["pIC50"].notna()].copy()
        rules = alt.Chart(ours).mark_rule(size=2).encode(
            x=alt.X("pIC50:Q"),
            color=alt.Color("Compound:N",
                            scale=alt.Scale(domain=sorted(ours["Compound"]),
                                            range=SERIES_COLORS[:len(ours)]),
                            title="Our compounds"),
            strokeDash=alt.StrokeDash("pIC50_Censored:N", title="No measurable IC50"),
            tooltip=["Compound:N", alt.Tooltip("pIC50:Q", format=".2f"),
                     "IC50_Display:N", "Triage_Call:N"])

        st.altair_chart((hist + rules).properties(height=400),
                        width="stretch")

        pct = [{"Compound": r["Compound"],
                "IC50": r["IC50_Display"],
                "pIC50": round(r["pIC50"], 2),
                "More potent than": f"{100.0 * (vals < r['pIC50']).mean():.1f}% of ChEMBL",
                "Call": r["Triage_Call"]}
               for _, r in ours.iterrows()]
        st.dataframe(pd.DataFrame(pct), width="stretch", hide_index=True)

        st.caption("ChEMBL pools many assay formats, ATP concentrations and labs. "
                   "Use this for orientation, not as a single comparable experiment.")

        with st.expander("Most potent published MNK2 inhibitors"):
            top = mnk2.nlargest(15, "Median_pIC50")[
                ["molecule_chembl_id", "Molecule_Name", "Median_IC50_nM",
                 "Median_pIC50", "N_Measurements", "N_Papers", "Log_Spread"]]
            st.dataframe(top.round(3), width="stretch", hide_index=True)


# ----------------------------------------------------------------- 5. QSAR
with tab_model:
    st.subheader("Can a model predict potency before we run the plate?")
    metrics = load_csv(QSAR_METRICS_CSV)
    preds = load_csv(QSAR_PRED_CSV)

    if metrics is None or preds is None:
        st.info("Run `python qsar_model.py` to train the model "
                "(needs the ChEMBL data first).")
    else:
        st.markdown("#### Validation — why the split matters more than the model")
        st.caption("A random split scatters close analogues across train and test, so "
                   "the model is scored on compounds whose near-twins it memorised. "
                   "A scaffold split holds out whole chemical series. The gap between "
                   "them is self-deception, and it is the number most QSAR write-ups "
                   "quietly omit.")

        cols = st.columns(len(metrics))
        for col, (_, r) in zip(cols, metrics.iterrows()):
            honest = r["Split"].startswith("scaffold")
            col.metric(
                "Scaffold split (honest)" if honest else "Random split (leaky)",
                f"R² {r['R2']:.3f}",
                f"RMSE {r['RMSE_log_units']:.2f} log units",
                delta_color="off")
        gap = metrics.iloc[0]["R2"] - metrics.iloc[1]["R2"]
        st.warning(f"Leakage inflates R² by **{gap:.3f}**. Quote the scaffold number "
                   f"({metrics.iloc[1]['R2']:.3f}) — it is what the model will do on "
                   "chemistry it has not seen.")

        perf_png = Path("results/qsar_performance.png")
        if perf_png.exists():
            st.image(str(perf_png), width="stretch")

        st.divider()
        st.markdown("#### Predictions for our compounds")
        st.caption("A model is only valid inside the chemistry it was trained on. "
                   "Max Tanimoto is the similarity to the nearest training compound; "
                   "below 0.3 the prediction is extrapolation, not inference.")

        show = ["Compound", "Role", "Docking_Score_kcal_mol", "Predicted_pIC50",
                "Predicted_IC50_nM", "Simulated_Assay_IC50_nM", "Prediction_Error_log",
                "Max_Tanimoto_to_Training", "In_Applicability_Domain", "In_Training_Set"]
        st.dataframe(preds[[c for c in show if c in preds.columns]],
                     width="stretch", hide_index=True)

        n_ood = int((~preds["In_Applicability_Domain"]).sum())
        if n_ood:
            st.error(f"**{n_ood} of {len(preds)} compounds are outside the "
                     "applicability domain.** Notice their predictions cluster "
                     "together near the training mean — that is a random forest "
                     "recognising nothing, not a finding. Do not act on those numbers.")
        if "In_Training_Set" in preds.columns and preds["In_Training_Set"].any():
            memo = ", ".join(preds.loc[preds["In_Training_Set"], "Compound"])
            st.info(f"**{memo}** is in the training data — recalled, not predicted. "
                    "Its agreement with experiment says nothing about model skill.")

        st.divider()
        st.markdown("#### MNK2 vs MNK1 selectivity")
        sel = load_csv(SELECTIVITY_CSV)
        if sel is None:
            st.info("Run `python fetch_chembl_bioactivity.py` to build the "
                    "selectivity table.")
        else:
            st.caption("MNK1 and MNK2 are close paralogues. A compound that hits both "
                       "equally is a pan-MNK tool, not an MNK2 probe — any cell "
                       "phenotype it produces cannot be attributed to MNK2 alone. "
                       "Ratio > 1 means MNK2-selective.")
            s1, s2, s3 = st.columns(3)
            s1.metric("Measured on both targets", f"{len(sel):,}")
            s2.metric("Median MNK1/MNK2 ratio",
                      f"{sel['Selectivity_MNK1_over_MNK2'].median():.2f}×")
            s3.metric("≥ 10× MNK2-selective",
                      f"{int((sel['Selectivity_MNK1_over_MNK2'] >= 10).sum()):,}")

            sel_chart = alt.Chart(sel).mark_bar(
                color="#9dc8f7", stroke="white", strokeWidth=0.6).encode(
                x=alt.X("Log_Selectivity:Q", bin=alt.Bin(step=0.25),
                        title="log10(MNK1 IC50 / MNK2 IC50)   —   0 = equipotent, "
                              "> 0 = MNK2-selective"),
                y=alt.Y("count()", title="Compounds"),
                tooltip=[alt.Tooltip("count()", title="Compounds")])
            zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
                color="#dc3c3d", size=2, strokeDash=[4, 4]).encode(x="x:Q")
            st.altair_chart((sel_chart + zero).properties(height=320),
                            width="stretch")

            st.dataframe(
                sel.nlargest(15, "Selectivity_MNK1_over_MNK2")[
                    ["molecule_chembl_id", "Molecule_Name", "MNK1", "MNK2",
                     "Selectivity_MNK1_over_MNK2"]].round(2),
                width="stretch", hide_index=True)
