"""
Analyze MNK2 kinase inhibition dose-response plates (PDB 6CJ5 project).

Handles one or many 96-well plate exports. Steps:
    1. Read each plate reader CSV (skips the instrument metadata block automatically).
    2. Per-plate QC: Z'-factor from positive (DMSO) and negative (no-enzyme) wells.
           Z' = 1 - 3 * (SD_pos + SD_neg) / |mean_pos - mean_neg|
       Z' >= 0.5 is an excellent assay; 0 < Z' < 0.5 is marginal; Z' <= 0 is unusable.
    3. Normalize every sample well to % kinase activity, against ITS OWN plate's controls:
           % activity = 100 * (RLU - mean_neg) / (mean_pos - mean_neg)
    4. Fit a 4-parameter logistic (4PL) curve per compound to all replicate points:
           y = Bottom + (Top - Bottom) / (1 + 10 ** ((log10(conc) - log10(IC50)) * Hill))
       The fitted IC50 is the *relative* IC50 (midpoint between Top and Bottom). The
       *absolute* IC50 (concentration giving 50% activity) is also reported when the
       curve crosses 50%.
    5. Write results/ic50_summary.csv and results/plate_qc.csv.
    6. Save a 300 dpi dose-response figure to results/dose_response.png.

Usage:
    python analyze_assay.py                          # globs plate_MNK2_*.csv
    python analyze_assay.py p1.csv p2.csv --outdir out --dpi 600
"""

import argparse
import csv
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import OptimizeWarning, curve_fit

POS_LABEL = "Positive Control"
NEG_LABEL = "Negative Control"
SAMPLE_LABEL = "Sample"

COL_TYPE = "Sample Type"
COL_CPD = "Compound"
COL_CONC = "Concentration (uM)"
COL_SIGNAL = "Luminescence (RLU)"
COL_ACTIVITY = "Activity (%)"
COL_PLATE = "Plate ID"
REQUIRED_COLUMNS = ["Well", COL_TYPE, COL_CPD, COL_CONC, COL_SIGNAL]

DEFAULT_GLOB = "plate_MNK2_*.csv"
Z_PRIME_PASS = 0.5

# Plot styling: categorical slots in fixed order, plus a distinct marker per series so
# identity never relies on color alone.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                 "#6a4ce2", "#ec4647"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
REFERENCE_COLOR = "#b3b3b3"


# --------------------------------------------------------------------------- I/O
def load_plate(path):
    """Read a reader export, locating the data table header below any metadata block."""
    path = Path(path)
    if not path.exists():
        sys.exit(f"ERROR: input file not found: {path}")

    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    header_idx = next((i for i, line in enumerate(lines) if line.startswith("Well,")
                       or line.startswith("Plate ID,Well,")), None)
    if header_idx is None:
        sys.exit(f"ERROR: {path}: could not find the data table header "
                 "(a line starting with 'Well,' or 'Plate ID,Well,').")

    metadata = {row[0]: ",".join(row[1:])
                for row in csv.reader(lines[:header_idx]) if len(row) >= 2 and row[0]}

    df = pd.read_csv(path, skiprows=header_idx)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: {path} is missing required columns: {missing}")
    if COL_PLATE not in df.columns:
        df[COL_PLATE] = metadata.get("Plate ID", path.stem)
    df["Source_File"] = str(path)
    return df, metadata


def resolve_inputs(paths):
    """Expand the input argument, falling back to the default plate glob."""
    if paths:
        return [Path(p) for p in paths]
    found = sorted(Path(".").glob(DEFAULT_GLOB))
    if not found:
        sys.exit(f"ERROR: no input files given and nothing matched {DEFAULT_GLOB!r}. "
                 "Run generate_plate_data.py first, or pass plate CSV paths.")
    return found


# --------------------------------------------------------------------------- QC
def plate_qc(df, plate_id, source_file):
    """Compute Z'-factor and supporting control statistics for one plate."""
    pos = df.loc[df[COL_TYPE] == POS_LABEL, COL_SIGNAL].astype(float)
    neg = df.loc[df[COL_TYPE] == NEG_LABEL, COL_SIGNAL].astype(float)
    if len(pos) < 2 or len(neg) < 2:
        sys.exit(f"ERROR: plate {plate_id}: need at least 2 positive and 2 negative "
                 "control wells to compute Z'.")

    mu_p, sd_p = pos.mean(), pos.std(ddof=1)
    mu_n, sd_n = neg.mean(), neg.std(ddof=1)
    z_prime = 1.0 - 3.0 * (sd_p + sd_n) / abs(mu_p - mu_n)

    if z_prime >= Z_PRIME_PASS:
        verdict = "PASS - excellent assay"
    elif z_prime > 0:
        verdict = "MARGINAL - interpret with caution"
    else:
        verdict = "FAIL - controls overlap; results unreliable"

    return {
        "Plate_ID": plate_id, "Source_File": source_file,
        "Z_prime": z_prime, "QC_Verdict": verdict,
        "Pos_n": len(pos), "Pos_Mean_RLU": mu_p, "Pos_SD_RLU": sd_p, "Pos_CV_pct": 100 * sd_p / mu_p,
        "Neg_n": len(neg), "Neg_Mean_RLU": mu_n, "Neg_SD_RLU": sd_n, "Neg_CV_pct": 100 * sd_n / mu_n,
        "Signal_to_Background": mu_p / mu_n,
    }


def normalize(df, qc):
    """Add a % kinase activity column scaled between that plate's control means."""
    out = df.copy()
    span = qc["Pos_Mean_RLU"] - qc["Neg_Mean_RLU"]
    out[COL_ACTIVITY] = 100.0 * (out[COL_SIGNAL] - qc["Neg_Mean_RLU"]) / span
    return out


# --------------------------------------------------------------------------- 4PL
def four_pl(log_conc, bottom, top, log_ic50, hill):
    """Decreasing 4PL on log10(concentration)."""
    return bottom + (top - bottom) / (1.0 + 10.0 ** ((log_conc - log_ic50) * hill))


def fit_compound(conc, response):
    """Fit a 4PL to one compound; return a dict of parameters and fit statistics."""
    conc = np.asarray(conc, dtype=float)
    y = np.asarray(response, dtype=float)
    keep = (conc > 0) & np.isfinite(y)
    x, y = np.log10(conc[keep]), y[keep]

    result = {"n_points": len(x), "Conc_Min_uM": 10 ** x.min(), "Conc_Max_uM": 10 ** x.max()}
    n_params = 4
    if len(x) <= n_params:
        return {**result, "Fit_Status": "FAILED - too few points"}

    # Inactivity guard. A compound that never reaches 50% inhibition inside the tested
    # range has no measurable IC50: an unconstrained 4PL will still return a number,
    # but it is fitted to noise (absurd Hill slope, meaningless CI). Report a bound
    # instead, which is what a screening report should carry.
    top_dose_activity = y[x == x.max()].mean()
    result["Max_Inhibition_pct"] = 100.0 - top_dose_activity
    if top_dose_activity > 50.0:
        return {**result,
                "Fit_Status": "INACTIVE - <50% inhibition at top dose",
                "IC50_Lower_Bound_uM": result["Conc_Max_uM"],
                "IC50_Extrapolated": True,
                "Flags": f"no IC50: only {result['Max_Inhibition_pct']:.0f}% inhibition at "
                         f"{result['Conc_Max_uM']:g} uM; report as IC50 > top dose"}

    # Starting guesses from the data: plateaus from the extreme doses, IC50 from the
    # dose whose mean response is nearest the midpoint.
    levels = np.unique(x)
    means = np.array([y[x == lv].mean() for lv in levels])
    top0, bottom0 = means[0], means[-1]
    mid = (top0 + bottom0) / 2
    p0 = [bottom0, top0, levels[np.argmin(np.abs(means - mid))], 1.0]
    # Bounds keep the fit physically sensible while allowing the IC50 to land up to
    # 2 log units beyond the tested range (flagged below as extrapolated).
    lower = [-50.0, 50.0, x.min() - 2, 0.1]
    upper = [100.0, 150.0, x.max() + 2, 10.0]
    p0 = np.clip(p0, np.array(lower) + 1e-6, np.array(upper) - 1e-6)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, pcov = curve_fit(four_pl, x, y, p0=p0, bounds=(lower, upper), maxfev=20000)
    except (RuntimeError, ValueError) as exc:
        return {**result, "Fit_Status": f"FAILED - {exc}"}

    bottom, top, log_ic50, hill = popt
    residuals = y - four_pl(x, *popt)
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # 95% confidence interval on log10(IC50) from the covariance matrix (t-distribution).
    dof = len(x) - n_params
    se_log_ic50 = np.sqrt(np.diag(pcov))[2] if np.all(np.isfinite(pcov)) else np.nan
    t_crit = stats.t.ppf(0.975, dof)
    half_width = t_crit * se_log_ic50
    # A hopeless fit can give a near-infinite CI; clip the exponent so the CSV stays finite.
    ci_low = 10 ** np.clip(log_ic50 - half_width, -30, 30)
    ci_high = 10 ** np.clip(log_ic50 + half_width, -30, 30)

    # Absolute IC50: concentration where the fitted curve crosses 50% activity.
    if bottom < 50 < top:
        abs_log = log_ic50 + np.log10((top - bottom) / (50 - bottom) - 1) / hill
        abs_ic50 = 10 ** abs_log
    else:
        abs_ic50 = np.nan

    extrapolated = not (x.min() <= log_ic50 <= x.max())
    flags = []
    if extrapolated:
        flags.append("IC50 outside tested range (extrapolated)")
    if bottom > 30:
        flags.append("incomplete inhibition (Bottom > 30%)")
    if np.isfinite(r2) and r2 < 0.9:
        flags.append("poor fit (R2 < 0.9)")
    if np.isfinite(half_width) and half_width > 0.5:
        flags.append("wide IC50 CI (> 0.5 log units)")

    return {
        **result,
        "Fit_Status": "OK",
        "IC50_uM": 10 ** log_ic50,
        "IC50_95CI_Low_uM": ci_low,
        "IC50_95CI_High_uM": ci_high,
        "pIC50": 6 - log_ic50,  # concentrations are in uM: pIC50 = -log10(IC50 in M)
        "Absolute_IC50_uM": abs_ic50,
        "Hill_Slope": hill,
        "Top_pct": top,
        "Bottom_pct": bottom,
        "R_squared": r2,
        "IC50_Extrapolated": extrapolated,
        "Flags": "; ".join(flags) if flags else "none",
        "_popt": popt,
    }


# --------------------------------------------------------------------------- Plot
def format_conc(um):
    """Human-friendly concentration: nM below 1 uM, uM otherwise."""
    return f"{um * 1000:.0f} nM" if um < 1 else f"{um:.1f} µM"


def plot_dose_response(samples, fits, qc_rows, out_path, dpi):
    fig, ax = plt.subplots(figsize=(9, 5.8))

    for i, cpd in enumerate(sorted(fits)):
        grp = samples[samples[COL_CPD] == cpd]
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        marker = SERIES_MARKERS[i % len(SERIES_MARKERS)]
        agg = grp.groupby(COL_CONC)[COL_ACTIVITY].agg(["mean", "std"]).reset_index()
        fit = fits[cpd]

        if fit["Fit_Status"].startswith("INACTIVE"):
            label = (f"{cpd}   IC$_{{50}}$ > {format_conc(fit['Conc_Max_uM'])} "
                     f"({fit['Max_Inhibition_pct']:.0f}% inhib. max)")
        elif fit["Fit_Status"] != "OK":
            label = f"{cpd}   (fit failed)"
        elif fit["IC50_Extrapolated"]:
            label = f"{cpd}   IC$_{{50}}$ > {format_conc(fit['Conc_Max_uM'])} (extrapolated)"
        else:
            label = f"{cpd}   IC$_{{50}}$ = {format_conc(fit['IC50_uM'])}"

        ax.errorbar(agg[COL_CONC], agg["mean"], yerr=agg["std"],
                    fmt=marker, color=color, markersize=7, markeredgecolor="white",
                    markeredgewidth=1.0, ecolor=color, elinewidth=1.2, capsize=3,
                    capthick=1.2, zorder=3, label=label)

        if fit["Fit_Status"] == "OK":
            xs = np.logspace(np.log10(fit["Conc_Min_uM"]) - 0.3,
                             np.log10(fit["Conc_Max_uM"]) + 0.3, 300)
            ax.plot(xs, four_pl(np.log10(xs), *fit["_popt"]), color=color,
                    linewidth=2, zorder=2)
            if not fit["IC50_Extrapolated"]:
                ic50 = fit["IC50_uM"]
                ax.plot([ic50, ic50], [-10, four_pl(np.log10(ic50), *fit["_popt"])],
                        color=color, linewidth=1, linestyle=(0, (4, 3)), alpha=0.8, zorder=1)

    ax.axhline(50, color=REFERENCE_COLOR, linewidth=1, linestyle=":", zorder=0)
    ax.axhline(100, color=REFERENCE_COLOR, linewidth=0.8, zorder=0)
    ax.axhline(0, color=REFERENCE_COLOR, linewidth=0.8, zorder=0)

    ax.set_xscale("log")
    ax.set_ylim(-10, 125)
    ax.set_xlabel("Concentration (µM)", color=TEXT_PRIMARY, fontsize=11)
    ax.set_ylabel("MNK2 kinase activity (% of DMSO control)", color=TEXT_PRIMARY, fontsize=11)

    ax.set_title("MNK2 (PDB 6CJ5) inhibition: 4-parameter logistic fits",
                 loc="left", color=TEXT_PRIMARY, fontsize=13, fontweight="bold", pad=24)
    z_text = "   ·   ".join(f"{q['Plate_ID'].split('-')[-1]} Z' = {q['Z_prime']:.2f}"
                            for q in qc_rows)
    ax.text(0, 1.02, f"{z_text}   ·   mean ± SD, n = 3   ·   ADP-Glo luminescence",
            transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9.5)

    ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(REFERENCE_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9.5)

    legend = ax.legend(loc="lower left", frameon=False, fontsize=9.5, handletextpad=0.6)
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- Pipeline
def summarize(fits, z_by_plate):
    """Turn the per-compound fit dicts into the tidy summary table."""
    columns = ["Compound", "Plate_ID", "Plate_Z_prime", "Plate_QC_Pass", "Fit_Status",
               "IC50_uM", "IC50_nM", "IC50_95CI_Low_uM", "IC50_95CI_High_uM", "pIC50",
               "Absolute_IC50_uM", "IC50_Lower_Bound_uM", "Max_Inhibition_pct",
               "Hill_Slope", "Top_pct", "Bottom_pct", "R_squared",
               "IC50_Extrapolated", "n_points", "Conc_Min_uM", "Conc_Max_uM", "Flags"]
    rows = []
    for cpd, fit in fits.items():
        row = {"Compound": cpd, **{k: v for k, v in fit.items() if not k.startswith("_")}}
        z = min((z_by_plate[p] for p in row["Plate_ID"].split(";") if p in z_by_plate),
                default=np.nan)
        row["Plate_Z_prime"] = round(z, 3)
        row["Plate_QC_Pass"] = bool(z >= Z_PRIME_PASS)
        if row.get("Fit_Status") == "OK":
            row["IC50_nM"] = row["IC50_uM"] * 1000.0
        rows.append(row)

    summary = pd.DataFrame(rows).reindex(columns=columns)
    return summary.sort_values("IC50_uM", na_position="last").reset_index(drop=True)


def analyze_plates(paths, verbose=True):
    """Read, QC, normalize and fit a set of plates. Shared by the CLI and the dashboard.

    Returns a dict with keys: qc_rows, norm, samples, fits, summary, z_by_plate.
    """
    qc_rows, normalized = [], []
    for path in paths:
        df, _metadata = load_plate(path)
        plate_id = str(df[COL_PLATE].iloc[0])
        qc = plate_qc(df, plate_id, str(path))
        qc_rows.append(qc)
        normalized.append(normalize(df, qc))

        if verbose:
            print(f"{plate_id}  ({len(df)} wells from {path})")
            print(f"  Positive (DMSO)    : {qc['Pos_Mean_RLU']:>10,.0f} ± "
                  f"{qc['Pos_SD_RLU']:,.0f} RLU (CV {qc['Pos_CV_pct']:.1f}%, n={qc['Pos_n']})")
            print(f"  Negative (no enzyme): {qc['Neg_Mean_RLU']:>9,.0f} ± "
                  f"{qc['Neg_SD_RLU']:,.0f} RLU (CV {qc['Neg_CV_pct']:.1f}%, n={qc['Neg_n']})")
            print(f"  Z'-factor          : {qc['Z_prime']:.3f}  ->  {qc['QC_Verdict']}")
            if qc["Z_prime"] < Z_PRIME_PASS:
                print("  WARNING: Z' below 0.5 - IC50 values from this plate "
                      "may not be reliable.")

    norm = pd.concat(normalized, ignore_index=True)
    samples = norm[norm[COL_TYPE] == SAMPLE_LABEL].copy()
    if samples.empty:
        sys.exit("ERROR: no sample wells found in the input plates.")

    z_by_plate = {q["Plate_ID"]: q["Z_prime"] for q in qc_rows}

    fits = {}
    for cpd, grp in samples.groupby(COL_CPD, sort=True):
        fits[cpd] = fit_compound(grp[COL_CONC], grp[COL_ACTIVITY])
        fits[cpd]["Plate_ID"] = ";".join(sorted(grp[COL_PLATE].astype(str).unique()))

    return {"qc_rows": qc_rows, "norm": norm, "samples": samples, "fits": fits,
            "summary": summarize(fits, z_by_plate), "z_by_plate": z_by_plate}


# --------------------------------------------------------------------------- Main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="*", help=f"plate reader CSVs (default: {DEFAULT_GLOB})")
    parser.add_argument("--outdir", default="results", help="output directory")
    parser.add_argument("--dpi", type=int, default=300, help="figure resolution")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # --- Read, QC, normalize and fit (shared with the Streamlit dashboard)
    res = analyze_plates(resolve_inputs(args.input), verbose=True)
    qc_rows, samples, fits, summary = (res["qc_rows"], res["samples"],
                                       res["fits"], res["summary"])

    summary_path = outdir / "ic50_summary.csv"
    summary.round(4).to_csv(summary_path, index=False)

    qc_path = outdir / "plate_qc.csv"
    pd.DataFrame(qc_rows).round(4).to_csv(qc_path, index=False)

    fig_path = outdir / "dose_response.png"
    plot_dose_response(samples, fits, qc_rows, fig_path, args.dpi)

    print("\nIC50 results (relative 4PL IC50, 95% CI), most potent first:")
    for _, r in summary.iterrows():
        if str(r["Fit_Status"]).startswith("INACTIVE"):
            print(f"  {r['Compound']:<14} IC50 > {r['Conc_Max_uM']:g} uM "
                  f"({r['Max_Inhibition_pct']:.0f}% max inhibition) - {r['Fit_Status']}")
            continue
        if r["Fit_Status"] != "OK":
            print(f"  {r['Compound']:<14} {r['Fit_Status']}")
            continue
        note = "  <-- EXTRAPOLATED, treat with caution" if r["IC50_Extrapolated"] else ""
        print(f"  {r['Compound']:<14} IC50 = {r['IC50_nM']:>12,.1f} nM "
              f"[{r['IC50_95CI_Low_uM'] * 1000:,.0f} - {r['IC50_95CI_High_uM'] * 1000:,.0f}]  "
              f"Hill = {r['Hill_Slope']:.2f}  R2 = {r['R_squared']:.3f}{note}")

    print(f"\nWrote {summary_path}\nWrote {qc_path}\nWrote {fig_path} ({args.dpi} dpi)")
    print("Next: python mnk2_hit_triage.py")


if __name__ == "__main__":
    main()
