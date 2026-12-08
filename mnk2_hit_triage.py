"""
MNK2 hit triage: merge docking scores, assay IC50s and RDKit physicochemical
properties into one ranked candidate table.

Target: MNK2 (MKNK2) kinase domain, PDB 6CJ5

Inputs
    compounds.csv            SMILES + docking scores (the editable registry)
    results/ic50_summary.csv 4PL fit output from analyze_assay.py

Outputs
    results/mnk2_triage_ranked.csv   ranked candidate table, one row per compound
    results/docking_vs_pic50.png     docking score vs measured potency (300 dpi)

Computed per compound
    RDKit properties : MW, AlogP (Wildman-Crippen MolLogP), HBD, HBA, Rotatable Bonds,
                       TPSA, heavy atom count, aromatic rings, FractionCSP3, QED,
                       Murcko scaffold
    Lipinski Ro5     : MW <= 500, AlogP <= 5, HBD <= 5, HBA <= 10; pass = <= 1 violation
    Veber            : RotB <= 10 and TPSA <= 140
    Ligand efficiency: LE   = 1.37 * pIC50 / heavy atoms   (kcal/mol per heavy atom)
                       LLE  = pIC50 - AlogP                (lipophilic efficiency)
                       LE_dock = -docking / heavy atoms    (docking-derived, for comparison)

Potency handling
    Compounds the assay called INACTIVE have no IC50. They are given a CENSORED pIC50
    equal to the top tested dose (a lower bound on IC50, so an upper bound on pIC50),
    flagged in the pIC50_Censored column, and always sorted last. Never quote their
    potency numbers as measured values.

Usage:
    python mnk2_hit_triage.py
    python mnk2_hit_triage.py --registry compounds.csv --summary results/ic50_summary.csv
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import stats

RDLogger.DisableLog("rdApp.*")  # we report SMILES problems ourselves

# Lipinski rule-of-five thresholds
RO5 = {"MW": 500.0, "AlogP": 5.0, "HBD": 5, "HBA": 10}
RO5_MAX_VIOLATIONS = 1
# Veber oral-bioavailability thresholds
VEBER = {"RotB": 10, "TPSA": 140.0}

# Composite score weights (must sum to 1). Potency dominates; efficiency metrics
# reward small/lean binders; Ro5 is a modest developability tie-breaker.
WEIGHTS = {"pIC50": 0.50, "LE": 0.20, "LLE": 0.20, "Ro5": 0.10}

# The reference inhibitor is a yardstick, not a candidate: it is scored and shown
# alongside the hits but does not compete for a rank slot. (Ligand efficiency
# structurally favours small compounds, so a fragment-sized tool inhibitor would
# otherwise out-rank a larger optimised lead.)
REFERENCE_ROLE = "reference_inhibitor"

# Triage call thresholds
PROGRESS_IC50_UM = 1.0
PROGRESS_MIN_LE = 0.30

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
REFERENCE_COLOR = "#b3b3b3"
SERIES_BLUE = "#257de0"
SERIES_ORANGE = "#f47230"


# --------------------------------------------------------------------- RDKit
def rdkit_properties(smiles):
    """Compute the physicochemical property block for one SMILES string."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return {"SMILES_Valid": False}

    props = {
        "SMILES_Valid": True,
        "Formula": rdMolDescriptors.CalcMolFormula(mol),
        "MW": Descriptors.MolWt(mol),
        "AlogP": Crippen.MolLogP(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol),
        "RotB": Descriptors.NumRotatableBonds(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HeavyAtoms": mol.GetNumHeavyAtoms(),
        "AromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "QED": QED.qed(mol),
    }
    try:
        props["Murcko_Scaffold"] = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
    except Exception:
        props["Murcko_Scaffold"] = ""

    violations = [
        f"MW>{RO5['MW']:g}" if props["MW"] > RO5["MW"] else None,
        f"AlogP>{RO5['AlogP']:g}" if props["AlogP"] > RO5["AlogP"] else None,
        f"HBD>{RO5['HBD']}" if props["HBD"] > RO5["HBD"] else None,
        f"HBA>{RO5['HBA']}" if props["HBA"] > RO5["HBA"] else None,
    ]
    violations = [v for v in violations if v]
    props["Lipinski_Violations"] = len(violations)
    props["Lipinski_Failed_Rules"] = "; ".join(violations) if violations else "none"
    props["Lipinski_Ro5_Pass"] = len(violations) <= RO5_MAX_VIOLATIONS
    props["Veber_Pass"] = bool(props["RotB"] <= VEBER["RotB"] and props["TPSA"] <= VEBER["TPSA"])
    return props


# --------------------------------------------------------------------- Merge
def load_inputs(registry_path, summary_path):
    registry_path, summary_path = Path(registry_path), Path(summary_path)
    if not registry_path.exists():
        sys.exit(f"ERROR: compound registry not found: {registry_path}")
    if not summary_path.exists():
        sys.exit(f"ERROR: IC50 summary not found: {summary_path}\n"
                 "       Run: python generate_plate_data.py && python analyze_assay.py")

    registry = pd.read_csv(registry_path)
    summary = pd.read_csv(summary_path)

    merged = registry.merge(summary, how="left", left_on="compound_id", right_on="Compound")
    unmatched = merged.loc[merged["Compound"].isna(), "compound_id"].tolist()
    if unmatched:
        print(f"WARNING: no assay result found for: {', '.join(unmatched)}")
    orphans = set(summary["Compound"]) - set(registry["compound_id"])
    if orphans:
        print(f"WARNING: assay results with no registry entry: {', '.join(sorted(orphans))}")
    return merged


def resolve_potency(row):
    """Return (pIC50 used for scoring, censored?, display string) for one compound."""
    status = str(row.get("Fit_Status", ""))
    if status == "OK" and np.isfinite(row.get("pIC50", np.nan)):
        return float(row["pIC50"]), False, f"{row['IC50_nM']:,.1f} nM"

    top = row.get("Conc_Max_uM", np.nan)
    if np.isfinite(top) and top > 0:
        # IC50 > top dose  ->  pIC50 < 6 - log10(top in uM): an upper bound.
        return 6.0 - np.log10(float(top)), True, f"> {top:g} µM"
    return np.nan, True, "not determined"


def minmax(series):
    """Scale to 0-1 across this compound set; constant input maps to 0.5."""
    vals = pd.to_numeric(series, errors="coerce")
    lo, hi = vals.min(), vals.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(lo, hi):
        return pd.Series(np.where(np.isfinite(vals), 0.5, np.nan), index=series.index)
    return (vals - lo) / (hi - lo)


def triage_call(row):
    """Explicit, auditable progression decision."""
    if row["Role"] == REFERENCE_ROLE:
        return "Benchmark", "reference inhibitor - yardstick, not a candidate"
    if row["pIC50_Censored"]:
        return "Deprioritise", "no measurable IC50 at the top tested dose"
    if row.get("Plate_QC_Pass") is False:
        return "Deprioritise", "plate failed Z' QC - repeat before deciding"
    if not row["SMILES_Valid"]:
        return "Hold", "SMILES could not be parsed - fix the structure"
    if row["Lipinski_Violations"] >= 2:
        return "Deprioritise", f"{row['Lipinski_Violations']} Ro5 violations"
    if (row["IC50_uM"] <= PROGRESS_IC50_UM and row["Lipinski_Ro5_Pass"]
            and row["LE"] >= PROGRESS_MIN_LE):
        return "Progress", f"IC50 <= {PROGRESS_IC50_UM:g} µM, Ro5 pass, LE >= {PROGRESS_MIN_LE}"
    if row["IC50_uM"] <= PROGRESS_IC50_UM:
        return "Watch", "potent but developability or efficiency is borderline"
    return "Watch", "active but weak - needs optimisation"


def build_table(merged):
    rows = []
    for _, r in merged.iterrows():
        props = rdkit_properties(r.get("smiles"))
        if not props.get("SMILES_Valid"):
            print(f"WARNING: could not parse SMILES for {r['compound_id']} - "
                  "property columns will be blank.")
        pic50, censored, display = resolve_potency(r)

        row = {
            "Compound": r["compound_id"],
            "Display_Name": r.get("display_name", r["compound_id"]),
            "Role": r.get("role", ""),
            "Docking_Score_kcal_mol": r.get("docking_score_kcal_mol", np.nan),
            "IC50_nM": r.get("IC50_nM", np.nan),
            "IC50_uM": r.get("IC50_uM", np.nan),
            "IC50_Display": display,
            "pIC50": pic50,
            "pIC50_Censored": censored,
            "Assay_Status": r.get("Fit_Status", "not tested"),
            "Max_Inhibition_pct": r.get("Max_Inhibition_pct", np.nan),
            "Hill_Slope": r.get("Hill_Slope", np.nan),
            "R_squared": r.get("R_squared", np.nan),
            "Plate_ID": r.get("Plate_ID", ""),
            "Plate_Z_prime": r.get("Plate_Z_prime", np.nan),
            "Plate_QC_Pass": r.get("Plate_QC_Pass", np.nan),
            "Assay_Flags": r.get("Flags", ""),
            **props,
            "SMILES": r.get("smiles", ""),
            "SMILES_Provenance": r.get("smiles_provenance", ""),
        }

        hac = props.get("HeavyAtoms", np.nan)
        row["LE"] = 1.37 * pic50 / hac if np.isfinite(pic50) and hac else np.nan
        row["LLE"] = pic50 - props["AlogP"] if np.isfinite(pic50) and props.get("AlogP") is not None else np.nan
        dock = pd.to_numeric(pd.Series([row["Docking_Score_kcal_mol"]]), errors="coerce").iloc[0]
        row["LE_docking"] = -dock / hac if np.isfinite(dock) and hac else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)

    # Composite score: min-max normalised within this set, so it ranks these compounds
    # against each other and is not comparable across different runs.
    df["Composite_Score"] = (
        WEIGHTS["pIC50"] * minmax(df["pIC50"]).fillna(0)
        + WEIGHTS["LE"] * minmax(df["LE"]).fillna(0)
        + WEIGHTS["LLE"] * minmax(df["LLE"]).fillna(0)
        + WEIGHTS["Ro5"] * df["Lipinski_Ro5_Pass"].fillna(False).astype(float)
    ).round(4)

    calls = df.apply(triage_call, axis=1, result_type="expand")
    df["Triage_Call"], df["Triage_Reason"] = calls[0], calls[1]

    # Candidates rank among themselves: measured first, then by composite score.
    # The reference inhibitor is appended as an unranked benchmark row.
    df["_is_ref"] = df["Role"] == REFERENCE_ROLE
    df = df.sort_values(["_is_ref", "pIC50_Censored", "Composite_Score"],
                        ascending=[True, True, False]).reset_index(drop=True)
    ranks, n = [], 0
    for is_ref in df["_is_ref"]:
        if is_ref:
            ranks.append("ref")
        else:
            n += 1
            ranks.append(str(n))
    df.insert(0, "Rank", ranks)
    return df.drop(columns="_is_ref")


# --------------------------------------------------------------------- Plot
def plot_docking_vs_potency(df, out_path, dpi):
    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    measured = df[~df["pIC50_Censored"] & df["Docking_Score_kcal_mol"].notna()]
    censored = df[df["pIC50_Censored"] & df["Docking_Score_kcal_mol"].notna()]

    ax.scatter(measured["Docking_Score_kcal_mol"], measured["pIC50"], s=90,
               color=SERIES_BLUE, edgecolor="white", linewidth=1.2, zorder=3)
    ax.scatter(censored["Docking_Score_kcal_mol"], censored["pIC50"], s=110,
               facecolor="none", edgecolor=SERIES_ORANGE, linewidth=2, marker="v", zorder=3)

    for _, r in df.iterrows():
        if not np.isfinite(r["Docking_Score_kcal_mol"]) or not np.isfinite(r["pIC50"]):
            continue
        ax.annotate(r["Compound"], (r["Docking_Score_kcal_mol"], r["pIC50"]),
                    textcoords="offset points", xytext=(0, 12), ha="center",
                    fontsize=8.5, color=TEXT_SECONDARY)

    if len(measured) >= 3:
        rho, pval = stats.spearmanr(measured["Docking_Score_kcal_mol"], measured["pIC50"])
        fit_note = (f"Spearman ρ = {rho:.2f}  (p = {pval:.2f}, n = {len(measured)} measured) "
                    "— indicative only at this n")
    else:
        fit_note = "too few measured points for a correlation"

    ax.set_xlabel("Docking score (kcal/mol, more negative = better predicted binding)",
                  color=TEXT_PRIMARY, fontsize=10.5)
    ax.set_ylabel("Measured pIC$_{50}$  (MNK2)", color=TEXT_PRIMARY, fontsize=10.5)
    ax.set_title("Docking score vs measured MNK2 potency", loc="left",
                 color=TEXT_PRIMARY, fontsize=13, fontweight="bold", pad=38)
    ax.text(0, 1.085, fit_note, transform=ax.transAxes,
            color=TEXT_SECONDARY, fontsize=9)
    ax.text(0, 1.025, "▽ = inactive; pIC$_{50}$ plotted as an upper bound, excluded from ρ",
            transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9)

    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(REFERENCE_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9.5)
    ax.margins(x=0.14, y=0.18)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------- Main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", default="compounds.csv")
    parser.add_argument("--summary", default="results/ic50_summary.csv")
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    merged = load_inputs(args.registry, args.summary)
    df = build_table(merged)

    table_path = outdir / "mnk2_triage_ranked.csv"
    df.round(4).to_csv(table_path, index=False)

    fig_path = outdir / "docking_vs_pic50.png"
    plot_docking_vs_potency(df, fig_path, args.dpi)

    print("\nMNK2 (PDB 6CJ5) ranked candidate table")
    print("=" * 108)
    header = (f"{'#':<4}{'Compound':<15}{'Dock':>7}{'IC50':>13}{'pIC50':>7}{'MW':>8}"
              f"{'AlogP':>7}{'HBD':>5}{'HBA':>5}{'RotB':>6}{'Ro5':>6}{'LE':>6}{'LLE':>7}"
              f"{'Score':>7}  {'Call'}")
    print(header)
    print("-" * 108)
    for _, r in df.iterrows():
        ro5 = "pass" if r["Lipinski_Ro5_Pass"] else f"{r['Lipinski_Violations']}x"
        pic = f"{r['pIC50']:.2f}" + ("*" if r["pIC50_Censored"] else "")
        print(f"{r['Rank']:<4}{r['Compound']:<15}{r['Docking_Score_kcal_mol']:>7.2f}"
              f"{r['IC50_Display']:>13}{pic:>7}{r['MW']:>8.1f}{r['AlogP']:>7.2f}"
              f"{r['HBD']:>5.0f}{r['HBA']:>5.0f}{r['RotB']:>6.0f}{ro5:>6}"
              f"{r['LE']:>6.2f}{r['LLE']:>7.2f}{r['Composite_Score']:>7.3f}  {r['Triage_Call']}")
    print("-" * 108)
    print("* censored: no measurable IC50 at the top dose; pIC50 shown is an upper bound.")
    print(f"Composite score weights: {WEIGHTS} (min-max normalised within this set only).\n")

    for _, r in df.iterrows():
        print(f"  {r['Compound']:<15} {r['Triage_Call']:<14} {r['Triage_Reason']}")

    flagged = df[~df["SMILES_Provenance"].astype(str).str.startswith("VERIFIED")]
    if len(flagged):
        print("\nSTRUCTURE PROVENANCE WARNINGS - do not report these as real structures:")
        for _, r in flagged.iterrows():
            print(f"  {r['Compound']:<15} {str(r['SMILES_Provenance'])[:96]}")

    print(f"\nWrote {table_path}\nWrote {fig_path} ({args.dpi} dpi)")


if __name__ == "__main__":
    main()
