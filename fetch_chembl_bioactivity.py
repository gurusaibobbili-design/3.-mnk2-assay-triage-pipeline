"""
Fetch real MNK1 / MNK2 bioactivity data from ChEMBL and benchmark our compounds
against it.

Why this exists
    Every IC50 elsewhere in this project is simulated. This script pulls MEASURED,
    published potencies so there is a real yardstick: it answers "is a 20 nM MNK2
    lead actually good, or merely good-looking?"

Targets (human, single protein)
    CHEMBL4204  MNK2 (MKNK2)  <- our project target, PDB 6CJ5
    CHEMBL4718  MNK1 (MKNK1)  <- selectivity counter-target

What it does
    1. Pages the ChEMBL REST API for all IC50 activities on those targets.
    2. Caches the raw pull to data/ so re-runs are offline and reproducible.
    3. Cleans it the way a screening group would:
         - keep standard_relation '=' only (drop censored '>' / '<' values)
         - keep nM units and positive values
         - drop records ChEMBL itself flagged (data_validity_comment)
         - drop potential duplicates
    4. Converts to pIC50 and aggregates to one row per molecule (median across papers).
    5. Writes a per-molecule table and a figure placing OUR compounds on the real
       potency distribution.

Outputs
    data/chembl_raw_<TARGET>.csv          raw API pull (cache)
    results/chembl_mnk_bioactivity.csv    cleaned, one row per molecule per target
    results/chembl_potency_benchmark.png  real MNK2 potency distribution vs our hits

Usage
    python fetch_chembl_bioactivity.py
    python fetch_chembl_bioactivity.py --refresh        # re-download, ignore cache
    python fetch_chembl_bioactivity.py --types IC50 Ki
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

API_ROOT = "https://www.ebi.ac.uk/chembl/api/data"
# Generic client string: no personal or project-identifying information.
HEADERS = {"User-Agent": "assay-pipeline-script/1.0 (python-requests)"}
PAGE_SIZE = 1000
TIMEOUT = 60
MAX_RETRIES = 3

TARGETS = {
    "CHEMBL4204": "MNK2",
    "CHEMBL4718": "MNK1",
}
PRIMARY_TARGET = "CHEMBL4204"

FIELDS = [
    "molecule_chembl_id", "molecule_pref_name", "canonical_smiles",
    "standard_type", "standard_relation", "standard_value", "standard_units",
    "pchembl_value", "assay_chembl_id", "assay_description", "assay_type",
    "document_chembl_id", "document_year", "document_journal",
    "target_chembl_id", "target_pref_name",
    "data_validity_comment", "activity_comment", "potential_duplicate",
]

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
REFERENCE_COLOR = "#b3b3b3"
HIST_COLOR = "#9dc8f7"
SERIES_BLUE = "#257de0"
SERIES_ORANGE = "#f47230"
SERIES_GREEN = "#008a17"


# ------------------------------------------------------------------ fetching
def fetch_target_activities(target_id, standard_types):
    """Page through every matching activity record for one target."""
    rows, offset = [], 0
    type_filter = ",".join(standard_types)
    while True:
        params = {
            "target_chembl_id": target_id,
            "standard_type__in": type_filter,
            "format": "json",
            "limit": PAGE_SIZE,
            "offset": offset,
        }
        data = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = requests.get(f"{API_ROOT}/activity", params=params,
                                    headers=HEADERS, timeout=TIMEOUT)
                resp.raise_for_status()
                data = resp.json()
                break
            except requests.RequestException as exc:
                if attempt == MAX_RETRIES:
                    sys.exit(f"ERROR: ChEMBL request failed after {MAX_RETRIES} "
                             f"attempts for {target_id}: {exc}")
                wait = 2 ** attempt
                print(f"  request failed ({exc}); retrying in {wait}s")
                time.sleep(wait)

        batch = data.get("activities", [])
        rows.extend(batch)
        total = data.get("page_meta", {}).get("total_count", 0)
        offset += PAGE_SIZE
        print(f"  {target_id} ({TARGETS[target_id]}): {min(offset, total):,} / {total:,}")
        if offset >= total or not batch:
            break

    df = pd.DataFrame(rows)
    return df.reindex(columns=[c for c in FIELDS if c in df.columns])


def load_or_fetch(target_id, standard_types, datadir, refresh):
    cache = datadir / f"chembl_raw_{target_id}.csv"
    if cache.exists() and not refresh:
        print(f"  {target_id} ({TARGETS[target_id]}): using cache {cache} "
              "(pass --refresh to re-download)")
        return pd.read_csv(cache, low_memory=False)
    df = fetch_target_activities(target_id, standard_types)
    df.to_csv(cache, index=False)
    print(f"  cached -> {cache}")
    return df


# ------------------------------------------------------------------ cleaning
def clean(df):
    """Apply the filters a screening group would apply, reporting each drop."""
    steps = [("records pulled", len(df))]

    df = df[df["standard_relation"] == "="]
    steps.append(("relation is '=' (drop censored > / <)", len(df)))

    df = df[df["standard_units"] == "nM"]
    steps.append(("units are nM", len(df)))

    df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
    df = df[df["standard_value"] > 0]
    steps.append(("value present and > 0", len(df)))

    df = df[df["data_validity_comment"].isna()]
    steps.append(("no ChEMBL validity warning", len(df)))

    df = df[df["potential_duplicate"].fillna(0).astype(float) == 0]
    steps.append(("not flagged as duplicate", len(df)))

    df = df[df["canonical_smiles"].notna()]
    steps.append(("has a structure", len(df)))

    df = df.copy()
    df["pIC50"] = 9.0 - np.log10(df["standard_value"])
    return df, steps


def aggregate(df):
    """One row per molecule per target: median potency across independent reports."""
    grouped = df.groupby(["target_chembl_id", "molecule_chembl_id"], as_index=False).agg(
        Target=("target_pref_name", "first"),
        Molecule_Name=("molecule_pref_name", "first"),
        SMILES=("canonical_smiles", "first"),
        Standard_Type=("standard_type", lambda s: ";".join(sorted(set(s)))),
        N_Measurements=("standard_value", "size"),
        Median_IC50_nM=("standard_value", "median"),
        Min_IC50_nM=("standard_value", "min"),
        Max_IC50_nM=("standard_value", "max"),
        Median_pIC50=("pIC50", "median"),
        N_Papers=("document_chembl_id", pd.Series.nunique),
        Earliest_Year=("document_year", "min"),
        Latest_Year=("document_year", "max"),
    )
    # Spread across reports: a wide spread means the literature disagrees.
    grouped["Log_Spread"] = np.log10(grouped["Max_IC50_nM"] / grouped["Min_IC50_nM"]).round(2)
    grouped["Target_Label"] = grouped["target_chembl_id"].map(TARGETS)
    return grouped.sort_values(["Target_Label", "Median_pIC50"], ascending=[True, False])


def selectivity(per_molecule):
    """MNK2 vs MNK1 selectivity for compounds measured against both.

    Every kinase programme has to answer this. MNK1 and MNK2 are close paralogues, so
    a compound hitting both equally is a pan-MNK tool, not a selective probe — and
    any cell phenotype you see with it cannot be assigned to MNK2.
    """
    wide = per_molecule.pivot_table(index="molecule_chembl_id",
                                    columns="Target_Label",
                                    values="Median_IC50_nM", aggfunc="median")
    if not {"MNK1", "MNK2"}.issubset(wide.columns):
        return pd.DataFrame()

    both = wide.dropna(subset=["MNK1", "MNK2"]).copy()
    # > 1 means more potent on MNK2 than MNK1 (MNK2-selective).
    both["Selectivity_MNK1_over_MNK2"] = (both["MNK1"] / both["MNK2"]).round(2)
    both["Log_Selectivity"] = np.log10(both["MNK1"] / both["MNK2"]).round(3)

    names = (per_molecule.drop_duplicates("molecule_chembl_id")
             .set_index("molecule_chembl_id")[["Molecule_Name", "SMILES"]])
    both = both.join(names).reset_index()
    return both.sort_values("Selectivity_MNK1_over_MNK2", ascending=False)


# ------------------------------------------------------------------ plotting
def plot_benchmark(chembl, ours, out_path, dpi):
    """Place our compounds on the real MNK2 potency distribution."""
    mnk2 = chembl[chembl["target_chembl_id"] == PRIMARY_TARGET]
    vals = mnk2["Median_pIC50"].dropna()

    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.hist(vals, bins=np.arange(np.floor(vals.min()), np.ceil(vals.max()) + 0.25, 0.25),
            color=HIST_COLOR, edgecolor="white", linewidth=0.6, zorder=2)

    ymax = ax.get_ylim()[1]
    palette = [SERIES_BLUE, SERIES_ORANGE, SERIES_GREEN, "#6a4ce2", "#ee7fac"]
    for i, (_, r) in enumerate(ours.iterrows()):
        if not np.isfinite(r["pIC50"]):
            continue
        color = palette[i % len(palette)]
        style = (0, (4, 3)) if r["pIC50_Censored"] else "-"
        ax.axvline(r["pIC50"], color=color, linewidth=2, linestyle=style, zorder=3)
        ax.text(r["pIC50"], ymax * (0.96 - 0.085 * i),
                f" {r['Compound']}{' (inactive)' if r['pIC50_Censored'] else ''}",
                color=color, fontsize=9, va="top", ha="left", zorder=4)

    median_lit = vals.median()
    ax.axvline(median_lit, color=REFERENCE_COLOR, linewidth=1.2, linestyle=":", zorder=1)
    ax.text(median_lit, ymax * 0.02, f" literature median {median_lit:.1f} ",
            color=TEXT_SECONDARY, fontsize=8.5, va="bottom", ha="left")

    ax.set_xlabel("pIC$_{50}$  (higher = more potent;  6 = 1 µM,  9 = 1 nM)",
                  color=TEXT_PRIMARY, fontsize=10.5)
    ax.set_ylabel("Number of ChEMBL compounds", color=TEXT_PRIMARY, fontsize=10.5)
    ax.set_title("Our compounds vs published MNK2 potency", loc="left",
                 color=TEXT_PRIMARY, fontsize=13, fontweight="bold", pad=38)
    ax.text(0, 1.085, f"{len(vals):,} compounds with measured MNK2 IC50 in ChEMBL "
                      "(CHEMBL4204, human)", transform=ax.transAxes,
            color=TEXT_SECONDARY, fontsize=9)
    ax.text(0, 1.025, "Vertical lines = this project's compounds (simulated potencies); "
                      "dashed = no measurable IC50",
            transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9)

    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(REFERENCE_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--types", nargs="+", default=["IC50"],
                        help="ChEMBL standard_type values to pull (default: IC50)")
    parser.add_argument("--refresh", action="store_true", help="ignore the cache")
    parser.add_argument("--triage", default="results/mnk2_triage_ranked.csv",
                        help="our ranked table, for the benchmark figure")
    parser.add_argument("--datadir", default="data")
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    datadir, outdir = Path(args.datadir), Path(args.outdir)
    datadir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching {', '.join(args.types)} activities from ChEMBL "
          f"for {len(TARGETS)} targets")
    raw = pd.concat([load_or_fetch(t, args.types, datadir, args.refresh)
                     for t in TARGETS], ignore_index=True)

    cleaned, steps = clean(raw)
    print("\nCleaning (records surviving each filter):")
    for label, n in steps:
        print(f"  {label:<42} {n:>7,}")

    per_molecule = aggregate(cleaned)
    out_csv = outdir / "chembl_mnk_bioactivity.csv"
    per_molecule.round(4).to_csv(out_csv, index=False)

    print("\nUnique compounds with measured potency:")
    for tid, label in TARGETS.items():
        sub = per_molecule[per_molecule["target_chembl_id"] == tid]
        if sub.empty:
            continue
        print(f"  {label:<5} {len(sub):>5,} compounds   "
              f"median pIC50 {sub['Median_pIC50'].median():.2f}   "
              f"best {sub['Median_pIC50'].max():.2f} "
              f"({sub.loc[sub['Median_pIC50'].idxmax(), 'Min_IC50_nM']:.2f} nM)")

    # --- MNK2 vs MNK1 selectivity
    sel = selectivity(per_molecule)
    if not sel.empty:
        sel_path = outdir / "chembl_mnk_selectivity.csv"
        sel.round(4).to_csv(sel_path, index=False)
        n_sel = int((sel["Selectivity_MNK1_over_MNK2"] >= 10).sum())
        print(f"\nSelectivity: {len(sel):,} compounds measured against BOTH MNK1 and MNK2")
        print(f"  median MNK1/MNK2 ratio {sel['Selectivity_MNK1_over_MNK2'].median():.2f}x "
              f"(1.0 = equipotent, i.e. a pan-MNK compound)")
        print(f"  {n_sel} compound(s) are >=10x MNK2-selective")
        print(f"  Wrote {sel_path}")

    mnk2 = per_molecule[per_molecule["target_chembl_id"] == PRIMARY_TARGET]
    print(f"\nTop 10 most potent published MNK2 inhibitors:")
    for _, r in mnk2.nlargest(10, "Median_pIC50").iterrows():
        name = r["Molecule_Name"] if isinstance(r["Molecule_Name"], str) else r["molecule_chembl_id"]
        print(f"  {name[:34]:<34} {r['Median_IC50_nM']:>9.2f} nM  "
              f"pIC50 {r['Median_pIC50']:.2f}  (n={r['N_Measurements']}, "
              f"{r['N_Papers']} paper(s))")

    # Benchmark figure, if our triage table is available
    triage_path = Path(args.triage)
    if triage_path.exists():
        ours = pd.read_csv(triage_path)
        plot_benchmark(per_molecule, ours, outdir / "chembl_potency_benchmark.png", args.dpi)
        pct = [(ours_row["Compound"],
                100.0 * (mnk2["Median_pIC50"] < ours_row["pIC50"]).mean())
               for _, ours_row in ours.iterrows() if np.isfinite(ours_row["pIC50"])]
        print("\nWhere our compounds sit in the published MNK2 potency distribution:")
        for name, p in pct:
            print(f"  {name:<15} more potent than {p:5.1f}% of ChEMBL MNK2 compounds")
        print(f"\nWrote {outdir / 'chembl_potency_benchmark.png'}")
    else:
        print(f"\nNote: {triage_path} not found - skipping the benchmark figure. "
              "Run mnk2_hit_triage.py first.")

    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
