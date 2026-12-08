"""
Simulate 96-well plate reader exports for an MNK2 kinase inhibition assay.

Target : MNK2 (MKNK2) kinase domain, PDB 6CJ5
Assay  : ADP-Glo style luminescent kinase assay. Signal (RLU) tracks ADP produced,
         so an inhibitor LOWERS the signal. Reported as % kinase activity vs DMSO.

Compounds, docking scores and ground-truth potencies are read from compounds.csv,
which is the single source of truth shared with mnk2_hit_triage.py. Edit that file
(for example to drop in real ZINC SMILES) rather than editing this script.

Plate layout (8 rows A-H x 12 columns), THREE compounds per plate:
    Col 1        : Positive control - DMSO vehicle, uninhibited enzyme (max signal)
    Cols 2-4     : compound 1, rows A-H = 8 concentrations, triplicate columns
    Cols 5-7     : compound 2, same
    Cols 8-10    : compound 3, same (buffer blanks if the plate holds only 2 compounds)
    Col 11       : rows A-D positive control, rows E-H negative control
    Col 12       : Negative control - no-enzyme / EDTA-quenched background (min signal)

Five compounds therefore need two plates (5 x 8 x 3 = 120 compound wells > 96):
    Plate P1 : the three ZINC virtual screening hits
    Plate P2 : designed lead + reference inhibitor, columns 8-10 buffer blanks

Concentrations: 8-point, 1:5 serial dilution from 100 uM (row A) to 0.00128 uM (row H).

Realism built in:
    * 4PL ground-truth response per compound (different potency, slope, efficacy)
    * Multiplicative well-to-well noise (~5% CV) plus additive reader background noise
    * Mild edge effect (evaporation) that lowers signal in outer wells
    * Instrument metadata header block before the data table, like real reader exports

Usage:
    python generate_plate_data.py                      # writes plate_MNK2_P1.csv, _P2.csv
    python generate_plate_data.py --seed 7 --prefix run2_
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = list("ABCDEFGH")
N_COLS = 12
COMPOUNDS_PER_PLATE = 3
COMPOUND_COLUMN_BLOCKS = [[2, 3, 4], [5, 6, 7], [8, 9, 10]]

TOP_CONC_UM = 100.0
DILUTION_FACTOR = 5.0   # ~4.9 log units: brackets both plateaus for nM-to-uM inhibitors
N_CONC = 8

# Raw signal levels (RLU)
MAX_SIGNAL = 850_000      # uninhibited MNK2 + DMSO
MIN_SIGNAL = 12_000       # no-enzyme background
PROPORTIONAL_CV = 0.05    # pipetting / enzyme variability
BACKGROUND_SD = 2_500     # additive reader noise
EDGE_EFFECT = 0.04        # outer wells read ~4% low from evaporation

POS_LABEL = "Positive Control"
NEG_LABEL = "Negative Control"
SAMPLE_LABEL = "Sample"
BLANK_LABEL = "Blank"

POS_COMPOUND = "DMSO 1% (uninhibited MNK2)"
NEG_COMPOUND = "No-enzyme control (EDTA quenched)"
BLANK_COMPOUND = "Assay buffer blank"

REGISTRY_COLUMNS = ["compound_id", "docking_score_kcal_mol", "true_ic50_nM",
                    "true_hill", "true_top_pct", "true_bottom_pct"]


def four_pl(conc_um, ic50_um, hill, top, bottom):
    """Decreasing 4-parameter logistic: % kinase activity as a function of concentration."""
    return bottom + (top - bottom) / (1.0 + (conc_um / ic50_um) ** hill)


def load_registry(path):
    """Read compounds.csv and return the per-compound simulation parameters."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"ERROR: compound registry not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REGISTRY_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"ERROR: {path} is missing required columns: {missing}")
    if df["compound_id"].duplicated().any():
        raise SystemExit(f"ERROR: duplicate compound_id values in {path}")
    return df


def build_plate_layout(plate_compounds, plate_id):
    """Return a list of dicts describing what was dispensed into every well of one plate."""
    concs = TOP_CONC_UM / DILUTION_FACTOR ** np.arange(N_CONC)
    layout = []
    for r_idx, row in enumerate(ROWS):
        for col in range(1, N_COLS + 1):
            well = {"Plate ID": plate_id, "Well": f"{row}{col}", "Row": row, "Column": col}
            block = next((i for i, cols in enumerate(COMPOUND_COLUMN_BLOCKS) if col in cols), None)

            if col == 1 or (col == 11 and r_idx < 4):
                well.update({"Sample Type": POS_LABEL, "Compound": POS_COMPOUND,
                             "Concentration (uM)": np.nan, "Replicate": np.nan})
            elif col == 12 or (col == 11 and r_idx >= 4):
                well.update({"Sample Type": NEG_LABEL, "Compound": NEG_COMPOUND,
                             "Concentration (uM)": np.nan, "Replicate": np.nan})
            elif block is not None and block < len(plate_compounds):
                cpd = plate_compounds[block]
                well.update({"Sample Type": SAMPLE_LABEL, "Compound": cpd["compound_id"],
                             "Concentration (uM)": round(float(concs[r_idx]), 8),
                             "Replicate": COMPOUND_COLUMN_BLOCKS[block].index(col) + 1})
            else:
                # Plate holds fewer than three compounds: unused block runs as buffer blanks.
                well.update({"Sample Type": BLANK_LABEL, "Compound": BLANK_COMPOUND,
                             "Concentration (uM)": np.nan, "Replicate": np.nan})
            layout.append(well)
    return layout


def simulate_signal(layout, params_by_id, rng):
    """Convert each well's contents into a noisy RLU reading."""
    readings = []
    for well in layout:
        if well["Sample Type"] == POS_LABEL:
            pct = 100.0
        elif well["Sample Type"] in (NEG_LABEL, BLANK_LABEL):
            pct = 0.0
        else:
            p = params_by_id[well["Compound"]]
            pct = four_pl(well["Concentration (uM)"], p["ic50_um"], p["hill"], p["top"], p["bottom"])

        expected = MIN_SIGNAL + (MAX_SIGNAL - MIN_SIGNAL) * pct / 100.0
        signal = expected * rng.normal(1.0, PROPORTIONAL_CV) + rng.normal(0.0, BACKGROUND_SD)

        if well["Row"] in ("A", "H") or well["Column"] in (1, N_COLS):
            signal *= 1.0 - EDGE_EFFECT

        readings.append(max(int(round(signal)), 0))
    return readings


def write_export(df, path, plate_id, seed, now):
    """Write a reader-style export: metadata block, blank line, then the data table."""
    metadata = [
        ("Software Version", "ReaderControl 4.2.1 (simulated)"),
        ("Instrument", "Multimode Microplate Reader"),
        ("Plate Type", "96-well white, flat bottom, non-binding surface"),
        ("Plate ID", plate_id),
        ("Project", "MSc - MNK2 (MKNK2) inhibitor discovery"),
        ("Target", "MNK2 kinase domain (PDB 6CJ5)"),
        ("Assay", "MNK2 kinase inhibition - ADP-Glo luminescent readout"),
        ("Substrate", "eIF4E peptide, ATP at Km (10 uM)"),
        ("Read Mode", "Luminescence, integration 1000 ms"),
        ("Read Date", f"{now:%Y-%m-%d}"),
        ("Read Time", f"{now:%H:%M:%S}"),
        ("Temperature (C)", "25.1"),
        ("Simulation Seed", str(seed)),
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)  # quotes values that contain commas
        writer.writerows(metadata)
        writer.writerow([])
        df.to_csv(fh, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", default="compounds.csv", help="compound registry CSV")
    parser.add_argument("--prefix", default="", help="prefix for output file names")
    parser.add_argument("--outdir", default=".", help="directory for the plate CSVs")
    parser.add_argument("--seed", type=int, default=42, help="random seed for reproducibility")
    args = parser.parse_args()

    registry = load_registry(args.registry)
    params_by_id = {
        r["compound_id"]: {
            "ic50_um": float(r["true_ic50_nM"]) / 1000.0,
            "hill": float(r["true_hill"]),
            "top": float(r["true_top_pct"]),
            "bottom": float(r["true_bottom_pct"]),
        }
        for _, r in registry.iterrows()
    }

    rng = np.random.default_rng(args.seed)
    now = datetime.now()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    records = registry.to_dict("records")
    chunks = [records[i:i + COMPOUNDS_PER_PLATE]
              for i in range(0, len(records), COMPOUNDS_PER_PLATE)]

    print(f"Target: MNK2 (PDB 6CJ5) | {len(records)} compounds over {len(chunks)} plate(s) "
          f"| seed {args.seed}")

    for p_idx, plate_compounds in enumerate(chunks, start=1):
        plate_id = f"PLT-MNK2-{now:%Y%m%d}-P{p_idx}"
        layout = build_plate_layout(plate_compounds, plate_id)
        df = pd.DataFrame(layout)
        df["Luminescence (RLU)"] = simulate_signal(layout, params_by_id, rng)
        df["Replicate"] = df["Replicate"].astype("Int64")

        path = outdir / f"{args.prefix}plate_MNK2_P{p_idx}.csv"
        write_export(df, path, plate_id, args.seed, now)

        counts = df["Sample Type"].value_counts()
        names = ", ".join(c["compound_id"] for c in plate_compounds)
        print(f"\n{plate_id} -> {path}  ({len(df)} wells)")
        print(f"  compounds: {names}")
        for label in (SAMPLE_LABEL, POS_LABEL, NEG_LABEL, BLANK_LABEL):
            if counts.get(label, 0):
                print(f"    {label:<17} {counts[label]:>3} wells")

    print("\nGround-truth IC50s used by the simulation (analysis should recover these):")
    for r in records:
        print(f"  {r['compound_id']:<14} {float(r['true_ic50_nM']):>10,.0f} nM"
              f"   docking {float(r['docking_score_kcal_mol']):>6.2f} kcal/mol")


if __name__ == "__main__":
    main()
