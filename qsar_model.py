"""
QSAR model for MNK2 potency, trained on real ChEMBL data.

Trains a random forest to predict pIC50 from structure, using the 1,300+ human MNK2
compounds pulled by fetch_chembl_bioactivity.py, then predicts our own compounds.

The point of this script is the VALIDATION, not the model
    A random train/test split scatters close analogues of the same chemical series
    across both sides. The model then "predicts" a test compound whose near-twin it
    has already memorised, and R2 looks excellent. That number is a lie: in a real
    project you are always predicting NEW chemistry.

    So this script runs both splits and reports them side by side:
        random split   -> the flattering, leaky number
        scaffold split -> whole Bemis-Murcko scaffolds held out, so no series
                          appears in both train and test. This is the honest number.
    The gap between them is the leakage, and it is printed explicitly.

Applicability domain
    A model is only trustworthy for compounds resembling what it was trained on. For
    every prediction we report the maximum Tanimoto similarity to any training
    compound. Below AD_SIMILARITY_FLOOR the prediction is flagged OUT OF DOMAIN and
    should not be used to make a decision.

Inputs
    results/chembl_mnk_bioactivity.csv   from fetch_chembl_bioactivity.py
    compounds.csv                        our compounds, for prediction

Outputs
    results/qsar_metrics.csv       random vs scaffold performance
    results/qsar_predictions.csv   predictions for our compounds + AD flags
    results/qsar_performance.png   observed vs predicted (scaffold split)
    models/qsar_mnk2_rf.joblib     the fitted model

Usage
    python qsar_model.py
    python qsar_model.py --fp-bits 4096 --trees 1000 --seed 7
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

RDLogger.DisableLog("rdApp.*")

PRIMARY_TARGET = "CHEMBL4204"   # human MNK2
TEST_FRACTION = 0.25
AD_SIMILARITY_FLOOR = 0.30      # below this, a prediction is out of domain

# Interpretable descriptors appended to the fingerprint
DESCRIPTORS = {
    "MW": Descriptors.MolWt,
    "AlogP": Descriptors.MolLogP,
    "HBD": Descriptors.NumHDonors,
    "HBA": Descriptors.NumHAcceptors,
    "RotB": Descriptors.NumRotatableBonds,
    "TPSA": Descriptors.TPSA,
    "HeavyAtoms": lambda m: m.GetNumHeavyAtoms(),
    "FractionCSP3": Descriptors.FractionCSP3,
    "RingCount": Descriptors.RingCount,
    "AromaticRings": lambda m: sum(1 for r in m.GetRingInfo().AtomRings()
                                   if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r)),
}

TEXT_PRIMARY, TEXT_SECONDARY = "#191919", "#666666"
GRID_COLOR, REFERENCE_COLOR = "#e6e6e6", "#b3b3b3"
SERIES_BLUE, SERIES_ORANGE = "#257de0", "#f47230"


# ------------------------------------------------------------------ features
def featurize(smiles_list, fp_bits, radius=2):
    """Morgan fingerprint + interpretable descriptors. Returns (X, valid_mask, fps)."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_bits)
    rows, fps, valid = [], [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            valid.append(False)
            continue
        fp = gen.GetFingerprint(mol)
        arr = np.zeros((fp_bits,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        desc = [float(fn(mol)) for fn in DESCRIPTORS.values()]
        rows.append(np.concatenate([arr, desc]))
        fps.append(fp)
        valid.append(True)
    X = np.vstack(rows) if rows else np.empty((0, fp_bits + len(DESCRIPTORS)))
    return X, np.array(valid), fps


def scaffold_of(smiles):
    """Bemis-Murcko generic scaffold; empty string for acyclic or unparseable."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return ""
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core))
    except Exception:
        return ""


def scaffold_split(smiles, test_fraction, seed):
    """Hold out whole scaffold groups, so no chemical series spans train and test."""
    groups = defaultdict(list)
    for i, smi in enumerate(smiles):
        groups[scaffold_of(smi)].append(i)

    # Largest scaffold groups fill the training set first (the DeepChem convention).
    # The test set is then made of the rarer frameworks — novel chemistry, which is
    # the harder and more honest ask, and the situation you are actually in when
    # screening a new series.
    rng = np.random.default_rng(seed)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), rng.random()))

    n_train_target = len(smiles) - int(round(len(smiles) * test_fraction))
    train_idx, test_idx = [], []
    for group in ordered:
        if len(train_idx) < n_train_target:
            train_idx.extend(group)
        else:
            test_idx.extend(group)

    if not test_idx or not train_idx:
        sys.exit("ERROR: scaffold split produced an empty side; too few scaffolds.")
    return np.array(train_idx), np.array(test_idx), len(groups)


# ------------------------------------------------------------------ evaluation
def evaluate(model, X_tr, y_tr, X_te, y_te, label):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    rho, _ = stats.spearmanr(y_te, pred)
    baseline = DummyRegressor(strategy="mean").fit(X_tr, y_tr)
    return {
        "Split": label,
        "N_train": len(y_tr),
        "N_test": len(y_te),
        "R2": r2_score(y_te, pred),
        "RMSE_log_units": float(np.sqrt(mean_squared_error(y_te, pred))),
        "Spearman_rho": rho,
        "Baseline_R2_mean_predictor": r2_score(y_te, baseline.predict(X_te)),
    }, pred


def applicability_domain(query_fps, train_fps):
    """Max Tanimoto similarity of each query to the training set."""
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
                     if train_fps else 0.0 for fp in query_fps])


# ------------------------------------------------------------------ plotting
def plot_performance(y_true, y_pred, metrics, out_path, dpi):
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    lo = min(y_true.min(), y_pred.min()) - 0.3
    hi = max(y_true.max(), y_pred.max()) + 0.3

    ax.plot([lo, hi], [lo, hi], color=REFERENCE_COLOR, linewidth=1.2,
            linestyle="--", zorder=1)
    for offset in (1, -1):
        ax.plot([lo, hi], [lo + offset, hi + offset], color=GRID_COLOR,
                linewidth=1, zorder=1)
    ax.scatter(y_true, y_pred, s=42, color=SERIES_BLUE, alpha=0.55,
               edgecolor="white", linewidth=0.6, zorder=3)

    within = np.mean(np.abs(y_pred - y_true) <= 1.0) * 100
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed pIC$_{50}$ (ChEMBL)", color=TEXT_PRIMARY, fontsize=10.5)
    ax.set_ylabel("Predicted pIC$_{50}$", color=TEXT_PRIMARY, fontsize=10.5)
    ax.set_title("QSAR performance on held-out scaffolds", loc="left",
                 color=TEXT_PRIMARY, fontsize=13, fontweight="bold", pad=58)
    ax.text(0, 1.085, f"R² = {metrics['R2']:.2f}   ·   RMSE = "
                      f"{metrics['RMSE_log_units']:.2f} log units   ·   "
                      f"ρ = {metrics['Spearman_rho']:.2f}   ·   n = {metrics['N_test']}",
            transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9)
    ax.text(0, 1.025, f"Dashed = perfect; thin lines = ±1 log unit "
                      f"({within:.0f}% of predictions fall inside)",
            transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9)

    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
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
    parser.add_argument("--chembl", default="results/chembl_mnk_bioactivity.csv")
    parser.add_argument("--registry", default="compounds.csv")
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--modeldir", default="models")
    parser.add_argument("--fp-bits", type=int, default=2048)
    parser.add_argument("--trees", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    chembl_path = Path(args.chembl)
    if not chembl_path.exists():
        sys.exit(f"ERROR: {chembl_path} not found.\n"
                 "       Run: python fetch_chembl_bioactivity.py")

    outdir, modeldir = Path(args.outdir), Path(args.modeldir)
    outdir.mkdir(parents=True, exist_ok=True)
    modeldir.mkdir(parents=True, exist_ok=True)

    # --- Training data: real, measured MNK2 potencies
    df = pd.read_csv(chembl_path)
    df = df[(df["target_chembl_id"] == PRIMARY_TARGET)
            & df["SMILES"].notna() & df["Median_pIC50"].notna()].copy()
    print(f"Training set: {len(df):,} ChEMBL compounds with measured MNK2 pIC50")

    X, valid, fps = featurize(df["SMILES"].tolist(), args.fp_bits)
    df = df[valid].reset_index(drop=True)
    y = df["Median_pIC50"].to_numpy()
    print(f"Featurized: {X.shape[0]:,} molecules x {X.shape[1]:,} features "
          f"({args.fp_bits} Morgan bits + {len(DESCRIPTORS)} descriptors)")

    def make_model():
        return RandomForestRegressor(n_estimators=args.trees, random_state=args.seed,
                                     n_jobs=-1, min_samples_leaf=1)

    # --- Split 1: random (the flattering, leaky number)
    tr_r, te_r = train_test_split(np.arange(len(y)), test_size=TEST_FRACTION,
                                  random_state=args.seed)
    m_random, _ = evaluate(make_model(), X[tr_r], y[tr_r], X[te_r], y[te_r],
                           "random (LEAKY - analogues span both sides)")

    # --- Split 2: scaffold (the honest number)
    tr_s, te_s, n_scaffolds = scaffold_split(df["SMILES"].tolist(),
                                             TEST_FRACTION, args.seed)
    model = make_model()
    m_scaffold, pred_s = evaluate(model, X[tr_s], y[tr_s], X[te_s], y[te_s],
                                  "scaffold (HONEST - new chemistry)")
    print(f"Scaffold groups: {n_scaffolds:,} distinct Bemis-Murcko frameworks")

    metrics = pd.DataFrame([m_random, m_scaffold])
    metrics.round(4).to_csv(outdir / "qsar_metrics.csv", index=False)

    print("\nValidation — the same model, two ways of splitting the data:")
    print(f"  {'Split':<46}{'R2':>8}{'RMSE':>8}{'rho':>8}")
    for _, r in metrics.iterrows():
        print(f"  {r['Split']:<46}{r['R2']:>8.3f}{r['RMSE_log_units']:>8.3f}"
              f"{r['Spearman_rho']:>8.3f}")
    gap = m_random["R2"] - m_scaffold["R2"]
    print(f"\n  Leakage inflates R2 by {gap:.3f} "
          f"({m_random['R2']:.3f} -> {m_scaffold['R2']:.3f}). "
          "Quote the scaffold number.")
    print(f"  Mean-predictor baseline R2: {m_scaffold['Baseline_R2_mean_predictor']:.3f} "
          "(a model must beat this to be worth anything)")

    plot_performance(y[te_s], pred_s, m_scaffold,
                     outdir / "qsar_performance.png", args.dpi)

    # --- Refit on everything, then predict our compounds
    final = make_model()
    final.fit(X, y)
    joblib.dump({"model": final, "fp_bits": args.fp_bits,
                 "descriptors": list(DESCRIPTORS)}, modeldir / "qsar_mnk2_rf.joblib")

    registry = pd.read_csv(args.registry)
    Xq, valid_q, fps_q = featurize(registry["smiles"].tolist(), args.fp_bits)
    reg = registry[valid_q].reset_index(drop=True)
    pred_q = final.predict(Xq)
    sim = applicability_domain(fps_q, fps)

    # A compound that is itself in the training set is being RECALLED, not predicted.
    # Flag it, or its agreement with experiment will be mistaken for model skill.
    train_canon = {Chem.MolToSmiles(m) for m in
                   (Chem.MolFromSmiles(s) for s in df["SMILES"]) if m is not None}
    in_train = [bool(m is not None and Chem.MolToSmiles(m) in train_canon)
                for m in (Chem.MolFromSmiles(s) for s in reg["smiles"])]

    out = pd.DataFrame({
        "Compound": reg["compound_id"],
        "Role": reg["role"],
        "Docking_Score_kcal_mol": reg["docking_score_kcal_mol"],
        "Predicted_pIC50": pred_q.round(3),
        "Predicted_IC50_nM": (10 ** (9 - pred_q)).round(1),
        "Max_Tanimoto_to_Training": sim.round(3),
        "In_Applicability_Domain": sim >= AD_SIMILARITY_FLOOR,
        "In_Training_Set": in_train,
    })
    # Assay ground truth for comparison, where we have it
    if "true_ic50_nM" in reg.columns:
        out["Simulated_Assay_IC50_nM"] = reg["true_ic50_nM"].astype(float).round(1)
        out["Simulated_Assay_pIC50"] = (9 - np.log10(
            reg["true_ic50_nM"].astype(float))).round(3)
        out["Prediction_Error_log"] = (out["Predicted_pIC50"]
                                       - out["Simulated_Assay_pIC50"]).round(3)
    out.to_csv(outdir / "qsar_predictions.csv", index=False)

    print("\nPredictions for our compounds:")
    print(f"  {'Compound':<15}{'pred pIC50':>11}{'pred IC50':>12}"
          f"{'max Tanimoto':>14}  domain")
    for _, r in out.iterrows():
        if r["In_Training_Set"]:
            flag = "IN TRAINING SET - recalled, not predicted"
        elif r["In_Applicability_Domain"]:
            flag = "in domain"
        else:
            flag = "OUT OF DOMAIN"
        print(f"  {r['Compound']:<15}{r['Predicted_pIC50']:>11.2f}"
              f"{r['Predicted_IC50_nM']:>10.0f} nM{r['Max_Tanimoto_to_Training']:>14.2f}"
              f"  {flag}")

    n_train_leak = int(out["In_Training_Set"].sum())
    if n_train_leak:
        print(f"\n  {n_train_leak} compound(s) are themselves in the training data. "
              "The model memorised them, so agreement with experiment there says "
              "nothing about its skill on new chemistry.")

    n_out = int((~out["In_Applicability_Domain"]).sum())
    if n_out:
        print(f"  {n_out} compound(s) sit outside the training chemistry "
              f"(Tanimoto < {AD_SIMILARITY_FLOOR}). The model has not seen anything "
              "like them; do not act on those numbers.")
        print("  Note the symptom: out-of-domain predictions all collapse toward the "
              "training mean, which is what a random forest does when it recognises "
              "nothing — near-identical pIC50s are the tell, not a real finding.")

    print(f"\nWrote {outdir / 'qsar_metrics.csv'}")
    print(f"Wrote {outdir / 'qsar_predictions.csv'}")
    print(f"Wrote {outdir / 'qsar_performance.png'}")
    print(f"Wrote {modeldir / 'qsar_mnk2_rf.joblib'}")


if __name__ == "__main__":
    main()
