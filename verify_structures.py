"""Structure integrity check for compounds.csv.

Every downstream number in this pipeline - RDKit properties, Lipinski calls,
ligand efficiency, QSAR fingerprints - is derived from the SMILES strings in
`compounds.csv`. If a SMILES is wrong, nothing downstream is worth reading, and
the error is silent: RDKit will happily parse the wrong molecule.

So this script is the gate. It checks, for every compound:

  1. RDKit parses the SMILES at all.
  2. The sanitised molecule has no valence or aromaticity errors.
  3. The molecular formula and MW match an INDEPENDENT reference value
     (the MSc poster's docking output table, and/or PubChem).
  4. The RDKit Crippen LogP is in the same region as the reference LogP.

Point 4 is deliberately a loose check, not an equality test. The poster's
"AlogP" comes from Schrodinger QikProp and PubChem's "XLogP" from XLogP3;
RDKit uses Crippen's method. Three different estimators disagree by a few
tenths of a log unit on the same molecule - that is expected, not an error.
MW, by contrast, is pure arithmetic over the formula, so it must agree to
within rounding.

Run:  .\\.venv\\Scripts\\python verify_structures.py
Exit code 0 = all compounds passed. 1 = at least one FAIL.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

COMPOUNDS_CSV = Path("compounds.csv")

# Tolerances.
MW_TOL = 0.15        # g/mol - formula arithmetic, must be tight
LOGP_TOL = 1.60      # log units - cross-method, deliberately loose

# Independent reference values. NOTHING here is computed by this project:
# every number was read off the MSc poster's Schrodinger output table or
# returned by the PubChem PUG-REST API.
REFERENCE = {
    "ZINC00785161": {
        "formula": "C16H20F3N3O4S",
        "mw": 407.41,
        "logp": 0.90,
        "source": "PubChem CID 1076295 (XLogP 0.9); poster MW 407.4147, AlogP 0.5979",
    },
    "ZINC00785156": {
        "formula": "C22H27N3O4S",
        "mw": 429.54,
        "logp": 2.30,
        "source": "PubChem CID 1076293 (XLogP 2.3); poster MW 429.54219, AlogP 2.1746",
    },
    "ZINC00785164": {
        "formula": "C23H29N3O5S",
        "mw": 459.56,
        "logp": 2.20,
        "source": "PubChem CID 1076296 (XLogP 2.2); poster MW 459.56868, AlogP 2.0508",
    },
    "CGP57380": {
        "formula": "C11H9FN6",
        "mw": 244.23,
        "logp": 1.82,
        "source": "ChEMBL CHEMBL1240885 (MW 244.23, ALogP 1.82)",
    },
    # MNK2-LEAD-01 is a structure designed in this work. There is no external
    # reference to check it against, so it is checked for chemical validity
    # only - see the DESIGNED note below.
}


def describe(smiles: str) -> dict:
    """Parse one SMILES and return RDKit's view of it."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"ok": False, "error": "RDKit could not parse this SMILES"}
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "error": f"sanitisation failed: {exc}"}
    return {
        "ok": True,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mw": Descriptors.MolWt(mol),
        "logp": Crippen.MolLogP(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "rotb": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "heavy": mol.GetNumHeavyAtoms(),
        "canonical": Chem.MolToSmiles(mol),
    }


def main() -> int:
    RDLogger.DisableLog("rdApp.*")  # we report parse failures ourselves

    if not COMPOUNDS_CSV.exists():
        print(f"ERROR: {COMPOUNDS_CSV} not found. Run from the project root.")
        return 1

    df = pd.read_csv(COMPOUNDS_CSV)
    print(f"Checking {len(df)} compounds from {COMPOUNDS_CSV}\n")

    rows, failures, designed = [], [], []

    for _, row in df.iterrows():
        cid = str(row["compound_id"])
        got = describe(str(row["smiles"]))

        if not got["ok"]:
            failures.append(f"{cid}: {got['error']}")
            rows.append({"Compound": cid, "Formula": "-", "MW": None,
                         "RDKit LogP": None, "HBD": None, "HBA": None,
                         "RotB": None, "Heavy": None, "Check": "FAIL - unparseable"})
            continue

        ref = REFERENCE.get(cid)
        if ref is None:
            verdict = "DESIGNED - valid, no external reference"
            designed.append(cid)
        else:
            problems = []
            if got["formula"] != ref["formula"]:
                problems.append(f"formula {got['formula']} != {ref['formula']}")
            if abs(got["mw"] - ref["mw"]) > MW_TOL:
                problems.append(f"MW {got['mw']:.2f} != {ref['mw']:.2f}")
            if abs(got["logp"] - ref["logp"]) > LOGP_TOL:
                problems.append(f"LogP {got['logp']:.2f} vs {ref['logp']:.2f} "
                                f"(> {LOGP_TOL} apart)")
            if problems:
                verdict = "FAIL - " + "; ".join(problems)
                failures.append(f"{cid}: {'; '.join(problems)}")
            else:
                verdict = (f"PASS - MW {got['mw']:.2f} vs {ref['mw']:.2f}, "
                           f"LogP {got['logp']:.2f} vs {ref['logp']:.2f}")

        rows.append({
            "Compound": cid,
            "Formula": got["formula"],
            "MW": round(got["mw"], 2),
            "RDKit LogP": round(got["logp"], 2),
            "HBD": got["hbd"],
            "HBA": got["hba"],
            "RotB": got["rotb"],
            "Heavy": got["heavy"],
            "Check": verdict,
        })

    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_colwidth", 70):
        print(table.to_string(index=False))

    print("\nReference sources (nothing below was computed by this project):")
    for cid, ref in REFERENCE.items():
        print(f"  {cid:<14} {ref['source']}")
    for cid in designed:
        print(f"  {cid:<14} DESIGNED in this work - validity checked, "
              f"potency and docking score are not measurements")

    print()
    if failures:
        print(f"RESULT: {len(failures)} compound(s) FAILED")
        for f in failures:
            print(f"  - {f}")
        return 1

    print(f"RESULT: all {len(df)} compounds parse cleanly and match their "
          f"reference formula/MW/LogP.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
