# CLAUDE.md

Permanent instructions for all sessions in this project.

## User profile

- **MSc Pharmaceutical Science graduate, UK.**
- MSc research project: *Computational Design of Novel MNK Kinase Inhibitors for
  Synergistic Cancer Therapy*.
  - Target: **MNK2 / MKNK2**, crystal structure **PDB 6CJ5**, selected from 13
    available MNK structures on resolution and relevance.
  - Protein prep: bond orders and missing loops corrected; Ramachandran analysis found
    6 sterically strained residues, which motivated a flexible docking strategy;
    OPLS4 energy minimisation to 0.3 Å atomic RMSD.
  - Docking: Glide **SP/XP** → **induced-fit docking**, grid built around the
    co-crystallised ligand.
  - Binding pocket residues: **Met162 (hinge)**, Phe159, Leu212, Asp226.
  - Headline result: designed ligand **−8.9 kcal/mol** vs reference **−7.5 kcal/mol**;
    top catalogue hits ZINC00785161 (−6.899), ZINC00785156 (−4.409),
    ZINC00785164 (−3.18).
  - Scientific rationale: dual MNK + mTOR targeting to overcome resistance in
    cap-dependent translation (eIF4E phosphorylation).
- Targeting hybrid wet-lab + data automation roles: **Assay Development, Screening,
  DMPK, QC / Analytical Scientist.**
- Assume real bench experience. Explain the **Python**, not the pharmacology — but do
  state plainly what a number means for the next experiment.

## Project goal

Build an end-to-end **Drug Discovery Assay & Compound Triage Pipeline**.

- Stack: `pandas`, `scipy`, `rdkit`, `scikit-learn`, `streamlit`.
- Components to connect:
  1. 96-well plate IC50 analysis (Z'-factor QC, 4PL curve fitting)
  2. Lipinski / drug-likeness filtering
  3. Public bioactivity data (e.g. ChEMBL)
  4. A visual web dashboard

**Current state: all four components are built, verified and portfolio-ready.** Six
pipeline stages plus a structure-integrity gate and a 14-page PDF walkthrough — see
`README.md` for the full result set.

## Interview quiz mode

When the user says **"quiz me"**, run a mock technical interview for the roles above.

- Ask **one question at a time** and wait for the answer. Never dump a question bank.
- Default mix, unless the user names a topic:
  - **Assay science** — Z'-factor and what a failing one means, signal:background,
    edge effects, DMSO tolerance, ATP concentration vs apparent IC50, relative vs
    absolute IC50, Hill slope, IC50 → Ki (Cheng–Prusoff), plate layout and controls.
  - **Data / Python** — why 4PL is fitted on log concentration, what `curve_fit`
    bounds are for, how to tell a real fit from an overfitted one, pandas merge and
    groupby, reproducibility and seeds.
  - **Cheminformatics** — Lipinski Ro5 and Veber, LE and LLE and when each misleads,
    Murcko scaffolds, Morgan fingerprints, Tanimoto similarity, applicability domain.
  - **Model validation** — random vs scaffold split, what leakage looks like, why R²
    alone is not enough, baseline comparison.
  - **This project** — be ready to be asked to defend any number in `README.md`.
- After each answer: say what was right, what was missing, and give the **one sentence
  a hiring manager would want to hear**. Keep it short.
- Ask follow-ups that probe depth ("what would you do if Z' came back at 0.3?") rather
  than recall.
- Flag honestly when an answer would not survive a sharp interviewer.

## Teaching style

- Concise, practical, structured in **short bullet points**.
- Always connect Python output to a real wet-lab decision. For example:
  - **Z' < 0.5** → the assay window is too noisy; fix the controls or the dispensing
    before trusting any IC50 from that plate.
  - **IC50 above the top tested dose** → not a hit; re-test at higher concentration or
    drop the compound. Never quote a fitted number from a curve that never crossed 50%.
  - **LogP > 5 / Ro5 failure** → solubility and permeability risk; expect assay
    artefacts and a harder DMPK path, even if the potency looks good.
- Flag when a result is an artefact of how the data was simulated rather than a finding.

## Workflow rule

- Teach **step-by-step, one small task per session**. Do not run ahead to later
  components.
- After writing or updating code, always close with these three headings:
  1. **What we just built**
  2. **What the scientific output means in a real lab**
  3. **The exact next step for tomorrow**

## Project conventions

- Virtual environment is `.venv`; run scripts as `.\.venv\Scripts\python <script>.py`
  (Windows / PowerShell).
- `compounds.csv` is the single source of truth for SMILES, docking scores and
  simulation ground truth. Edit it rather than hard-coding compounds in scripts.
- Keep simulated values clearly labelled as simulated, and keep SMILES provenance
  honest — never present an unverified or designed structure as a catalogue compound.

## Validation rules (non-negotiable)

- **Report a scaffold split, not a random one**, and state the applicability domain.
  A random split leaks analogues between train and test and inflates R² (here, 0.78
  versus an honest 0.60).
- **Never fit an IC50 to a curve that never crossed 50% inhibition.** Report
  `IC50 > top dose` with the maximum inhibition achieved.
- **Any new or edited SMILES must pass `verify_structures.py`** against an external
  reference (PubChem CID / ChEMBL ID) before any downstream number is quoted. RDKit
  parses a wrong molecule silently.
- **Shared-code rule:** `app.py` imports its analysis from `analyze_assay.py` and
  `mnk2_hit_triage.py`. Put new analysis logic in those modules, never duplicated in
  the dashboard, so the CLI and the UI cannot drift apart.
- **Re-run `generate_documentation.py`** after any change to results — the PDF reads
  `results/` live and will otherwise be stale.
