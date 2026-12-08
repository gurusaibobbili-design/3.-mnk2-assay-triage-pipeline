# MNK2 Kinase Inhibitor — Assay & Hit Triage Pipeline

**An end-to-end drug-discovery data pipeline: from a raw 96-well plate reader export
to a ranked, go/no-go candidate list — with the validation steps that decide whether
any of it is trustworthy.**

Built on my MSc Pharmaceutical Science project: *Computational Design of Novel MNK
Kinase Inhibitors for Synergistic Cancer Therapy* (MNK2, PDB **6CJ5**, Glide SP/XP →
induced-fit docking).

`pandas` · `numpy` · `scipy` · `rdkit` · `scikit-learn` · `streamlit` · `matplotlib` · `altair`

---

## Why this project exists

Most screening analysis lives in a spreadsheet that one person understands. This is the
same analysis written so that a second scientist can re-run it, audit every number, and
see exactly where a result would stop being reportable.

Three decisions in here are the ones that separate a working pipeline from a
plausible-looking one:

| Decision | What most pipelines do | What this one does |
|---|---|---|
| A compound never reaches 50% inhibition | Report the number the curve fitter returns | Refuse to fit. Report `IC50 > top dose` with the max inhibition achieved |
| Model validation | Random train/test split | **Scaffold split** — and both numbers are printed side by side so the leakage is visible |
| Structures | Trust the SMILES in the file | Gate the whole pipeline behind an external-reference check against PubChem / ChEMBL |

---

## The six stages

```
compounds.csv ──► verify_structures.py        structures match PubChem / ChEMBL?
      │
      ▼
 ① generate_plate_data.py   simulate 2 × 96-well ADP-Glo plates  ──► plate_MNK2_P*.csv
      ▼
 ② analyze_assay.py         Z′ QC + 4PL curve fitting            ──► ic50_summary.csv
      ▼
 ③ mnk2_hit_triage.py       RDKit properties + Lipinski + rank   ──► mnk2_triage_ranked.csv
      ▼
 ④ fetch_chembl_bioactivity.py   real published MNK1/MNK2 data   ──► chembl_mnk_*.csv
      ▼
 ⑤ qsar_model.py            random forest, scaffold-validated    ──► qsar_metrics.csv
      ▼
 ⑥ app.py                   Streamlit dashboard, 5 tabs
```

| # | Script | The question it answers | Key output |
|---|---|---|---|
| 0 | `verify_structures.py` | Is every structure the molecule it claims to be? | pass/fail, non-zero exit on drift |
| 1 | `generate_plate_data.py` | What would the plate reader actually have exported? | two reader-format CSVs with metadata headers |
| 2 | `analyze_assay.py` | Is the plate trustworthy, and what is each IC50? | Z′, 4PL fits, 95% CIs, dose-response figure |
| 3 | `mnk2_hit_triage.py` | Which compounds do we progress? | ranked table with an explicit call and a reason |
| 4 | `fetch_chembl_bioactivity.py` | Is "potent" actually potent? | 2,642 real published MNK compounds |
| 5 | `qsar_model.py` | Can we predict potency before running the plate? | honest R², applicability domain |
| 6 | `app.py` | How does a colleague explore all of it? | interactive dashboard |

---

## Headline results

### ① Assay quality — the gate everything else depends on

| Plate | Z′-factor | Verdict | Signal : background | Positive CV |
|---|---|---|---|---|
| P1 | **0.853** | Excellent | 72.6 : 1 | 4.6% |
| P2 | **0.863** | Excellent | 70.3 : 1 | 4.2% |

> **In the lab:** Z′ ≥ 0.5 is the industry threshold for a screenable assay. At 0.85 the
> separation between inhibited and uninhibited wells is wide enough that an IC50 from
> this plate is worth acting on. Below 0.5, you fix the controls or the dispensing
> before you look at a single curve.

### ② Potency — four fits and one honest refusal

| Compound | IC50 | pIC50 | Hill | R² | Fit status |
|---|---|---|---|---|---|
| MNK2-LEAD-01 *(designed)* | **20.0 nM** | 7.70 | 1.22 | 0.995 | OK |
| ZINC00785156 | 1,694 nM | 5.77 | 0.94 | 0.993 | OK |
| CGP57380 *(reference)* | 1,708 nM | 5.77 | 0.99 | 0.988 | OK |
| ZINC00785161 | 3,167 nM | 5.50 | 1.17 | 0.990 | OK |
| ZINC00785164 | **> 100 µM** | — | — | — | **INACTIVE** — 15% inhibition at top dose |

> **In the lab:** ZINC00785164 is the important row. An unguarded 4PL fit on that data
> returns a confident-looking IC50 of ~23 µM with a Hill slope of 7.4 — a number fitted
> to noise, and the kind of number that gets a dead compound re-synthesised. The
> pipeline refuses to produce it.

### ③ Triage — with the reason attached

| Rank | Compound | Docking | IC50 | MW | AlogP | LE | LLE | Call |
|---|---|---|---|---|---|---|---|---|
| 1 | MNK2-LEAD-01 | −8.90 | 20.0 nM | 487.5 | 2.76 | 0.32 | 4.94 | **Progress** |
| 2 | ZINC00785161 | −6.90 | 3,167 nM | 407.4 | 1.20 | 0.28 | 4.30 | Watch |
| 3 | ZINC00785156 | −4.41 | 1,694 nM | 429.5 | 2.17 | 0.26 | 3.60 | Watch |
| 4 | ZINC00785164 | −3.18 | > 100 µM | 459.6 | 2.31 | 0.17 | 1.69 | **Deprioritise** |
| ref | CGP57380 | −7.50 | 1,708 nM | 244.2 | 1.82 | 0.44 | 3.95 | Benchmark |

All five pass Lipinski Ro5 and Veber. The reference inhibitor is scored but **excluded
from ranking** — otherwise it wins on ligand efficiency purely because LE divides by
heavy-atom count, and a small weak compound beats a larger potent one.

> **Docking vs measured potency: Spearman ρ = −0.40 (p = 0.60, n = 4).** ZINC00785156
> docks worst of the three hits (−4.41) and is the most potent of them. That disagreement
> is the finding: a docking score ranks poses, not potencies, and this is what a docking
> false-negative looks like in a real triage table.

### ④ Context — 2,642 real published compounds

Pulled live from the ChEMBL REST API (no key required), filtered the way a screening
group would: censored `>` / `<` relations dropped, non-nM units dropped, ChEMBL validity
warnings dropped, duplicates collapsed.

```
4,257 activities pulled  ──►  2,914 after filtering
   MNK2 (CHEMBL4204)   1,328 unique compounds   median pIC50 7.70
   MNK1 (CHEMBL4718)   1,314 unique compounds   median pIC50 7.26
```

- **548 compounds measured against both** — median **2.17×** MNK2-selective; **118** are ≥10× selective.
- MNK2-LEAD-01's 20 nM sits at the **50th percentile** of published MNK2 inhibitors — respectable, not remarkable.
- CGP57380, the field's standard tool compound, is only at the **11th percentile**.

> **In the lab:** this is the sanity check that stops a team celebrating. "20 nM" means
> nothing until you know half the published field is already better than that. The
> 2.17× median selectivity also says MNK1/MNK2 selectivity is genuinely hard — a
> counter-screen is not optional.

### ⑤ QSAR — the number I actually report is the lower one

| Split | n train | n test | R² | RMSE (log units) | Spearman ρ |
|---|---|---|---|---|---|
| Random *(leaky)* | 996 | 332 | 0.776 | 0.516 | 0.895 |
| **Bemis–Murcko scaffold** *(honest)* | 999 | 329 | **0.604** | **0.771** | 0.804 |

A random split puts close analogues of the same chemical series on both sides of the
split, so the model is scored on compounds it has effectively already seen. **The 0.17 R²
gap is the leakage.** Reporting 0.78 from a random split would be the single easiest way
to overstate this model.

**Applicability domain:** all four project compounds have a maximum Tanimoto similarity of
0.19–0.28 to the training set — **outside the domain**. Their predictions cluster within
0.2 log units of each other, which is a random forest reverting to the training mean, not
a signal. CGP57380 scores Tanimoto 1.00 because it *is* in the training data; its
"accuracy" is recall, and the pipeline labels it as such.

> **In the lab:** a model that is accurate on paper and out of domain on your actual
> compounds cannot pick your next synthesis. Flagging that is worth more than the R².

---

## Run it

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

.\.venv\Scripts\python verify_structures.py          # gate: structures vs PubChem/ChEMBL
.\.venv\Scripts\python generate_plate_data.py        # -> plate_MNK2_P1.csv, P2.csv
.\.venv\Scripts\python analyze_assay.py              # -> results/ic50_summary.csv, plate_qc.csv, dose_response.png
.\.venv\Scripts\python mnk2_hit_triage.py            # -> results/mnk2_triage_ranked.csv, docking_vs_pic50.png
.\.venv\Scripts\python fetch_chembl_bioactivity.py   # -> results/chembl_mnk_*.csv, chembl_potency_benchmark.png
.\.venv\Scripts\python qsar_model.py                 # -> results/qsar_*.csv, qsar_performance.png, models/
```

### The dashboard

```powershell
streamlit run app.py
```

Five tabs, in the order a screening scientist asks the questions:

| Tab | What it shows |
|---|---|
| **Plate QC** | Z′ metrics plus an interactive well heatmap — the 4% edge effect is visible as a dim outer ring |
| **Dose-response** | Layered Altair 4PL chart on a log axis, with hover |
| **Triage** | Lipinski / AlogP / IC50 sliders over the ranked table, with CSV download |
| **ChEMBL benchmark** | Our compounds placed on the real published potency distribution |
| **QSAR & selectivity** | Random vs scaffold split, applicability domain, selectivity histogram |

Accepts uploaded plate CSVs as well as the project's own files. All analysis is
**imported** from `analyze_assay.py` and `mnk2_hit_triage.py` — the dashboard and the
command line cannot drift apart.

### The full written walkthrough

```powershell
.\.venv\Scripts\python generate_documentation.py     # -> docs/MNK2_pipeline_documentation.pdf
```

A 14-page PDF explaining every stage, with the architecture diagram and all five figures.
Result tables are read live from `results/` at build time, so the document cannot drift
from what the code produced.

---

## Structure provenance

Every SMILES is traceable, and `verify_structures.py` re-checks all of it on every run —
RDKit will silently parse the *wrong* molecule without complaint, so this is a gate, not
a formality.

| Compound | Source | Formula | MW (RDKit vs reference) | Status |
|---|---|---|---|---|
| ZINC00785161 | Poster panel **+** PubChem CID 1076295 | C16H20F3N3O4S | 407.41 vs 407.41 | ✅ verified ×2 |
| ZINC00785156 | Poster panel **+** PubChem CID 1076293 | C22H27N3O4S | 429.54 vs 429.54 | ✅ verified ×2 |
| ZINC00785164 | Poster panel **+** PubChem CID 1076296 | C23H29N3O5S | 459.57 vs 459.56 | ✅ verified ×2 |
| CGP57380 | ChEMBL **CHEMBL1240885** | C11H9FN6 | 244.23 vs 244.23 | ✅ verified |
| MNK2-LEAD-01 | **Designed in this work** | C21H21F4N3O4S | 487.48 | ⚠ not a catalogue compound |

The three ZINC hits were read from the poster's *Top 3 docked ligands* panel and then
matched independently against PubChem. Formulae and molecular weights agree exactly, and
RDKit reproduces the poster's hydrogen-bond donor (1/1/1) and acceptor (4/4/5) counts
without being told them.

LogP is checked loosely on purpose: the poster's AlogP is Schrödinger QikProp, PubChem's
is XLogP3, RDKit's is Crippen. Three estimators disagreeing by a few tenths on the same
molecule is expected. MW is formula arithmetic, so that one has to match.

**MNK2-LEAD-01 is a designed structure, not a real compound.** It is built on the
poster's own hit scaffold (N-aryl sulfonyl glycinamide / piperidine-4-carboxamide) with
the two features the poster credits for affinity — trifluorophenyl and sulfonyl — by
replacing ZINC00785161's methanesulfonyl with 4-fluorobenzenesulfonyl. It has never been
made or tested. It is labelled as designed in the registry, the triage table, the
dashboard and the PDF.

---

## What is simulated and what is real

Being explicit about this is the point, not a disclaimer.

| | Real | Simulated |
|---|---|---|
| Structures | ✅ 4 of 5 externally verified | 1 designed |
| Docking scores | ✅ from the MSc Glide/IFD run | — |
| Plate readings | — | ✅ ADP-Glo luminescence, 5% CV, reader noise, 4% edge effect |
| Assay IC50s | CGP57380's ground truth is the real ChEMBL median (1,600 nM) | the other four |
| ChEMBL bioactivity | ✅ 2,642 compounds, pulled live | — |
| QSAR model & validation | ✅ trained and validated on real data | — |

Other caveats worth stating before anyone quotes a number:

- **ChEMBL is real but heterogeneous** — pooled across assay formats, ATP concentrations
  and labs. Orientation, not one comparable experiment.
- **The composite triage score is min–max normalised within the current set.** It compares
  these five compounds with each other and is not portable between runs. The weights
  (pIC50 0.50, LE 0.20, LLE 0.20, Ro5 0.10) are a defensible choice, not a derived optimum.
- **The docking-vs-potency correlation uses ground truths I chose.** It carries no
  evidence about how well docking predicts MNK2 activity in reality.

---

## `compounds.csv` — the one file to edit

Single source of truth, read by every script. Add or remove rows and the whole pipeline
follows, including how many plates get simulated.

| Column | Meaning |
|---|---|
| `compound_id`, `display_name`, `role` | identity; `role = reference_inhibitor` is scored but not ranked |
| `smiles`, `smiles_provenance` | structure and exactly where it came from |
| `docking_score_kcal_mol` | docking result, carried into the triage table |
| `true_ic50_nM`, `true_hill`, `true_top_pct`, `true_bottom_pct` | **simulation ground truth only** — delete these columns when real assay data arrives |

---

## Moving to real data

1. Point `analyze_assay.py` at your reader exports — it already accepts arbitrary paths,
   and the dashboard takes uploads.
2. Delete the `true_*` columns from `compounds.csv`; they exist only to drive the simulator.
3. Re-run stages 2–5. Nothing else changes.

---

## Repository layout

```
compounds.csv                  the registry — the one file to edit
verify_structures.py           stage 0: structure integrity gate
generate_plate_data.py         stage 1: plate simulation
analyze_assay.py               stage 2: Z′ QC + 4PL fitting   (imported by app.py)
mnk2_hit_triage.py             stage 3: RDKit + Lipinski + ranking   (imported by app.py)
fetch_chembl_bioactivity.py    stage 4: ChEMBL REST pull
qsar_model.py                  stage 5: random forest + scaffold validation
app.py                         stage 6: Streamlit dashboard
generate_documentation.py      builds the 14-page PDF walkthrough
results/                       committed demo outputs — the dashboard loads instantly
docs/                          PDF walkthrough + architecture diagram
data/, models/                 regenerated locally, not committed (see .gitignore)
```

---

*MSc Pharmaceutical Science · built with pandas, scipy, RDKit, scikit-learn and Streamlit.*
