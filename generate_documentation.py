"""
Generate the full pipeline documentation as a PDF.

Produces docs/MNK2_pipeline_documentation.pdf: a step-by-step walkthrough of every
stage, from the compound registry to the dashboard, with the architecture diagram,
every generated figure, and result tables read live from results/ so the document
can never drift from what the code actually produced.

Usage
    python generate_documentation.py
    python generate_documentation.py --out docs/my_report.pdf
"""

import argparse
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                NextPageTemplate, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

RESULTS = Path("results")
DOCS = Path("docs")

INK = colors.HexColor("#191919")
MUTED = colors.HexColor("#666666")
RULE = colors.HexColor("#d9d9d9")
ACCENT = colors.HexColor("#257de0")
WARN_BG = colors.HexColor("#fff4e0")
WARN_EDGE = colors.HexColor("#f2a600")
CODE_BG = colors.HexColor("#f5f5f5")


# ----------------------------------------------------------------- styles
def build_styles():
    ss = getSampleStyleSheet()
    s = {}
    s["title"] = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold",
                                fontSize=26, leading=30, textColor=INK, spaceAfter=4)
    s["subtitle"] = ParagraphStyle("subtitle", parent=ss["Normal"], fontSize=12.5,
                                   leading=17, textColor=MUTED, spaceAfter=3)
    s["h1"] = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold",
                             fontSize=16, leading=20, textColor=INK,
                             spaceBefore=16, spaceAfter=7)
    s["h2"] = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold",
                             fontSize=11.8, leading=15, textColor=INK,
                             spaceBefore=11, spaceAfter=5)
    s["body"] = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.7, leading=14.2,
                               textColor=INK, alignment=TA_JUSTIFY, spaceAfter=7)
    s["bullet"] = ParagraphStyle("bullet", parent=s["body"], leftIndent=13,
                                 bulletIndent=3, spaceAfter=3.5)
    s["code"] = ParagraphStyle("code", parent=ss["Code"], fontName="Courier",
                               fontSize=8.1, leading=11.2, textColor=INK,
                               backColor=CODE_BG, borderPadding=6,
                               leftIndent=4, rightIndent=4, spaceBefore=4, spaceAfter=8)
    s["caption"] = ParagraphStyle("caption", parent=ss["Normal"], fontSize=8.3,
                                  leading=11.5, textColor=MUTED, spaceBefore=3,
                                  spaceAfter=11)
    s["callout"] = ParagraphStyle("callout", parent=s["body"], fontSize=9.4,
                                  leading=13.4, leftIndent=8, rightIndent=8,
                                  spaceBefore=4, spaceAfter=4)
    s["cell"] = ParagraphStyle("cell", parent=ss["Normal"], fontSize=7.9, leading=10.4,
                               textColor=INK)
    s["cellhdr"] = ParagraphStyle("cellhdr", parent=s["cell"],
                                  fontName="Helvetica-Bold", textColor=colors.white)
    return s


S = build_styles()


# ----------------------------------------------------------------- helpers
def para(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(f"•&nbsp;&nbsp;{t}", S["bullet"]) for t in items]


def code(text):
    esc = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
           .replace("\n", "<br/>").replace(" ", "&nbsp;"))
    return Paragraph(esc, S["code"])


def callout(text, title="Why this matters"):
    inner = [Paragraph(f"<b>{title}</b>", S["callout"]), Paragraph(text, S["callout"])]
    t = Table([[inner]], colWidths=[165 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, WARN_EDGE),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return [Spacer(1, 3), t, Spacer(1, 9)]


def table(rows, widths, align_right=(), font_size=7.9):
    """rows[0] is the header."""
    data = [[Paragraph(str(c), S["cellhdr"]) for c in rows[0]]]
    data += [[Paragraph(str(c), S["cell"]) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fc")]),
    ]
    for c in align_right:
        style.append(("ALIGN", (c, 1), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(style))
    return t


def figure(path, caption, width=165 * mm):
    path = Path(path)
    if not path.exists():
        return [para(f"<i>[missing figure: {path}]</i>", "caption")]
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    img = Image(str(path), width=width, height=width * h / w)
    return [KeepTogether([img, para(caption, "caption")])]


def read_csv(name):
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else None


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    return str(v)


# ----------------------------------------------------------------- diagram
def draw_architecture(out_path):
    """Pipeline flow diagram: files, scripts, artefacts."""
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fill, edge, tcol="#191919"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.5,rounding_size=1.2",
                                    facecolor=fill, edgecolor=edge, linewidth=1.6))
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                fontsize=9.3, fontweight="bold", color=tcol)
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center",
                fontsize=7.4, color="#555555")

    def arrow(x1, y1, x2, y2, color="#9c9c9c"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>", mutation_scale=13,
                                     linewidth=1.5, color=color,
                                     shrinkA=2, shrinkB=2))

    BLUE, BLUE_E = "#e8f1fd", "#257de0"
    GREY, GREY_E = "#f2f2f2", "#9c9c9c"
    GREEN, GREEN_E = "#e6f6ea", "#008a17"
    AMBER, AMBER_E = "#fff4e0", "#f2a600"

    # Inputs
    box(1, 40, 20, 9, "compounds.csv", "SMILES · docking · ground truth", AMBER, AMBER_E)
    box(1, 23, 20, 9, "ChEMBL REST API", "MNK2 CHEMBL4204 · MNK1 CHEMBL4718",
        AMBER, AMBER_E)

    # Stage 1
    box(27, 40, 21, 9, "1  generate_plate_data", "simulate 2 × 96-well plates",
        BLUE, BLUE_E)
    box(27, 27.5, 21, 8, "plate_MNK2_P1/P2.csv", "reader exports", GREY, GREY_E)

    # Stage 2
    box(54, 40, 21, 9, "2  analyze_assay", "Z′ QC · 4PL · IC50", BLUE, BLUE_E)
    box(54, 27.5, 21, 8, "ic50_summary.csv", "+ plate_qc · dose_response.png",
        GREY, GREY_E)

    # Stage 3
    box(79, 40, 20, 9, "3  mnk2_hit_triage", "RDKit · Ro5 · LE · rank", BLUE, BLUE_E)
    box(79, 27.5, 20, 8, "triage_ranked.csv", "+ docking_vs_pic50.png", GREY, GREY_E)

    # Stage 4 / 5
    box(27, 11, 21, 9, "4  fetch_chembl", "clean · aggregate · selectivity",
        BLUE, BLUE_E)
    box(54, 11, 21, 9, "5  qsar_model", "RF · scaffold split · AD", BLUE, BLUE_E)
    box(79, 11, 20, 9, "6  app.py", "Streamlit · 5 tabs", GREEN, GREEN_E)

    box(27, 1, 48, 6.5, "results/  —  CSVs, figures, models/qsar_mnk2_rf.joblib",
        "every artefact the dashboard and the PDF read", GREY, GREY_E)

    # Flow — top row: registry -> simulate -> analyse -> triage, each writing below
    arrow(21, 44.5, 27, 44.5)
    arrow(48, 44.5, 54, 44.5)
    arrow(75, 44.5, 79, 44.5)
    arrow(37.5, 40, 37.5, 35.5)
    arrow(64.5, 40, 64.5, 35.5)
    arrow(89, 40, 89, 35.5)
    arrow(48, 31.5, 54, 31.5)
    arrow(75, 31.5, 79, 31.5)

    # Bottom row: ChEMBL -> fetch -> QSAR -> dashboard
    arrow(11, 23, 11, 15.5)
    arrow(11, 15.5, 27, 15.5)
    arrow(48, 15.5, 54, 15.5)
    arrow(75, 15.5, 79, 15.5)

    # Triage output feeds the dashboard; stages 4 and 5 write into results/
    arrow(89, 27.5, 89, 20)
    arrow(37.5, 11, 37.5, 7.5)
    arrow(64.5, 11, 64.5, 7.5)

    ax.text(0.5, 55.5, "Pipeline architecture", fontsize=14, fontweight="bold",
            color="#191919")
    ax.text(0.5, 52.6, "Amber = inputs   ·   Blue = analysis scripts   ·   "
                       "Grey = generated artefacts   ·   Green = user interface",
            fontsize=8.4, color="#666666")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- page frame
def make_doc(path):
    doc = BaseDocTemplate(str(path), pagesize=A4,
                          leftMargin=22 * mm, rightMargin=23 * mm,
                          topMargin=20 * mm, bottomMargin=18 * mm,
                          title="MNK2 Assay & Compound Triage Pipeline",
                          author="MSc drug discovery project")
    frame = Frame(doc.leftMargin, doc.bottomMargin,
                  doc.width, doc.height, id="main")

    def decorate(canvas, docu):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.6)
        canvas.setFillColor(MUTED)
        if docu.page > 1:
            canvas.drawString(doc.leftMargin, A4[1] - 13 * mm,
                              "MNK2 Assay & Compound Triage Pipeline")
            canvas.setStrokeColor(RULE)
            canvas.setLineWidth(0.5)
            canvas.line(doc.leftMargin, A4[1] - 14.8 * mm,
                        A4[0] - doc.rightMargin, A4[1] - 14.8 * mm)
        canvas.drawRightString(A4[0] - doc.rightMargin, 11 * mm, str(docu.page))
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=decorate)])
    return doc


# ----------------------------------------------------------------- content
def build_story(diagram_path):
    qc = read_csv("plate_qc.csv")
    summary = read_csv("ic50_summary.csv")
    triage = read_csv("mnk2_triage_ranked.csv")
    chembl = read_csv("chembl_mnk_bioactivity.csv")
    sel = read_csv("chembl_mnk_selectivity.csv")
    qmetrics = read_csv("qsar_metrics.csv")
    qpred = read_csv("qsar_predictions.csv")
    registry = pd.read_csv("compounds.csv") if Path("compounds.csv").exists() else None

    st = []

    # ---------------- cover
    st += [Spacer(1, 38 * mm)]
    st += [para("MNK2 Assay &amp; Compound Triage Pipeline", "title")]
    st += [para("An end-to-end walkthrough: from a simulated 96-well plate to a "
                "validated QSAR model and an interactive dashboard", "subtitle")]
    st += [Spacer(1, 7 * mm)]
    cover = [
        ["Target", "MNK2 / MKNK2 — MAP kinase-interacting serine/threonine-protein "
                   "kinase 2 (PDB <b>6CJ5</b>, ChEMBL <b>CHEMBL4204</b>)"],
        ["Assay", "ADP-Glo style luminescent kinase inhibition, 8-point dose response "
                  "in triplicate"],
        ["Stack", "pandas · numpy · scipy · rdkit · scikit-learn · matplotlib · "
                  "altair · streamlit · reportlab"],
        ["Scripts", "7 (1 structure check + 5 analysis + 1 dashboard), plus this "
                    "document generator"],
        ["Generated", date.today().isoformat()],
    ]
    st += [table([["Field", "Value"]] + cover, [30 * mm, 135 * mm])]
    st += [Spacer(1, 9 * mm)]
    st += callout(
        "Every compound potency in this pipeline is <b>simulated</b>, with one "
        "exception: CGP57380's ground truth is the real published ChEMBL median. "
        "Four of the five structures are <b>externally verified</b> (PubChem / "
        "ChEMBL); the fifth, MNK2-LEAD-01, is a <b>structure designed in this "
        "work</b> and is labelled as such everywhere. The ChEMBL data, the "
        "QSAR model and its validation are entirely real. Section 9 lists every "
        "limitation in full — read it before quoting any number here.",
        "Status of the data in this document")
    st += [PageBreak()]

    # ---------------- 1 overview
    st += [para("1 · What the pipeline does", "h1")]
    st += [para(
        "The pipeline answers one question in six steps: <i>given a set of virtual "
        "screening hits, which should we make and test next?</i> Each stage is a "
        "separate script that reads files and writes files, so any stage can be run, "
        "inspected or replaced on its own. Nothing is hidden in notebook state.")]
    st += figure(diagram_path,
                 "Figure 1 — Pipeline architecture. Each blue box is a standalone "
                 "script; grey boxes are the artefacts it writes. The dashboard reads "
                 "the same files the command line produces, so the two cannot "
                 "disagree.")

    st += [para("The six stages", "h2")]
    stages = [
        ["#", "Script", "Question it answers", "Key output"],
        ["0", "compounds.csv<br/>verify_structures.py", "Which compounds, which "
              "structures, which docking scores — and is every structure the "
              "molecule it claims to be?", "the shared registry, gated by an "
              "external-reference check"],
        ["1", "generate_plate_data.py", "What would the plate reader have exported?",
         "2 × 96-well CSVs"],
        ["2", "analyze_assay.py", "Is the plate trustworthy, and what is each IC50?",
         "ic50_summary.csv"],
        ["3", "mnk2_hit_triage.py", "Which compounds do we progress?",
         "mnk2_triage_ranked.csv"],
        ["4", "fetch_chembl_bioactivity.py", "Is &quot;potent&quot; actually potent?",
         "chembl_mnk_bioactivity.csv"],
        ["5", "qsar_model.py", "Can we predict potency before running the plate?",
         "qsar_metrics.csv + model"],
        ["6", "app.py", "How does a colleague explore all of it?", "Streamlit, 5 tabs"],
    ]
    st += [table(stages, [8 * mm, 42 * mm, 72 * mm, 43 * mm])]
    st += [Spacer(1, 4)]
    st += [para("Run the whole thing in order:")]
    st += [code(
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\python -m pip install -r requirements.txt\n\n"
        ".\\.venv\\Scripts\\python verify_structures.py\n"
        ".\\.venv\\Scripts\\python generate_plate_data.py\n"
        ".\\.venv\\Scripts\\python analyze_assay.py\n"
        ".\\.venv\\Scripts\\python mnk2_hit_triage.py\n"
        ".\\.venv\\Scripts\\python fetch_chembl_bioactivity.py\n"
        ".\\.venv\\Scripts\\python qsar_model.py\n"
        ".\\.venv\\Scripts\\streamlit run app.py")]
    st += [PageBreak()]

    # ---------------- 2 registry
    st += [para("2 · Stage 0 — the compound registry", "h1")]
    st += [para(
        "<b>compounds.csv</b> is the single source of truth. Every other script reads "
        "it, so adding a compound is a one-line edit that flows through plate layout, "
        "fitting, triage and prediction automatically — including the number of plates "
        "needed.")]
    st += [para("Columns", "h2")]
    cols = [
        ["Column", "Meaning"],
        ["compound_id, display_name, role", "Identity. <font face='Courier'>role = "
         "reference_inhibitor</font> is scored but excluded from ranking — a benchmark "
         "is a yardstick, not a candidate."],
        ["smiles", "The structure. Everything RDKit computes depends on this being "
                   "right."],
        ["smiles_provenance", "Where the structure came from, and whether it is "
                              "verified. Printed as a warning on every triage run."],
        ["docking_score_kcal_mol", "Your docking result, carried into the triage "
                                   "table."],
        ["true_ic50_nM, true_hill,<br/>true_top_pct, true_bottom_pct",
         "<b>Simulation ground truth only.</b> These drive the simulated plate. Delete "
         "these columns when you switch to real assay data."],
    ]
    st += [table(cols, [48 * mm, 117 * mm])]

    if registry is not None:
        st += [para("Current contents", "h2")]
        rows = [["Compound", "Role", "Docking<br/>(kcal/mol)", "True IC50<br/>(nM)",
                 "Structure verified?"]]
        for _, r in registry.iterrows():
            prov = str(r["smiles_provenance"])
            verdict = ("<font color='#008a17'>verified</font>"
                       if prov.startswith("VERIFIED")
                       else "<font color='#f47230'>designed in this work</font>")
            rows.append([r["compound_id"], str(r["role"]).replace("_", " "),
                         fmt(float(r["docking_score_kcal_mol"])),
                         f"{float(r['true_ic50_nM']):,.0f}", verdict])
        st += [table(rows, [34 * mm, 32 * mm, 24 * mm, 25 * mm, 50 * mm],
                     align_right=(2, 3))]
        st += callout(
            "The three screening hits were read off the MSc poster's "
            "<i>Top 3 docked ligands</i> panel and then matched independently against "
            "PubChem: <b>ZINC00785161</b> = CID 1076295 (C16H20F3N3O4S), "
            "<b>ZINC00785156</b> = CID 1076293 (C22H27N3O4S), "
            "<b>ZINC00785164</b> = CID 1076296 (C23H29N3O5S). Every formula and "
            "molecular weight agrees with the poster's own docking output table, and "
            "RDKit reproduces the poster's hydrogen-bond donor and acceptor counts "
            "exactly. <b>CGP57380</b> is confirmed against ChEMBL1240885. "
            "<b>MNK2-LEAD-01</b> is not a catalogue compound: it is a structure "
            "designed in this work on the poster's own hit scaffold, and is labelled "
            "as designed everywhere it appears. <tt>verify_structures.py</tt> "
            "re-checks all of this on every run and exits non-zero if anything drifts.",
            "Structure provenance")
    st += [PageBreak()]

    # ---------------- 3 stage 1
    st += [para("3 · Stage 1 — simulating the plate", "h1")]
    st += [para(
        "<b>generate_plate_data.py</b> writes what a plate reader would have exported, "
        "so the rest of the pipeline can be developed and tested before any real data "
        "exists — and so every downstream result has a known right answer to check "
        "against.")]

    st += [para("3.1  Plate layout", "h2")]
    st += [para(
        "Five compounds × 8 concentrations × 3 replicates = 120 compound wells, which "
        "does not fit a 96-well plate. The generator therefore places <b>three "
        "compounds per plate</b> and splits across two, each carrying its own full set "
        "of controls so the plates can be normalised and QC'd independently.")]
    layout = [
        ["Column(s)", "Contents", "Wells", "Purpose"],
        ["1", "DMSO vehicle, uninhibited enzyme", "8", "Positive control — maximum "
         "signal (100% activity)"],
        ["2–4", "Compound 1, rows A–H = 8 doses", "24", "Triplicate dose response"],
        ["5–7", "Compound 2", "24", "Triplicate dose response"],
        ["8–10", "Compound 3 (buffer blanks if absent)", "24", "Triplicate dose "
         "response"],
        ["11", "A–D positive, E–H negative", "8", "Interleaved controls — detects "
         "drift across the plate"],
        ["12", "No-enzyme / EDTA-quenched", "8", "Negative control — background "
         "(0% activity)"],
    ]
    st += [table(layout, [19 * mm, 52 * mm, 14 * mm, 80 * mm], align_right=(2,))]
    st += callout(
        "Controls sit in columns 1, 11 and 12 — both edges <i>and</i> the middle. If "
        "the plate has a gradient, the middle controls disagree with the edge "
        "controls, and Z′ degrades visibly. Controls clustered in one corner would "
        "hide exactly the artefact they exist to catch.",
        "Why the controls are split across three columns")

    st += [para("3.2  Concentration series", "h2")]
    st += [para(
        "8-point, 1:5 serial dilution from 100 µM: <b>100, 20, 4, 0.8, 0.16, 0.032, "
        "0.0064, 0.00128 µM</b> — a span of 4.9 log units. The range must bracket both "
        "plateaus of the curve for every compound: a 20 nM lead needs doses well below "
        "20 nM to define its top plateau, and a weak µM hit needs doses well above it "
        "to define the bottom. An earlier 1:3 from 30 µM was too narrow and biased the "
        "most potent compound's IC50 by ~40%.")]

    st += [para("3.3  The noise model", "h2")]
    st += bullets([
        "<b>Ground truth</b> — a 4PL curve per compound, parameters from "
        "<font face='Courier'>compounds.csv</font>.",
        "<b>Signal scale</b> — 850,000 RLU uninhibited down to 12,000 RLU background.",
        "<b>Proportional noise</b> — 5% CV, multiplicative: pipetting and enzyme "
        "variability scale with signal, they are not a fixed offset.",
        "<b>Additive noise</b> — 2,500 RLU SD of reader background, independent of "
        "signal.",
        "<b>Edge effect</b> — outer wells read 4% low, simulating evaporation. This is "
        "deliberate: it gives the dashboard heatmap a real artefact to reveal.",
    ])
    st += [para(
        "The export is written with a 13-line instrument metadata header, a blank "
        "line, then the data table — matching the shape of a real reader file, so the "
        "parser in stage 2 is exercised against realistic input rather than a clean "
        "CSV.")]
    st += [PageBreak()]

    # ---------------- 4 stage 2
    st += [para("4 · Stage 2 — QC and curve fitting", "h1")]
    st += [para("<b>analyze_assay.py</b> is the scientific core. It runs in four steps.")]

    st += [para("4.1  Parsing", "h2")]
    st += [para(
        "The reader's metadata block sits above the data, so the parser scans for the "
        "line beginning <font face='Courier'>Well,</font> or <font face='Courier'>"
        "Plate ID,Well,</font> and treats everything above it as key–value metadata. "
        "Values containing commas are properly quoted and read back with "
        "<font face='Courier'>csv.reader</font>.")]

    st += [para("4.2  Z′-factor — can the plate be trusted at all?", "h2")]
    st += [code("Z' = 1 - 3 x (SD_pos + SD_neg) / |mean_pos - mean_neg|")]
    st += [para(
        "Z′ compares the assay's <i>window</i> to its <i>noise</i>. The 3× term is "
        "three standard deviations from each control: if the positive and negative "
        "populations are three SDs apart on both sides, they are cleanly separated and "
        "a real inhibition signal cannot be confused with scatter.")]
    zrows = [
        ["Z′", "Verdict", "What you do in the lab"],
        ["≥ 0.5", "Excellent", "Proceed; IC50s are trustworthy."],
        ["0 – 0.5", "Marginal", "Usable for ranking, not for reporting absolute "
         "values. Investigate before repeating."],
        ["≤ 0", "Unusable", "Controls overlap. No IC50 from this plate means "
         "anything — fix dispensing, enzyme or incubation and repeat."],
    ]
    st += [table(zrows, [18 * mm, 24 * mm, 123 * mm])]

    if qc is not None:
        st += [para("Measured on this run:")]
        rows = [["Plate", "Z′", "S/B", "DMSO CV", "No-enzyme CV", "Verdict"]]
        for _, r in qc.iterrows():
            rows.append([r["Plate_ID"], fmt(r["Z_prime"], 3),
                         f"{r['Signal_to_Background']:.0f}×",
                         f"{r['Pos_CV_pct']:.1f}%", f"{r['Neg_CV_pct']:.1f}%",
                         str(r["QC_Verdict"]).split(" - ")[0]])
        st += [table(rows, [42 * mm, 17 * mm, 15 * mm, 22 * mm, 28 * mm, 41 * mm],
                     align_right=(1, 2, 3, 4))]
        st += [para(
            "The no-enzyme CV looks alarming at ~19–24%, but it is a percentage of a "
            "near-zero number: 2,100 RLU of scatter on an 11,000 RLU background, "
            "against a window of 800,000 RLU. Z′ accounts for this correctly, which is "
            "precisely why Z′ rather than CV is the accepted gate.", "body")]

    st += [para("4.3  Normalisation", "h2")]
    st += [code("% activity = 100 x (RLU - mean_neg) / (mean_pos - mean_neg)")]
    st += [para(
        "Each well is normalised against <b>its own plate's</b> controls. This is the "
        "point of putting full controls on both plates: enzyme batch, incubation time "
        "and reader gain all drift between plates, and per-plate normalisation cancels "
        "that drift so compounds on different plates become comparable.")]

    st += [para("4.4  The 4-parameter logistic fit", "h2")]
    st += [code("y = Bottom + (Top - Bottom) / (1 + 10^((log10(C) - log10(IC50)) * Hill))")]
    st += bullets([
        "<b>Top / Bottom</b> — the upper and lower plateaus. Bottom is the maximum "
        "achievable inhibition; a Bottom of 30% means the compound never fully "
        "inhibits, whatever the dose.",
        "<b>IC50</b> — the midpoint. Fitted in log space, because concentrations are "
        "logarithmically spaced and the error is log-normal.",
        "<b>Hill</b> — steepness. Around 1 is normal, 1-site competitive behaviour. "
        "Much above 2 suggests aggregation, precipitation or a non-specific mechanism "
        "and is a warning, not a result.",
    ])
    st += [para(
        "Fitting uses <font face='Courier'>scipy.optimize.curve_fit</font> with "
        "data-derived starting estimates and bounds that keep the result physically "
        "sensible (plateaus constrained, Hill within 0.1–10, IC50 allowed at most 2 log "
        "units beyond the tested range and flagged if it lands there). A 95% confidence "
        "interval on log10(IC50) comes from the covariance matrix via the "
        "t-distribution.")]

    st += [para("4.5  The inactivity guard", "h2")]
    st += callout(
        "An unconstrained 4PL will always return a number. During development, the "
        "deliberately inactive compound ZINC00785164 was fitted an IC50 of "
        "<b>22.8 µM with Hill 7.4 and R² 0.67</b> — a confident-looking value fitted "
        "entirely to noise. The guard now checks the response at the top dose first: "
        "if the compound never reaches 50% inhibition, it is reported as "
        "<b>IC50 &gt; top dose</b> with its maximum observed inhibition, and no curve "
        "is fitted. <br/><br/><b>In the lab:</b> that distinction is the difference "
        "between &quot;weak hit worth optimising&quot; and &quot;not a hit&quot;.",
        "The most important ten lines in the pipeline")

    if summary is not None:
        st += [para("Fitted results", "h2")]
        rows = [["Compound", "IC50", "95% CI (nM)", "Hill", "R²", "Flags"]]
        for _, r in summary.iterrows():
            if str(r["Fit_Status"]).startswith("INACTIVE"):
                rows.append([r["Compound"],
                             f"&gt; {r['Conc_Max_uM']:.0f} µM",
                             f"— ({r['Max_Inhibition_pct']:.0f}% max inhib.)",
                             "—", "—", "inactive"])
            else:
                rows.append([
                    r["Compound"], f"{r['IC50_nM']:,.1f} nM",
                    f"{r['IC50_95CI_Low_uM']*1000:,.0f} – {r['IC50_95CI_High_uM']*1000:,.0f}",
                    fmt(r["Hill_Slope"]), fmt(r["R_squared"], 3), str(r["Flags"])])
        st += [table(rows, [33 * mm, 26 * mm, 36 * mm, 15 * mm, 15 * mm, 40 * mm],
                     align_right=(1, 2, 3, 4))]

    st += figure(RESULTS / "dose_response.png",
                 "Figure 2 — Dose-response curves. Points are mean ± SD of three "
                 "replicates; lines are the fitted 4PL; dashed verticals mark each "
                 "IC50. ZINC00785164 is plotted without a curve: its points barely "
                 "descend, which is what an inactive compound looks like.")
    st += [PageBreak()]

    # ---------------- 5 stage 3
    st += [para("5 · Stage 3 — compound triage", "h1")]
    st += [para(
        "<b>mnk2_hit_triage.py</b> merges three independent views of each compound — "
        "predicted binding (docking), measured potency (the assay) and physicochemical "
        "properties (RDKit) — into one ranked table with an explicit progression "
        "decision.")]

    st += [para("5.1  RDKit properties", "h2")]
    props = [
        ["Property", "What it is", "What it means at the bench"],
        ["MW", "Molecular weight", "&gt; 500 Da: absorption and permeability risk."],
        ["AlogP", "Wildman–Crippen logP", "Lipophilicity. &gt; 5 predicts poor "
         "solubility — such compounds often look potent in a biochemical assay, then "
         "fail in cells."],
        ["HBD / HBA", "H-bond donors / acceptors", "Too many: poor membrane crossing."],
        ["RotB", "Rotatable bonds", "Flexibility; &gt; 10 costs oral bioavailability "
         "(Veber)."],
        ["TPSA", "Topological polar surface area", "&gt; 140 Å² blocks passive "
         "absorption; &gt; 90 Å² blocks the blood–brain barrier."],
        ["QED", "Quantitative estimate of drug-likeness", "0–1 composite; a quick "
         "overall sanity score."],
        ["Murcko scaffold", "Ring framework with side chains stripped",
         "Groups compounds into chemical series."],
    ]
    st += [table(props, [27 * mm, 46 * mm, 92 * mm])]

    st += [para("5.2  Filters and efficiency metrics", "h2")]
    st += bullets([
        "<b>Lipinski Ro5</b> — MW ≤ 500, AlogP ≤ 5, HBD ≤ 5, HBA ≤ 10; pass = at most "
        "one violation.",
        "<b>Veber</b> — RotB ≤ 10 and TPSA ≤ 140.",
        "<b>LE</b> (ligand efficiency) = 1.37 × pIC50 / heavy atoms. Binding energy "
        "per atom. &gt; 0.3 is the usual viability threshold: it asks whether potency "
        "is earned efficiently or merely bought with molecular bulk.",
        "<b>LLE</b> (lipophilic efficiency) = pIC50 − AlogP. Potency corrected for "
        "greasiness. Catches the classic trap of gaining potency purely by adding "
        "lipophilicity, which usually costs solubility and selectivity.",
    ])

    st += [para("5.3  Ranking and the decision", "h2")]
    st += [para(
        "The composite score is <b>0.50 × pIC50 + 0.20 × LE + 0.20 × LLE + 0.10 × "
        "Ro5 pass</b>, each min–max normalised <i>within this compound set</i> — so it "
        "ranks these compounds against each other and is not comparable between runs. "
        "Inactive compounds receive a censored pIC50 equal to the top dose and always "
        "sort last. Triage calls are rule-based and each row carries its reason.")]
    st += callout(
        "In the first version the reference inhibitor ranked #1, ahead of the designed "
        "lead, despite being 12× less potent — ligand efficiency divides by heavy atom "
        "count, so a small fragment-like tool compound wins on LE almost by "
        "construction. Compounds with "
        "<font face='Courier'>role = reference_inhibitor</font> are now scored and "
        "displayed but excluded from the ranking. A benchmark should tell you where "
        "you stand, not compete for the top slot.",
        "A ranking bug worth knowing about")

    if triage is not None:
        rows = [["#", "Compound", "Dock", "IC50", "MW", "AlogP", "Ro5", "LE", "LLE",
                 "Call"]]
        for _, r in triage.iterrows():
            rows.append([
                str(r["Rank"]), r["Compound"], fmt(r["Docking_Score_kcal_mol"]),
                str(r["IC50_Display"]), fmt(r["MW"], 1), fmt(r["AlogP"]),
                "pass" if r["Lipinski_Ro5_Pass"] else "fail",
                fmt(r["LE"]), fmt(r["LLE"]), r["Triage_Call"]])
        st += [table(rows, [8 * mm, 30 * mm, 14 * mm, 22 * mm, 15 * mm, 14 * mm,
                            12 * mm, 12 * mm, 13 * mm, 25 * mm],
                     align_right=(2, 3, 4, 5, 7, 8))]

    st += figure(RESULTS / "docking_vs_pic50.png",
                 "Figure 3 — Docking score against measured potency. The triangle is "
                 "the inactive compound, plotted at its upper bound and excluded from "
                 "the correlation. Note that with only four measured points this is "
                 "orientation, not evidence.")
    st += [PageBreak()]

    # ---------------- 6 stage 4
    st += [para("6 · Stage 4 — real bioactivity data from ChEMBL", "h1")]
    st += [para(
        "<b>fetch_chembl_bioactivity.py</b> answers the question the first three "
        "stages cannot: <i>is a 20 nM compound actually good?</i> It pulls every "
        "published IC50 for human MNK2 (CHEMBL4204) and MNK1 (CHEMBL4718) from the "
        "free ChEMBL REST API — no key required — and caches the raw pull so re-runs "
        "are offline and reproducible.")]

    st += [para("6.1  Cleaning — and why each filter exists", "h2")]
    clean = [
        ["Filter", "Why a screening group applies it"],
        ["relation is '='", "Drops censored values. A record saying &quot;IC50 &gt; 500 "
         "nM&quot; is a non-result; averaging it in as 500 nM invents potency that was "
         "never measured. This removed 851 of 4,257 records."],
        ["units are nM", "Prevents silent unit mixing between µM and nM entries."],
        ["value &gt; 0", "A zero or negative IC50 is a data-entry error."],
        ["no validity comment", "ChEMBL's own curators flagged these as suspect."],
        ["not a duplicate", "The same measurement re-reported across papers would "
         "otherwise be double-counted as independent evidence. Removed 477 records."],
        ["has a structure", "Needed for RDKit and for the QSAR model."],
    ]
    st += [table(clean, [36 * mm, 129 * mm])]
    st += [para(
        "Surviving records are converted to pIC50 = 9 − log10(IC50 in nM) and "
        "aggregated to one row per molecule using the <b>median</b> across independent "
        "papers, with a <font face='Courier'>Log_Spread</font> column recording how "
        "widely the literature disagrees about that compound.")]

    if chembl is not None:
        mnk2 = chembl[chembl["target_chembl_id"] == "CHEMBL4204"]
        mnk1 = chembl[chembl["target_chembl_id"] == "CHEMBL4718"]
        rows = [["Target", "Compounds", "Median pIC50", "Most potent"],
                ["MNK2 (CHEMBL4204)", f"{len(mnk2):,}",
                 fmt(mnk2['Median_pIC50'].median()),
                 f"{mnk2['Median_IC50_nM'].min():.2f} nM"],
                ["MNK1 (CHEMBL4718)", f"{len(mnk1):,}",
                 fmt(mnk1['Median_pIC50'].median()),
                 f"{mnk1['Median_IC50_nM'].min():.2f} nM"]]
        st += [table(rows, [45 * mm, 30 * mm, 35 * mm, 35 * mm],
                     align_right=(1, 2, 3))]

    st += figure(RESULTS / "chembl_potency_benchmark.png",
                 "Figure 4 — This project's compounds against the published MNK2 "
                 "potency distribution. The designed lead at 20 nM sits almost exactly "
                 "at the literature median — strong in isolation, unremarkable in "
                 "context.")

    st += callout(
        "Running this stage corrected a real error. CGP57380's ground truth had been "
        "set to 220 nM from memory; ChEMBL's published median is <b>1,600 nM</b> "
        "(range 1,530–6,270, three papers). It is a weak, old tool compound. The "
        "registry now carries the real value, which means the simulated plate "
        "reproduces it — and that gives you a <b>QC tripwire</b>: if a real plate "
        "returns ~200 nM for CGP57380, your ATP concentration or enzyme batch is "
        "wrong.",
        "What the real data caught")

    if sel is not None:
        st += [para("6.2  MNK2 vs MNK1 selectivity", "h2")]
        st += [para(
            f"MNK1 and MNK2 are close paralogues, so selectivity is not optional. Of "
            f"the compounds measured against both targets, the median is only "
            f"<b>{sel['Selectivity_MNK1_over_MNK2'].median():.2f}×</b> MNK2-selective "
            f"— the typical published MNK inhibitor is effectively pan-MNK. "
            f"<b>{int((sel['Selectivity_MNK1_over_MNK2'] >= 10).sum())}</b> of "
            f"{len(sel):,} reach 10× selectivity.")]
        st += callout(
            "If your lead produces an MNK2 phenotype in cells, you cannot attribute it "
            "to MNK2 without a counter-screen — on these numbers MNK1 is almost "
            "certainly inhibited too. Selectivity is an experiment to plan, not a box "
            "to tick.",
            "The lab consequence")
    st += [PageBreak()]

    # ---------------- 7 stage 5
    st += [para("7 · Stage 5 — the QSAR model", "h1")]
    st += [para(
        "<b>qsar_model.py</b> trains a random forest (500 trees) to predict MNK2 pIC50 "
        "from structure, using the real ChEMBL compounds. Features are a 2,048-bit "
        "Morgan fingerprint (radius 2) concatenated with ten interpretable descriptors "
        "— the fingerprint captures substructure, the descriptors capture bulk "
        "properties the fingerprint represents only indirectly.")]

    st += [para("7.1  The validation is the point", "h2")]
    st += [para(
        "A <b>random</b> train/test split scatters close analogues of the same "
        "chemical series across both sides. The model is then scored on compounds "
        "whose near-twins it has memorised, and R² looks excellent. That number is "
        "meaningless, because in a real project you are always predicting <i>new</i> "
        "chemistry. A <b>scaffold split</b> holds out whole Bemis–Murcko frameworks, "
        "so no series spans train and test. This script runs both and prints the gap.")]

    if qmetrics is not None:
        rows = [["Split", "R²", "RMSE (log units)", "Spearman ρ", "n test"]]
        for _, r in qmetrics.iterrows():
            honest = str(r["Split"]).startswith("scaffold")
            label = ("<b>Scaffold (honest)</b>" if honest else "Random (leaky)")
            rows.append([label, fmt(r["R2"], 3), fmt(r["RMSE_log_units"], 3),
                         fmt(r["Spearman_rho"], 3), f"{int(r['N_test']):,}"])
        st += [table(rows, [55 * mm, 20 * mm, 36 * mm, 28 * mm, 20 * mm],
                     align_right=(1, 2, 3, 4))]
        gap = qmetrics.iloc[0]["R2"] - qmetrics.iloc[1]["R2"]
        st += callout(
            f"Leakage inflates R² by <b>{gap:.3f}</b> "
            f"({qmetrics.iloc[0]['R2']:.3f} → {qmetrics.iloc[1]['R2']:.3f}). Only the "
            f"scaffold number should ever be quoted. Most QSAR write-ups report the "
            f"random split without mentioning the problem — being able to explain this "
            f"distinction is worth more in an interview than the model itself.",
            "The number most write-ups omit")

    st += figure(RESULTS / "qsar_performance.png",
                 "Figure 5 — Observed against predicted pIC50 on held-out scaffolds. "
                 "Thin lines mark ±1 log unit. RMSE of 0.77 log units means a "
                 "prediction of 100 nM should be read as roughly 17–600 nM: useful for "
                 "ranking what to make first, useless for quoting a potency.",
                 width=120 * mm)

    st += [para("7.2  Applicability domain", "h2")]
    st += [para(
        "A model is only valid for chemistry resembling its training set. Every "
        "prediction carries the maximum Tanimoto similarity to any training compound; "
        "below 0.3 it is flagged out of domain. Compounds that are themselves in the "
        "training data are flagged separately — those are recalled, not predicted.")]

    if qpred is not None:
        rows = [["Compound", "Predicted pIC50", "Predicted IC50", "Max Tanimoto",
                 "Status"]]
        for _, r in qpred.iterrows():
            if r.get("In_Training_Set", False):
                status = "<font color='#dc3c3d'>in training set — recalled</font>"
            elif r["In_Applicability_Domain"]:
                status = "<font color='#008a17'>in domain</font>"
            else:
                status = "<font color='#dc3c3d'>OUT OF DOMAIN</font>"
            rows.append([r["Compound"], fmt(r["Predicted_pIC50"]),
                         f"{r['Predicted_IC50_nM']:,.0f} nM",
                         fmt(r["Max_Tanimoto_to_Training"]), status])
        st += [table(rows, [32 * mm, 26 * mm, 26 * mm, 24 * mm, 57 * mm],
                     align_right=(1, 2, 3))]
        st += callout(
            "All four project compounds score Tanimoto 0.19–0.28 and their "
            "predictions cluster within 0.2 log units of each other. That clustering "
            "is the signature of a random forest recognising nothing and reverting to "
            "the training mean — it is a symptom, not a finding. <b>Treat those "
            "predictions as absent.</b> CGP57380's apparent accuracy is recall: it is "
            "in the training data.",
            "Read this before using any predicted number")
    st += [PageBreak()]

    # ---------------- 8 dashboard
    st += [para("8 · Stage 6 — the dashboard", "h1")]
    st += [para(
        "<b>app.py</b> presents the whole pipeline in five tabs, ordered the way a "
        "screening scientist actually asks the questions. All analysis is imported "
        "from <font face='Courier'>analyze_assay.py</font> and "
        "<font face='Courier'>mnk2_hit_triage.py</font>, so the dashboard and the "
        "command-line scripts cannot drift apart. It accepts uploaded plate CSVs as "
        "well as the project's own files.")]
    tabs = [
        ["Tab", "Question", "What it shows"],
        ["1 · Plate QC", "Can I trust this plate?", "Z′ metric cards, S/B, control CVs, "
         "and an interactive well heatmap that makes the edge effect visible."],
        ["2 · Dose-response", "What is each IC50?", "Layered Altair chart — fitted "
         "curve, SD error bars, points, 50% reference — on a log axis with hover."],
        ["3 · Triage", "Which do I progress?", "Live sliders for IC50, Ro5 violations "
         "and AlogP over the ranked table, with filtered CSV download."],
        ["4 · ChEMBL benchmark", "Is this actually potent?", "Our compounds drawn on "
         "the real 1,328-compound potency distribution."],
        ["5 · QSAR &amp; selectivity", "Can we predict it?", "Split comparison, "
         "applicability-domain flags, and the MNK2/MNK1 selectivity histogram."],
    ]
    st += [table(tabs, [32 * mm, 40 * mm, 93 * mm])]
    st += [para(
        "The heatmap earns its place. Z′ is a single number and can pass while the "
        "plate is quietly biased; the heatmap shows the 4% edge effect as a visibly "
        "dim outer ring. In a real lab that pattern means evaporation or a dispensing "
        "fault, and it skews the IC50s of whichever compounds sat in those columns.")]

    st += [para("Verification", "h2")]
    st += [para(
        "The dashboard is checked with Streamlit's <font face='Courier'>AppTest</font> "
        "harness, which executes the script and captures errors as a browser would: "
        "0 exceptions, 5 tabs, 20 metric cards, 7 tables, and filter interactions "
        "re-run cleanly. The full pipeline was also run from a wiped working directory "
        "— all six scripts, structure check included, completed with exit code 0 and "
        "produced every expected artefact.")]

    # ---------------- 9 caveats
    st += [para("9 · Limitations — read before quoting anything", "h1")]
    st += [para(
        "Everything below is a real constraint on this work, not boilerplate.")]
    lims = [
        ["Area", "Limitation"],
        ["Structures", "Four of five SMILES are externally verified against PubChem "
         "or ChEMBL and re-checked on every run by "
         "<font face='Courier'>verify_structures.py</font>. The fifth, MNK2-LEAD-01, "
         "is a structure designed in this work on the poster's hit scaffold — it is "
         "not a catalogue compound and has never been made or tested."],
        ["Potencies", "All assay IC50s are simulated. Only CGP57380's ground truth is "
         "real (the ChEMBL median)."],
        ["Docking vs potency", "The correlation in Figure 3 comes from ground truths "
         "chosen by hand, deliberately imperfect so the plot is not misleadingly tidy. "
         "It carries no evidence about how well docking predicts MNK2 activity."],
        ["ChEMBL heterogeneity", "Real but pooled across assay formats, ATP "
         "concentrations and labs. Orientation, not one comparable experiment."],
        ["QSAR accuracy", "R² 0.60, RMSE 0.77 log units on held-out scaffolds — "
         "ranking, not prediction. All four project compounds fall outside the "
         "applicability domain."],
        ["Composite score", "Min–max normalised within the current set; not comparable "
         "across runs, and the weights are a defensible choice, not a derived "
         "optimum."],
    ]
    st += [table(lims, [36 * mm, 129 * mm])]

    final_block = [para("Moving to real data", "h2")]
    final_block += bullets([
        "Swap MNK2-LEAD-01's SMILES in "
        "<font face='Courier'>compounds.csv</font> for whatever you actually "
        "synthesise, then re-run "
        "<font face='Courier'>verify_structures.py</font>.",
        "Point <font face='Courier'>analyze_assay.py</font> at your real reader "
        "exports — it already accepts arbitrary paths, and the dashboard takes "
        "uploads.",
        "Delete the <font face='Courier'>true_*</font> columns from the registry; they "
        "exist only to drive the simulator.",
        "Re-run stages 2–5. Nothing else needs to change.",
    ])
    st += [KeepTogether(final_block)]
    return st


# ----------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="docs/MNK2_pipeline_documentation.pdf")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    diagram = DOCS / "pipeline_architecture.png"
    draw_architecture(diagram)
    print(f"Wrote {diagram}")

    doc = make_doc(out)
    doc.build(build_story(diagram))
    size_kb = out.stat().st_size / 1024
    print(f"Wrote {out}  ({size_kb:,.0f} KB)")


if __name__ == "__main__":
    main()
