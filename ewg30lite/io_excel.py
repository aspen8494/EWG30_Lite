"""EWG3.0 Formulator Lite — input/output workbook conventions."""
from __future__ import annotations

import math
from typing import Dict, Tuple

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

from .ewg.gfc import EXAMPLE_WASTES
from .ewg.optimize import FULL_OXIDES

# Oxides that map to glass columns.  The engine's waste row is built over
# FULL_OXIDES; keys outside it (lanthanide/actinide lumps, analyte artifacts)
# are NOT silently dropped by the lite reader — they are passed through
# untouched because the full engine counts every key in the normalization
# denominator (`optimize._rows`: s = sum over ALL waste keys) while giving
# only FULL_OXIDES keys a glass column.  Filtering here would change results.
#
# "Others" is the engine's residual basis concept; accepted only from the
# engine path, rejected from user input with an explicit message.
WASTE_OXIDES = [o for o in FULL_OXIDES if o != "Others"]

# Extended 60-oxide row set supported by the --extended template.  Species
# marked lump=True enter the glass ONLY through the engine's RE2O3 column:
# the reader does NOT map individual lanthanide/actinide keys to RE2O3, so
# users must enter their SUM on the RE2O3 row for them to be modeled — an
# individual La2O3/Am2O3/... row is counted as un-modeled diluent mass only
# (engine `_rows` divides by the sum over ALL keys but creates glass columns
# for FULL_OXIDES names alone).  diluent=True rows likewise carry mass that
# dilutes the tracked composition without entering any glass column.
LUMPED = ("La2O3", "Ce2O3", "Pr2O3", "Nd2O3", "Sm2O3", "Eu2O3",
          "Ac2O3", "Am2O3", "Cm2O3")
DILUENTS = ("Rb2O", "Tc2O7", "NpO2", "PuO2", "As2O5")

USER_OXIDES_60 = [
 "Ac2O3","Ag2O","Al2O3","Am2O3","As2O5","B2O3","BaO","BeO","Bi2O3","CaO",
 "CdO","Ce2O3","Cl","Cm2O3","CoO","Cr2O3","Cs2O","CuO","Eu2O3","F",
 "Fe2O3","HgO","K2O","La2O3","Li2O","MgO","MnO","MoO3","Na2O","Nb2O5",
 "Nd2O3","NiO","NpO2","P2O5","PbO","PdO","Pr2O3","PuO2","Rb2O","Rh2O3",
 "RuO2","Sb2O3","SeO2","SiO2","Sm2O3","SnO2","SO3","SrO","Ta2O5","Tc2O7",
 "TeO2","ThO2","TiO2","Tl2O","UO3","V2O5","WO3","Y2O3","ZnO","ZrO2",
]

_BOLD = Font(bold=True)
_HDR_FILL = PatternFill("solid", fgColor="D9E1F2")
_NOTE_FONT = Font(italic=True, size=9)


# ---------------------------------------------------------------- template
def build_template(path: str, extended: bool = False) -> str:
    """Write the default Excel input template.

    Sheets:
      README        — instructions
      Waste_Vector  — Oxide | Mass fraction | Notes rows (pre-filled with the
                      report's Table 3.4 "High Al2O3" example waste; overwrite
                      freely).  Any positive scale is accepted — normalized.
                      extended=True writes all 60 user-requested oxide rows
                      instead of the engine's WASTE_OXIDES list alone, with
                      per-row Notes explaining lumped and diluent species.
      Settings      — waste mass (kg) for absolute outputs + confidence level.
    """
    wb = Workbook()

    ws0 = wb.active
    ws0.title = "README"
    lines = [
        "EWG3.0 Formulator Lite — waste vector input template",
        "",
        "1. On the 'Waste_Vector' sheet, enter the waste composition as oxide mass",
        "   fractions (or any mass unit — values are normalized to sum 1).",
        "   The pre-filled example is the PNNL-38953 Table 3.4 'High Al2O3' waste.",
        "   Only oxides listed in the sheet are recognized; delete or zero unused rows.",
        "",
        "2. On the 'Settings' sheet choose the waste mass (kg) used for absolute",
        "   GFC / glass quantities in the output workbook, and the prediction-",
        "   uncertainty confidence level (0.90 recommended for formulation;",
        "   0.99 reproduces the report's Table 3.7 examples).",
        "",
        "3. Run from a terminal:  ewg30-lite run <this_file.xlsx> -o <output.xlsx>",
        "",
        "The output workbook mirrors the full application's Excel export:",
        "Summary / GFC_Recipe / Glass_Composition / Glass_Properties / Constraints.",
    ]
    for i, ln in enumerate(lines, 1):
        c = ws0.cell(row=i, column=1, value=ln)
        if i == 1:
            c.font = Font(bold=True, size=13)
        elif ln.startswith("   "):
            c.font = _NOTE_FONT

    ws = wb.create_sheet("Waste_Vector")
    for j, h in enumerate(["Oxide", "Mass fraction"], 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = _BOLD
        c.fill = _HDR_FILL
        c.alignment = Alignment(horizontal="center")
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 16
    ws.freeze_panes = "A2"
    example = EXAMPLE_WASTES["High Al2O3"]
    # Extended template: all 60 requested oxide rows (order as requested),
    # each with a Notes entry; recognized oxides in the example waste are
    # pre-filled with that value.  RE2O3 carries the lumped lanthanides.
    r = 2
    if extended:
        ws.cell(row=1, column=3, value="Notes").font = _BOLD
        ws.cell(row=1, column=3).fill = _HDR_FILL
        note_map = {}
        for ox in LUMPED:
            note_map[ox] = ("lumped: enter its SUM on the RE2O3 row — an "
                            "individual value here is diluent-only")
        note_map["RE2O3"] = ("lanthanide/actinide lump (La/Ce/Pr/Nd/Sm/Eu/"
                             "Gd + Ac/Am/Cm, LN basis): sum the lump "
                             "constituents here")
        for ox in DILUENTS:
            note_map[ox] = ("no glass column in the engine: mass enters the "
                            "normalization only (diluent)")
        # Lumped lanthanides of the example waste surface on the RE2O3 row
        re2o3_sum = sum(float(example[k]) for k in LUMPED if example.get(k))
        for ox in USER_OXIDES_60:
            val = None
            if ox == "RE2O3":
                val = re2o3_sum
            elif ox not in LUMPED and ox not in DILUENTS and example.get(ox):
                val = float(example[ox])
            ws.cell(row=r, column=1, value=ox)
            if val:
                ws.cell(row=r, column=2, value=val)
            if ox in note_map:
                ws.cell(row=r, column=3, value=note_map[ox]).font = _NOTE_FONT
            r += 1
        for ox in WASTE_OXIDES:
            if ox in USER_OXIDES_60:
                continue
            ws.cell(row=r, column=1, value=ox)
            if example.get(ox):
                ws.cell(row=r, column=2, value=float(example[ox]))
            r += 1
    else:
        prefilled = [o for o in WASTE_OXIDES if example.get(o)]
        for ox in prefilled:
            ws.cell(row=r, column=1, value=ox)
            ws.cell(row=r, column=2, value=float(example[ox]))
            r += 1
        for ox in WASTE_OXIDES:
            if ox not in prefilled:
                ws.cell(row=r, column=1, value=ox)
                r += 1

    ws2 = wb.create_sheet("Settings")
    for j, h in enumerate(["Setting", "Value", "Units"], 1):
        c = ws2.cell(row=1, column=j, value=h)
        c.font = _BOLD
        c.fill = _HDR_FILL
    ws2.column_dimensions["A"].width = 22
    settings = [
        ("waste_mass_kg", 1000.0, "kg", "Total waste oxide mass; scales absolute output quantities. Ignored if 0."),
        ("confidence", 0.90, "-", "Upred confidence level: 0.90 recommended for formulation, 0.99 for the Table 3.7 examples."),
    ]
    for i, (k, v, u, note) in enumerate(settings, 2):
        ws2.cell(row=i, column=1, value=k).font = _BOLD
        ws2.cell(row=i, column=2, value=v)
        ws2.cell(row=i, column=3, value=u)
        ws2.cell(row=i, column=4, value=note).font = _NOTE_FONT
        ws2.column_dimensions["D"].width = 80

    wb.save(path)
    return path


# ---------------------------------------------------------------- read
def read_template(path: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Read a waste-vector template → (waste dict, settings dict).

    Raises ValueError with a user-facing message on any malformed input.
    """
    try:
        wb = load_workbook(path, data_only=True)
    except ValueError as e:
        raise ValueError(f"Cannot read '{path}' — not a valid Excel workbook: {e}") from None
    except Exception as e:  # openpyxl surfaces corrupt zips as raw exceptions
        raise ValueError(f"Cannot read '{path}': {type(e).__name__}: {e}") from None
    if "Waste_Vector" not in wb.sheetnames:
        raise ValueError("Input workbook has no 'Waste_Vector' sheet. "
                         "Generate the default template with: ewg30-lite template")
    ws = wb["Waste_Vector"]
    _known = set(USER_OXIDES_60) | set(WASTE_OXIDES) | {"RE2O3"}
    waste: Dict[str, float] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        ox, val = row[0], row[1] if len(row) > 1 else None
        if ox is None or str(ox).strip() == "":
            continue
        ox = str(ox).strip()
        if ox == "Others":
            raise ValueError("'Others' is the engine's internal residual basis "
                             "concept and cannot be a waste constituent — remove "
                             "that row.")
        if val is None or val == "":
            continue
        if ox not in _known:
            raise ValueError(
                f"Unrecognized oxide name '{ox}' on the Waste_Vector sheet. "
                "A typo here would silently dilute the formulation. Check the "
                "spelling against the template (e.g. 'Al2O3', not 'Al2o3'); "
                "lumped lanthanides must be entered on the RE2O3 row.")
        try:
            v = float(val)
        except (TypeError, ValueError):
            raise ValueError(f"Non-numeric mass fraction for '{ox}': {val!r}")
        if v < 0:
            raise ValueError(f"Negative mass fraction for '{ox}'.")
        if v > 0:
            waste[ox] = v
    tot = sum(waste.values())
    if tot <= 0:
        raise ValueError("Waste vector is empty — enter at least one positive "
                         "mass fraction on the Waste_Vector sheet.")
    waste = {k: v for k, v in waste.items()}  # engine normalizes internally
    settings: Dict[str, float] = {"waste_mass_kg": 1000.0, "confidence": 0.90}
    if "Settings" not in wb.sheetnames:
        raise ValueError("Input workbook has no 'Settings' sheet. The confidence "
                         "level materially changes every constraint margin, so it "
                         "must be explicit — regenerate the template with: "
                         "ewg30-lite template, then re-enter your waste vector.")
    for row in wb["Settings"].iter_rows(min_row=2, values_only=True):
        if not row or row[0] is None:
            continue
        k = str(row[0]).strip()
        if k == "waste_mass_kg" and row[1] is not None:
            settings["waste_mass_kg"] = max(float(row[1]), 0.0)
        elif k == "confidence" and row[1] is not None:
            c = float(row[1])
            if not (0.0 < c < 1.0):
                raise ValueError(f"confidence must be in (0, 1), got {c}")
            settings["confidence"] = c
    return waste, settings


# ---------------------------------------------------------------- output
def recipe_basis(res: Dict) -> Dict:
    """Normalize a result into the batch/recipe basis.

    Returns dict with:
      xn          x normalized so sum(x)==1 exactly (the glass is invariant
                  to this rescale, so margins and composition are unchanged)
      sum_x_raw   the pre-normalization sum (flag when it deviates)
      gfc_raw     as-fired chemical mass fraction per unit glass output:
                  (x_k/sum(x)) / y_k, y_k = sum(GFCS[k].values()); computed
                  from x when the engine did not provide it
      invalid     False unless re-normalizing produced an empty/zero basis
    The component-oxide wt% column built from xn (with the Waste row = waste
    loading) sums to exactly 100 for every result, including the closed-out
    candidates whose raw x violated sum(x)==1.
    """
    from .ewg.gfc import GFCS, GFC_NAMES
    xn = {k: float(v) for k, v in (res.get("x") or {}).items()}
    tot = sum(xn.get(n, 0.0) for n in ["Waste"] + list(GFC_NAMES))
    sum_x_raw = tot
    invalid = not (tot > 1e-9)
    if not invalid and abs(tot - 1.0) > 0:
        xn = {k: v / tot for k, v in xn.items()}
    gfc_raw = {k: float(v) for k, v in
               (res.get("gfc_raw_mass_fraction") or {}).items()}
    if not gfc_raw:
        for nm in GFC_NAMES:
            y = sum(GFCS[nm].values())
            if xn.get(nm, 0.0) > 1e-12 and y > 1e-12:
                gfc_raw[nm] = xn[nm] / y
    return {"xn": xn, "sum_x_raw": sum_x_raw, "gfc_raw": gfc_raw,
            "invalid": invalid}


def _write_gfc_batch_table(ws, r, res, waste_mass_kg):
    """Write the practical per-batch GFC table used by every output writer.

    Columns: Component | Required as-fired (kg per batch) | As-fired fraction
    of melt feed (wt%) | Component oxide in glass (wt%, Table 3.5 basis).
    The oxide-in-glass column is built from x NORMALIZED so sum(x)==1 — the
    glass (x@M)/sum(x@M) is invariant to that rescale, so composition and
    margins are unchanged while the column (incl. the Waste row = physical
    waste loading) sums to exactly 100 for every result, including
    closed-out candidates whose raw x violated sum(x)==1.  Batch sizing uses
    the PHYSICAL waste loading (waste oxide / glass), never the raw solver
    objective.
    """
    from .ewg.gfc import GFC_NAMES
    rb = recipe_basis(res)
    xn, gfc_raw, sum_x_raw = rb["xn"], rb["gfc_raw"], rb["sum_x_raw"]
    wl = res.get("wl_physical") or res.get("waste_loading") or 0.0
    glass_kg = (waste_mass_kg / wl) if (waste_mass_kg and wl > 0) else None
    for j, h in enumerate(["Component", "Required as-fired (kg per batch)",
                           "As-fired fraction of melt feed (wt%)",
                           "Component oxide in glass (wt%, T3.5)"], 1):
        c = ws.cell(row=r, column=j, value=h)
        c.font = _BOLD
        c.fill = _HDR_FILL
    r += 1
    # feed composition: waste as-fired = the whole input mass
    _DISPLAY = {"BoricAcid": "Boric acid", "Na2CO3": "Soda ash (Na2CO3)",
                "Li2CO3": "Lithium carbonate", "Cr2O3": "Chromia (Cr2O3)",
                "Silica": "Silica (SiO2)", "Kyanite": "Kyanite",
                "Wollastonite": "Wollastonite", "Zincite": "Zincite (ZnO)",
                "Zircon": "Zircon", "V2O5": "Vanadia (V2O5)"}
    xgfc_sum = sum(xn.get(n, 0.0) for n in GFC_NAMES)
    waste_raw_kg = waste_mass_kg or None
    gfc_raw_kg = {nm: (gfc_raw.get(nm, 0.0) * glass_kg)
                  for nm in GFC_NAMES} if glass_kg else {}
    feed_tot = None
    if waste_raw_kg is not None:
        feed_tot = waste_raw_kg + sum(gfc_raw_kg.values())
    rows = [("Waste", waste_raw_kg)] + [
        (nm, gfc_raw_kg.get(nm) or None) for nm in GFC_NAMES]
    for name, kg in rows:
        is_waste = name == "Waste"
        pct = 100.0 * wl if is_waste else 100.0 * xn.get(name, 0.0)
        disp = "Waste" if is_waste else _DISPLAY.get(name, name)
        ws.cell(row=r, column=1, value=disp).font = _BOLD if is_waste else Font()
        if kg is not None:
            c = ws.cell(row=r, column=2, value=kg)
            c.number_format = "0.000"
        if kg is not None and feed_tot:
            c = ws.cell(row=r, column=3, value=100.0 * kg / feed_tot)
            c.number_format = "0.0000"
        c = ws.cell(row=r, column=4, value=pct)
        c.number_format = "0.000000"
        r += 1
    ws.cell(row=r, column=1, value="TOTAL").font = _BOLD
    if feed_tot:
        c = ws.cell(row=r, column=2, value=feed_tot)
        c.number_format = "0.000"
        c = ws.cell(row=r, column=3, value=100.0)
        c.number_format = "0.0000"
    c = ws.cell(row=r, column=4,
                value=100.0 * wl + 100.0 * xgfc_sum)
    c.number_format = "0.000000"
    c.font = _BOLD
    r += 1
    # basis audit note (re-basing is a uniform rescale: the glass, and
    # therefore every constraint margin, is unchanged — no re-audit needed)
    if rb["invalid"]:
        r = _kv_table(ws, r, [
            ("Recipe basis", "INVALID",
             "solver x was empty or degenerate — recipe not usable"),
        ], headers=("Basis audit", "Value", "Note"))
    elif abs(sum_x_raw - 1.0) > 1e-4:
        r = _kv_table(ws, r, [
            ("sum(x) of raw solver vector", sum_x_raw,
             "re-based to sum(x)=1 for this table; the glass is invariant "
             "to this rescale, so all constraint margins are unchanged"),
        ], headers=("Basis audit", "Value", "Note"))
    if glass_kg:
        r = _kv_table(ws, r, [
            ("Glass output (kg per batch)", glass_kg, "waste mass / physical waste loading"),
            ("Total melt feed (kg per batch)", feed_tot, "waste + all GFCs, as-fired"),
        ], headers=("Quantity", "Value", "Units"))
    ws.column_dimensions["A"].width = 30
    return r


def _ws_title(ws, text, note=""):
    ws.cell(row=1, column=1, value=text).font = Font(bold=True, size=13)
    r = 2
    if note:
        ws.cell(row=r, column=1, value=note).font = _NOTE_FONT
        r += 1
    return r + 1


def _kv_table(ws, r, rows, headers=("Quantity", "Value", "")):
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=r, column=j, value=h)
        c.font = _BOLD
        c.fill = _HDR_FILL
    r += 1
    for label, val, extra in rows:
        ws.cell(row=r, column=1, value=label)
        if isinstance(val, float):
            ws.cell(row=r, column=2, value=val).number_format = "General"
        else:
            ws.cell(row=r, column=2, value=val)
        ws.cell(row=r, column=3, value=extra)
        r += 1
    return r


def write_output(res: Dict, waste: Dict[str, float], settings: Dict[str, float],
                out_path: str) -> str:
    """Write the result workbook — the lite counterpart of the full
    application's Excel export (Campaign-detail + Glass Formers & Glass +
    Glass Properties & Constraints information, single formulation)."""
    if waste_mass_kg := settings.get("waste_mass_kg", 0.0):
        # batch sizing uses the PHYSICAL loading (waste oxide / glass) — the
        # raw solver objective can sit on a violated sum(x) basis
        wl_phys = res.get("wl_physical") or res["waste_loading"]
        glass_kg = waste_mass_kg / wl_phys
    else:
        glass_kg = None
    conf = settings.get("confidence", 0.90)
    ev = res["evaluation"]
    wb = Workbook()

    # -------- Summary
    ws = wb.active
    if ws is None:
        ws = wb.create_sheet()  # pragma: no cover (openpyxl always provides)
    ws.title = "Summary"
    r = _ws_title(
        ws, "EWG3.0 Glass Formulation — Summary",
        "Optimizer: maximize waste loading subject to the PNNL-38953 (EWG3.0) "
        "Table 3.1 constraint set, identical to the full application's "
        "ewg.optimize.formulate.")
    r = _kv_table(ws, r, [
        ("Optimizer success", "PASS" if res["success"] else "FAIL", res["message"]),
        ("Waste loading", res["wl_physical"] * 100.0, "wt% (waste oxide in glass)"),
        ("Glass mass", glass_kg, "kg"),
        ("Waste mass (input)", waste_mass_kg or None, "kg"),
        ("Total GFC demand", (sum(recipe_basis(res)["gfc_raw"].values()) * glass_kg
                               if glass_kg else None), "kg (as-fired)"),
        ("Upred confidence", conf, "-"),
        ("All glass constraints pass", "PASS" if ev.all_pass else "FAIL", ""),
    ], headers=("Quantity", "Value", "Units / note"))
    wl_max = res.get("waste_loading") or 0.0
    if abs(wl_max - res["wl_physical"]) > 1e-6 * max(1.0, res["wl_physical"]):
        _sx = res.get("glass_input_total") or 0.0
        r = _kv_table(ws, r, [
            ("Raw solver objective", wl_max * 100.0,
             f"wt percent: the raw solver result sits on a sum(x)={_sx:.4f} "
             "basis; every quantity in this workbook is sized on the "
             "physical loading above, which reproduces the same glass"),
        ], headers=("Quantity", "Value", "Units / note"))
    for rr in range(5, r):
        c = ws.cell(row=rr, column=2)
        if isinstance(c.value, float):
            c.number_format = "0.000" if c.value > 2.0 else "0.000000"
    ws.column_dimensions["A"].width = 44
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 60

    # -------- Input waste
    ws = wb.create_sheet("Input_Waste")
    r = _ws_title(ws, "Waste vector (as entered, normalized)")
    tot = sum(waste.values())
    ws.append(["Oxide", "Mass fraction", "wt%"])
    for j in range(1, 4):
        ws.cell(row=r, column=j).font = _BOLD
        ws.cell(row=r, column=j).fill = _HDR_FILL
    r += 1
    for ox in sorted(waste, key=lambda o: -waste[o]):
        mf = waste[ox] / tot
        ws.cell(row=r, column=1, value=ox)
        ws.cell(row=r, column=2, value=mf).number_format = "0.000000"
        ws.cell(row=r, column=3, value=mf * 100.0).number_format = "0.0000"
        r += 1

    # -------- GFC recipe (practical batch basis; shared table writer)
    ws = wb.create_sheet("GFC_Recipe")
    r = _ws_title(
        ws, "Glass-forming chemicals (GFC) — batch recipe",
        "Batch application table: required as-fired kg of each chemical per "
        "batch, its fraction of the total melt feed, and its component-oxide "
        "mass fraction of the GLASS (PNNL-38953 Table 3.5 basis; the column "
        "sums to exactly 100 with the Waste row).  Batch sized from the "
        "physical waste loading (waste oxide / glass).")
    r = _write_gfc_batch_table(ws, r, res, waste_mass_kg)
    ws.column_dimensions["A"].width = 30

    # -------- Glass composition (mirrors Glass composition sections)
    ws = wb.create_sheet("Glass_Composition")
    r = _ws_title(
        ws, "Glass composition (full oxide mass fractions)",
        "Sums < 1.0 by the volatile fraction — H2O/halogens leave the melt "
        "(physical closure, not an error).")
    for j, h in enumerate(["Oxide", "Mass fraction", "wt%"], 1):
        c = ws.cell(row=r, column=j, value=h)
        c.font = _BOLD
        c.fill = _HDR_FILL
    r += 1
    glass = res["glass"]
    for ox in sorted(glass, key=lambda o: -glass[o]):
        if glass[ox] <= 0:
            continue
        ws.cell(row=r, column=1, value=ox)
        ws.cell(row=r, column=2, value=float(glass[ox])).number_format = "0.000000"
        ws.cell(row=r, column=3, value=float(glass[ox]) * 100.0).number_format = "0.0000"
        r += 1
    ws.cell(row=r, column=1, value="TOTAL").font = _BOLD
    ws.cell(row=r, column=2, value=float(sum(glass.values()))).number_format = "0.000000"

    # -------- Glass properties (mirrors 'Glass Properties & Constraints')
    ws = wb.create_sheet("Glass_Properties")
    r = _ws_title(
        ws, "Glass Properties (EWG3.0 property models)",
        "Each property on its own published basis; Upred = prediction-uncertainty "
        "margin (Appendix C covariances).  Same rows the full application's "
        "Glass Properties export tab carries.")
    for j, h in enumerate(["Property", "Value", "Units"], 1):
        c = ws.cell(row=r, column=j, value=h)
        c.font = _BOLD
        c.fill = _HDR_FILL
    r += 1

    def prow(label, val, unit=""):
        nonlocal r
        ws.cell(row=r, column=1, value=label)
        if isinstance(val, float):
            ws.cell(row=r, column=2, value=val).number_format = "0.000000"
        else:
            ws.cell(row=r, column=2, value=val)
        ws.cell(row=r, column=3, value=unit)
        r += 1

    def uprow(key):
        nonlocal r
        u = (ev.upred or {}).get(key)
        if u is not None:
            prow("  Upred", float(u))

    up = ev.upred or {}
    prow("Waste loading (wt%)", res["waste_loading"] * 100.0, "wt%")
    prow("Viscosity @1150 °C", ev.eta1150, "Pa·s"); uprow("eta1150")
    prow("Viscosity @1100 °C", ev.eta1100, "Pa·s")
    prow("Conductivity @1100 °C", ev.ec1100, "S/m")
    prow("Conductivity @1200 °C", ev.ec1200, "S/m")
    prow("PCT Ave ln[NCAve] (model value)", ev.ave_ln_nl, "ln(g/L)")
    prow("PCT NCAve", ev.nca_g_l, "g/L"); uprow("pct")
    prow("Sulfate solubility wSO3-3TS", ev.wso3_3ts, "wt%"); uprow("wso3")
    prow("wSO3-MT = 3TS − 0.33", ev.wso3_3ts - 0.33, "wt%")
    prow("Glass SO3", float(glass.get("SO3", 0.0)) * 100.0, "wt%")
    prow("K-3 corrosion k1208", math.exp(ev.ln_k1208), "in"); uprow("k1208")
    prow("K-3 ln[k1208] (model value)", ev.ln_k1208, "ln(in)")
    prow("Nepheline distance P (NP_P)", ev.np_p, "-"); uprow("np_p")
    prow("Immiscibility N_NaLi", ev.NNaLi, "-")
    prow("NALK = Na2O + 0.66 K2O + 2.07 Li2O", ev.NALK, "-")
    prow("NSiAl = SiO2 + 1.697 Al2O3", ev.NSiAl, "-")
    prow("NSiBi = SiO2 + 1.697 Bi2O3", ev.NSiBi, "-")
    prow("TLC limit P (gated, ≤1050 °C)", ev.tl_p, "°C"); uprow("tl_p")
    prow("TLC limit Zr (gated, ≤1050 °C)", ev.tl_zr, "°C"); uprow("tl_zr")
    prow("C950 spinel", ev.c950, "vol%"); uprow("c950")
    prow("TCLP ln[rB] (model value)", ev.ln_tclp_rB, "ln(mg/L)"); uprow("tclp")
    for el, key in (("Cd", "CCd"), ("Cr", "CCr"), ("V", "CV")):
        raw = (ev._tclp_raw or {}).get(el)
        if raw is not None:
            prow(f"TCLP C{el} (raw Upred-free)", float(raw), "mg/L")
    prow("BR glass fluoride gF", ev.gF_br, "wt% (BR basis)")
    prow("BR glass sulfate gSO3", ev.gSO3_br, "wt% (BR basis)")
    ws.column_dimensions["A"].width = 44

    # -------- Constraints (value, limit, pass/fail)
    ws = wb.create_sheet("Constraints")
    r = _ws_title(
        ws, "Property constraints (Upred margins included)",
        "value_used / limit / pass per constraint — the optimizer's own "
        "constraint evaluation, mirroring the full application export.")
    for j, h in enumerate(["Constraint", "Key", "Units", "Value",
                           "Limit", "Pass/Fail"], 1):
        c = ws.cell(row=r, column=j, value=h)
        c.font = _BOLD
        c.fill = _HDR_FILL
    r += 1
    cons = ev.constraints or {}
    for ck in sorted(cons):
        v, ok = cons[ck]
        limit = _cons_limit(ck)
        ws.cell(row=r, column=1, value=_CONS_HUMAN.get(ck, ck))
        ws.cell(row=r, column=2, value=ck)
        ws.cell(row=r, column=3, value=_CONS_UNITS.get(ck, ""))
        if isinstance(v, (int, float)):
            ws.cell(row=r, column=4, value=float(v)).number_format = "0.000000"
        else:
            ws.cell(row=r, column=4, value=str(v))
        if isinstance(limit, (int, float)):
            ws.cell(row=r, column=5, value=float(limit)).number_format = "0.000000"
        else:
            ws.cell(row=r, column=5, value=str(limit) if limit is not None else "per-value")
        ws.cell(row=r, column=6, value="PASS" if ok else "FAIL")
        r += 1
    c = ws.cell(row=r, column=1, value="ALL CONSTRAINTS")
    c.font = _BOLD
    ws.cell(row=r, column=6, value="PASS" if ev.all_pass else "FAIL").font = _BOLD
    for col, w in (("A", 40), ("B", 22), ("C", 10), ("D", 14), ("E", 14), ("F", 10)):
        ws.column_dimensions[col].width = w

    wb.save(out_path)
    return out_path


_CONS_UNITS = {
    "PCT_NL_g_m2": "g/m²", "PCT_NCAve_g_L": "g/L", "eta1150_Pa.s": "Pa·s",
    "eta1150_up": "Pa·s", "eta1150_lo": "Pa·s", "eta1100_Pa.s": "Pa·s",
    "eta1100_max": "Pa·s", "ec1100_S_cm": "S/cm", "ec1100_min": "S/m",
    "ec1200_S_cm": "S/cm", "ec1200_max": "S/m", "wSO3_MT_wt%": "wt%",
    "k1208_in": "in", "kneck_1208_in": "in", "p_phosphate": "-",
    "NP_P": "-", "N_NaLi": "-", "NALK_bounds": "-", "NSiAl_bounds": "-",
    "NSiBi_bounds": "-", "TCLP_rB_mg_L": "mg/L", "TCLP_CCd": "mg/L",
    "TCLP_CCr": "mg/L", "TCLP_CV": "mg/L", "TL-P_1050C": "°C",
    "TL-Zr_1050C": "°C", "C950_vol%": "vol%", "gF_br_2.5wt%": "wt%",
    "nonspinel_ThZr": "wt%",
}


_CONS_HUMAN = {
    "PCT_NCAve_g_L": "PCT NCAve ≤ 12.88 g/L", "PCT_NL_g_m2": "PCT NL ≤ 12.88 (legacy key)",
    "eta1150_Pa.s": "Viscosity 2–8 Pa·s @1150 °C", "eta1150_up": "η1150 ≤ 8 Pa·s",
    "eta1150_lo": "η1150 ≥ 2 Pa·s", "eta1100_Pa.s": "η1100 < 15 Pa·s",
    "eta1100_max": "η1100 < 15 Pa·s", "ec1100_S_cm": "ε1100 ≥ 10 (legacy S/cm key)",
    "ec1100_min": "ε1100 ≥ 10 S/m", "ec1200_S_cm": "ε1200 ≤ 70 (legacy S/cm key)",
    "ec1200_max": "ε1200 ≤ 70 S/m", "wSO3_MT_wt%": "Glass SO3 ≤ wSO3-3TS − 0.33 wt%",
    "k1208_in": "K-3 kneck ≤ 0.025 in @1208", "kneck_1208_in": "K-3 kneck ≤ 0.025 in @1208",
    "p_phosphate": "Phosphate P(fail) (DEPRECATED EWG2.5)",
    "NP_P": "Nepheline P ≥ 0.031", "N_NaLi": "Immiscibility NNaLi ≥ 0.20",
    "NALK_bounds": "NAlk range", "NSiAl_bounds": "NSiAl range",
    "NSiBi_bounds": "NSiBi range", "TCLP_rB_mg_L": "TCLP rB proxy",
    "TCLP_CCd": "TCLP Cd ≤ 0.48 mg/L", "TCLP_CCr": "TCLP Cr ≤ 4.95 mg/L",
    "TCLP_CV": "TCLP V ≤ 16.9 mg/L", "TL-P_1050C": "TLC P ≤ 1050 °C (gated)",
    "TL-Zr_1050C": "TLC Zr ≤ 1050 °C (gated)", "C950_vol%": "C950 spinel ≤ 1.0 vol%",
    "gF_br_2.5wt%": "BR fluoride ≤ 2.5 wt%", "nonspinel_ThZr": "ThO2+ZrO2 < 13 wt%",
}


def _cons_limit(ck: str):
    """Published limit for a constraint key — replicated verbatim from the full
    application's ewg/export_excel.py:_cons_limit (EWG3.0 Table 3.1/3.2)."""
    from .ewg import properties as P
    if ck == "PCT_NL_g_m2":   return 12.88
    if ck == "PCT_NCAve_g_L": return P.PCT_LIMIT_G_L
    if ck == "eta1150_Pa.s":  return "2.0 - 8.0"
    if ck == "eta1150_up":    return P.ETA1150_RANGE[1]
    if ck == "eta1150_lo":    return P.ETA1150_RANGE[0]
    if ck == "eta1100_Pa.s":  return P.ETA1100_MAX
    if ck == "eta1100_max":   return P.ETA1100_MAX
    if ck == "ec1100_S_cm":   return P.EC1100_MIN / 10.0
    if ck == "ec1100_min":    return P.EC1100_MIN
    if ck == "ec1200_S_cm":   return P.EC1200_MAX / 10.0
    if ck == "ec1200_max":    return P.EC1200_MAX
    if ck == "wSO3_MT_wt%":   return None
    if ck == "k1208_in":      return 0.025
    if ck == "kneck_1208_in": return P.KNECK_LIMIT_IN
    if ck == "p_phosphate":   return None
    if ck == "NP_P":          return P.NPH_P_MIN
    if ck == "N_NaLi":        return P.IMMIN_MIN
    if ck == "TCLP_rB_mg_L":  return None
    if ck == "TCLP_CCd":      return 0.48
    if ck == "TCLP_CCr":      return 4.95
    if ck == "TCLP_CV":       return 16.9
    if ck == "TL-P_1050C":    return P.TL_LIMIT_C
    if ck == "TL-Zr_1050C":   return P.TL_LIMIT_C
    if ck == "C950_vol%":     return P.C950_MAX
    if ck == "gF_br_2.5wt%":  return P.F_BR_MAX
    if ck == "nonspinel_ThZr": return P.THO2_ZRO2_MAX
    if ck == "NALK_bounds":   return f"{P.NALK_RANGE[0]} - {P.NALK_RANGE[1]}"
    if ck == "NSiAl_bounds":  return f"{P.NSIAL_RANGE[0]} - {P.NSIAL_RANGE[1]}"
    if ck == "NSiBi_bounds":  return f"{P.NSIBI_RANGE[0]} - {P.NSIBI_RANGE[1]}"
    if ck.startswith("MV_"):  return None
    return None
