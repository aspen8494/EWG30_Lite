"""EWG3.0 Formulator Lite — batch formulation.

Run MULTIPLE waste compositions from ONE input workbook: each additional
column on the Waste_Vector sheet is its own waste (column B is the primary /
"Waste 1"; columns C.. carry the extra vectors, named by their row-1 header).

  ewg30-lite template --batch 4 -o batch_in.xlsx
      -> template with 4 waste columns (waste 2..4 demo-filled so it runs as-is)
  ewg30-lite run batch_in.xlsx -o batch_out.xlsx --engine slsqp|apopt
      -> Batch_Summary + per-waste Recipe / Constraints sheets

Engine: 'slsqp' is the shipped reference ladder (fast); 'apopt' is the
GEKKO->APOPT direct engine (gekko-optimizer branch; error on branches
without it).  Same constraint set either way — PNNL-38953 Table 3.1.
"""
from __future__ import annotations

import math
import os
import re
import time
from typing import Dict, List, Tuple

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font

from .io_excel import (_CONS_HUMAN, _CONS_UNITS, _BOLD, _HDR_FILL,
                       _NOTE_FONT, _cons_limit, _ws_title, _kv_table,
                       WASTE_OXIDES, USER_OXIDES_60)
from .ewg.gfc import EXAMPLE_WASTES, GFC_NAMES
from .ewg.optimize import FULL_OXIDES

_KNOWN = set(USER_OXIDES_60) | set(WASTE_OXIDES) | {"RE2O3"}
_MAX_BATCH = 12
_BAD_SHEET = re.compile(r"[\[\]:*?/\\]")


def _validate_oxide(ox, val, col_note: str):
    """Shared per-cell validation (mirrors io_excel.read_template exactly)."""
    if ox == "Others":
        raise ValueError(
            "'Others' is the engine's internal residual basis concept and "
            f"cannot be a waste constituent (column {col_note}) — remove that row.")
    if ox not in _KNOWN:
        raise ValueError(
            f"Unrecognized oxide name '{ox}' on the Waste_Vector sheet "
            f"(column {col_note}). A typo here would silently dilute the "
            "formulation. Check the spelling against the template "
            "(e.g. 'Al2O3', not 'Al2o3'); lumped lanthanides go on the RE2O3 row.")
    try:
        v = float(val)
    except (TypeError, ValueError):
        raise ValueError(f"Non-numeric mass fraction for '{ox}' "
                         f"(column {col_note}): {val!r}")
    if v < 0:
        raise ValueError(f"Negative mass fraction for '{ox}' (column {col_note}).")
    return v


def _read_settings(wb, path) -> Dict[str, float]:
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
    return settings


def build_batch_template(path: str, n_wastes: int = 4,
                         extended: bool = False) -> str:
    """Write an input template with `n_wastes` waste columns.

    Column B is the primary waste (defaults to the PNNL-38953 Table 3.4
    'High Al2O3' example); columns C.. each hold one more waste, named by
    their row-1 header (rename freely — the name labels the output sheets).
    The first extra column is demo-filled with the 'High F' example so the
    template runs as-is out of the box.
    """
    # reuse the single-waste builder, then widen it
    from .io_excel import build_template
    build_template(path, extended=extended)
    n_wastes = max(1, min(int(n_wastes), _MAX_BATCH))
    if n_wastes == 1:
        return path
    wb = load_workbook(path)
    from .io_excel import USER_OXIDES_60 as _U60
    from openpyxl.styles import Alignment
    ws = wb["Waste_Vector"]
    max_row = ws.max_row
    for k in range(2, n_wastes + 1):  # data columns 2..n_wastes
        j = k  # column index (B=2 primary, C=3 first extra...)
        if j == 2:
            continue
        c = ws.cell(row=1, column=j, value=f"Waste {k}")
        c.font = _BOLD
        c.fill = _HDR_FILL
        c.alignment = Alignment(horizontal="center")
        # demo-fill only the first extra column with the High F example so
        # the unedited template immediately solves 2 wastes; the rest are blank
        if k == 3:
            ex = EXAMPLE_WASTES["High F"]
            for i in range(2, max_row + 1):
                ox = ws.cell(row=i, column=1).value
                if ox and str(ox).strip() in ex:
                    ws.cell(row=i, column=j, value=float(ex[str(ox).strip()]))
    ws0 = wb["README"]
    note = [
        "",
        "BATCH MODE: every populated data column on 'Waste_Vector' is run as its",
        "own waste.  Column B = waste 1; columns C.. = wastes 2..N, named by their",
        "row-1 header (rename freely).  Rename sheets of the output carry the",
        "same names.",
    ]
    r = ws0.max_row + 1
    for ln in note:
        c = ws0.cell(row=r, column=1, value=ln)
        if ln.strip():
            c.font = _NOTE_FONT
        r += 1
    wb.save(path)
    return path


def read_batch_template(path: str) -> Tuple[List[Tuple[str, Dict[str, float]]],
                                            Dict[str, float]]:
    """Read a multi-column waste template → ([(name, waste), ...], settings).

    Column B is waste 1 (its row-1 header is the name, default 'Waste 1').
    Any column C.. whose row-1 header is non-empty AND which carries at
    least one positive value is an additional waste.  Columns with a header
    but no data are ignored (blank spare columns are normal in a batch
    template).  At least one waste must carry data.
    """
    from .io_excel import read_template  # noqa: F401  (validation parity)
    try:
        wb = load_workbook(path, data_only=True)
    except ValueError as e:
        raise ValueError(f"Cannot read '{path}' — not a valid Excel workbook: {e}") from None
    except Exception as e:
        raise ValueError(f"Cannot read '{path}': {type(e).__name__}: {e}") from None
    if "Waste_Vector" not in wb.sheetnames:
        raise ValueError("Input workbook has no 'Waste_Vector' sheet. "
                         "Generate the default template with: ewg30-lite template")
    ws = wb["Waste_Vector"]
    grid = list(ws.iter_rows(values_only=True))
    if not grid:
        raise ValueError("Waste_Vector sheet is empty.")
    headers = [("" if h is None else str(h).strip()) for h in grid[0]]

    wastes: List[Tuple[str, Dict[str, float]]] = []
    ncols = len(headers)
    for idx in range(1, ncols):  # 0-based: index 1 == column B (primary)
        raw_name = headers[idx]
        if not raw_name:
            continue  # unlabelled spare column — ignored
        col_note = (f"'{raw_name}', column "
                    f"{chr(65 + (idx if idx < 26 else 25))}")
        waste: Dict[str, float] = {}
        for row in grid[1:]:
            if not row or row[0] is None or str(row[0]).strip() == "":
                continue
            ox = str(row[0]).strip()
            val = row[idx] if idx < len(row) else None
            if val is None or val == "":
                continue
            v = _validate_oxide(ox, val, raw_name)
            if v > 0:
                waste[ox] = v
        tot = sum(waste.values())
        if tot > 0:
            wastes.append((raw_name, waste))
    if not wastes:
        raise ValueError("Waste vector empty — enter at least one positive mass "
                         "fraction in a labelled column on the Waste_Vector sheet "
                         "(column B, or the extra batch columns).")
    return wastes, _read_settings(wb, path)


# ------------------------------------------------------------------ solve
def solve_batch(wastes, settings: Dict[str, float],
                engine: str = "slsqp", on_progress=None) -> List[Dict]:
    """Solve every (name, waste) pair; failures are recorded, not raised."""
    conf = settings.get("confidence", 0.90)
    if engine not in ("slsqp", "apopt"):
        raise ValueError(f"Unknown engine '{engine}' (use 'slsqp' or 'apopt')")
    import numpy as np
    from .ewg import properties as P
    from .ewg.optimize import _rows
    apopt = None
    if engine == "apopt":
        try:
            from .ewg.solve_apopt import solve_apopt as apopt
        except ImportError:
            raise ValueError(
                "The APOPT engine (ewg.solve_apopt) is not on this branch — "
                "use --engine slsqp (or check out gekko-optimizer).") from None
    out: List[Dict] = []
    for name, waste in wastes:
        row: Dict = {"name": name, "engine": engine, "confidence": conf,
                     "n_oxides": len(waste)}
        t0 = time.time()
        try:
            if apopt is not None:
                res = apopt(dict(waste), confidence=conf)
            else:
                from .ewg import optimize
                res = optimize.formulate(dict(waste), confidence=conf)
            # normalize across engines
            res.setdefault("wl_physical", res.get("waste_loading", 0.0))
            ev = res.get("evaluation")
            if ev is None and res.get("glass"):
                ev = P.evaluate(dict(res["glass"]), confidence=conf)
                res["evaluation"] = ev
            if res.get("x"):
                xv = np.asarray([float(res["x"][nm])
                                 for nm in ["Waste"] + list(GFC_NAMES)])
                res["glass_input_total"] = float(
                    (xv[:11] @ np.asarray(_rows(dict(waste)))).sum())
            row.update(res)
            row["success"] = bool(res.get("success")) and bool(
                getattr(res.get("evaluation"), "all_pass", False))
            row["error"] = None
        except Exception as e:  # noqa: BLE001 — batch continues on member failure
            row.update({"success": False, "waste_loading": 0.0,
                        "wl_physical": 0.0, "x": {}, "glass": {},
                        "gfc_raw_mass_fraction": {}, "evaluation": None,
                        "message": "", "error": f"{type(e).__name__}: {e}",
                        "glass_input_total": None})
        row["secs"] = round(time.time() - t0, 1)
        out.append(row)
        if on_progress:
            on_progress(name, row)
    return out


# ------------------------------------------------------------------ output
def _sheet_stem(i: int, name: str) -> str:
    s = _BAD_SHEET.sub("_", f"{i} {name}").strip()
    return s[:24]  # leave room for the suffix


def write_batch_output(results: List[Dict], settings: Dict[str, float],
                       out_path: str) -> str:
    """Batch result workbook: Batch_Summary + per-waste Recipe / Constraints."""
    from .ewg.optimize import _rows  # noqa: F401
    wm = settings.get("waste_mass_kg", 0.0)
    wb = Workbook()
    ws = wb.active
    ws.title = "Batch_Summary"
    r = _ws_title(
        ws, "EWG3.0 Glass Formulation — Batch Summary",
        "One row per waste column of the input template; each column carries "
        "its own composition.  Optimizer: maximize waste loading subject to "
        "the PNNL-38953 (EWG3.0) Table 3.1 constraint set per waste.")
    for j, h in enumerate(["Waste", "Engine", "Result", "Waste loading (max)",
                           "Waste loading (physical)", "Glass mass (kg)",
                           "GFC demand (kg, as-fired)", "All constraints",
                           "Solve time (s)", "Note"], 1):
        c = ws.cell(row=r, column=j, value=h)
        c.font = _BOLD
        c.fill = _HDR_FILL
    r += 1
    for res in results:
        glass_kg = (wm / res["waste_loading"]) if (wm and res["waste_loading"]) else None
        gfc = res.get("gfc_raw_mass_fraction") or {}
        vals = [res["name"], res.get("engine", ""),
                "PASS" if res.get("success") else "FAIL",
                res["waste_loading"] * 100.0,
                res["wl_physical"] * 100.0,
                glass_kg,
                sum(gfc.values()) * glass_kg if glass_kg else None,
                "PASS" if res.get("success") else "FAIL",
                res.get("secs"),
                res.get("error") or res.get("message") or ""]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=r, column=j)
            if isinstance(v, float):
                c.value = v
                c.number_format = "0.000000" if j in (4, 5) else "General"
            elif v is not None:
                c.value = v
        r += 1
    for col, w in (("A", 24), ("B", 12), ("C", 8), ("D", 20), ("E", 22),
                   ("F", 16), ("G", 24), ("H", 14), ("I", 14), ("J", 60)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A3"

    for i, res in enumerate(results, 1):
        stem = _sheet_stem(i, res["name"])
        glass_kg = (wm / res["waste_loading"]) if (wm and res["waste_loading"]) else None
        conf = res.get("confidence", 0.90)
        ev = res.get("evaluation")
        glass = res.get("glass") or {}
        x = res.get("x") or {}
        gfc = res.get("gfc_raw_mass_fraction") or {}

        ws = wb.create_sheet(f"{stem} Recipe")
        r = _ws_title(
            ws, f"Waste '{res['name']}' — GFC recipe",
            "Standard basis as in PNNL-38953 Table 3.5: 'Component oxide in "
            "glass (wt%)' = oxide mass fraction of the GLASS contributed by "
            "each component (decision variable x_k × 100); the Waste row "
            "equals the waste loading.")
        for j, h in enumerate(["Component", "Component oxide in glass (wt%)",
                               "As-fired mass fraction of glass output",
                               "As-fired kg"], 1):
            c = ws.cell(row=r, column=j, value=h)
            c.font = _BOLD
            c.fill = _HDR_FILL
        r += 1
        xgfc_sum = float(sum(x.get(n, 0.0) for n in GFC_NAMES))
        wl = res["waste_loading"]
        ws.cell(row=r, column=1, value="Waste").font = _BOLD
        c = ws.cell(row=r, column=2, value=100.0 * (1.0 - xgfc_sum))
        c.number_format = "0.000000"
        if glass_kg:
            c3 = ws.cell(row=r, column=3, value=wl)
            c3.number_format = "0.000000"
            ws.cell(row=r, column=4, value=wl * glass_kg).number_format = "0.000"
        r += 1
        for name in list(GFC_NAMES):
            xk = x.get(name, 0.0)
            raw = gfc.get(name)
            if xk <= 1e-9 and (not raw or raw <= 1e-9):
                continue
            ws.cell(row=r, column=1, value=name)
            c = ws.cell(row=r, column=2, value=100.0 * xk)
            c.number_format = "0.000000"
            if raw is not None:
                ws.cell(row=r, column=3, value=raw).number_format = "0.000000"
                if glass_kg:
                    ws.cell(row=r, column=4,
                            value=raw * glass_kg).number_format = "0.000"
            r += 1
        ws.cell(row=r, column=1, value="Total (GFC only)").font = _BOLD
        c = ws.cell(row=r, column=2, value=100.0 * xgfc_sum)
        c.number_format = "0.000000"
        r += 1
        ws.cell(row=r, column=1, value="Result").font = _BOLD
        ws.cell(row=r, column=2,
                value=("PASS" if res.get("success") else "FAIL")
                + (f" — {res.get('message')}" if res.get("message") else "")
                + (f" — ERROR {res['error']}" if res.get("error") else ""))
        ws.cell(row=r, column=2).font = _NOTE_FONT
        ws.column_dimensions["A"].width = 30

        ws = wb.create_sheet(f"{stem} Constraints")
        r = _ws_title(
            ws, f"Waste '{res['name']}' — glass composition & constraints",
            "Glass composition (full oxide mass fractions; sums < 1.0 by the "
            "volatile fraction — physical closure, not an error), then the "
            "constraint battery with Upred margins included.")
        for j, h in enumerate(["Oxide", "Mass fraction", "wt%"], 1):
            c = ws.cell(row=r, column=j, value=h)
            c.font = _BOLD
            c.fill = _HDR_FILL
        r += 1
        for ox in sorted(glass, key=lambda o: -(glass.get(o) or 0.0)):
            if (glass.get(ox) or 0.0) <= 0:
                continue
            ws.cell(row=r, column=1, value=ox)
            ws.cell(row=r, column=2, value=float(glass[ox])).number_format = "0.000000"
            ws.cell(row=r, column=3,
                    value=float(glass[ox]) * 100.0).number_format = "0.0000"
            r += 1
        ws.cell(row=r, column=1, value="TOTAL").font = _BOLD
        if glass:
            ws.cell(row=r, column=2,
                    value=float(sum(glass.values()))).number_format = "0.000000"
        r += 2
        if ev is not None:
            for j, h in enumerate(["Constraint", "Key", "Value", "Limit",
                                   "Pass/Fail"], 1):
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
                if isinstance(v, (int, float)):
                    ws.cell(row=r, column=3,
                            value=float(v)).number_format = "0.000000"
                else:
                    ws.cell(row=r, column=3, value=str(v))
                if isinstance(limit, (int, float)):
                    ws.cell(row=r, column=4,
                            value=float(limit)).number_format = "0.000000"
                else:
                    ws.cell(row=r, column=4,
                            value=str(limit) if limit is not None else "per-value")
                ws.cell(row=r, column=5, value="PASS" if ok else "FAIL")
                r += 1
            ccell = ws.cell(row=r, column=1, value="ALL CONSTRAINTS")
            ccell.font = _BOLD
            ws.cell(row=r, column=5,
                    value="PASS" if ev.all_pass else "FAIL").font = _BOLD
        for col, w in (("A", 40), ("B", 22), ("C", 14), ("D", 14), ("E", 10)):
            ws.column_dimensions[col].width = w

    wb.save(out_path)
    return out_path
