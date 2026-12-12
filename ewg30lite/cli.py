"""EWG3.0 Formulator Lite — command-line glass formulation.

Pure CLI (no GUI/TUI).  Two commands:

  ewg30-lite template [-o waste_vector_template.xlsx] [--extended] [--batch N]
      Write the default Excel input template (waste vector + settings).
      --batch N adds N-1 extra waste columns: every populated, labelled data
      column on 'Waste_Vector' is then run as its own waste.

  ewg30-lite run <input.xlsx> [-o output.xlsx] [--engine slsqp|apopt]
      Formulate the user's waste vector(s) with the full application's EWG3.0
      algorithm (PNNL-38953) and write the Excel result workbook mirroring
      the full application's export content.
      Single-column input -> the classic single formulation workbook.
      Multi-column input (batch template) -> Batch_Summary + per-waste
      Recipe / Constraints sheets, one formulation per waste column.
      Engine: slsqp (default, shipped reference ladder) or apopt
      (GEKKO->APOPT direct engine; gekko-optimizer branch only).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from .io_excel import build_template, read_template, write_output
from .batch import (build_batch_template, read_batch_template, solve_batch,
                    write_batch_output)

DEFAULT_TEMPLATE = "waste_vector_template.xlsx"
DEFAULT_OUTPUT = "glass_formulation_output.xlsx"


def _summary_text(res, settings) -> str:
    ev = res["evaluation"]
    wm = settings.get("waste_mass_kg", 0.0)
    lines = [
        "=== EWG3.0 glass formulation (lite CLI) ===",
        f"Optimizer success : {'PASS' if res['success'] else 'FAIL'} ({res['message']})",
        f"Waste loading     : {res['wl_physical']*100:.4f} wt% (waste oxide in glass)"
        + (f"  [raw solver objective {res['waste_loading']*100:.4f} wt% on a "
           f"sum(x)={res.get('glass_input_total', 0):.4f} basis]"
           if abs((res.get('waste_loading') or 0) - res['wl_physical'])
           > 1e-6 * max(1.0, res['wl_physical']) else ""),
        f"Upred confidence  : {settings.get('confidence', 0.90)}",
    ]
    if wm:
        gk = wm / res["waste_loading"]
        gfc_total = sum(res["gfc_raw_mass_fraction"].values()) * gk
        lines.append(f"Glass mass        : {gk:,.1f} kg (from {wm:,.0f} kg waste)")
        lines.append(f"Total GFC demand  : {gfc_total:,.1f} kg (as-fired)")
    lines.append(f"All constraints    : {'PASS' if ev.all_pass else 'FAIL'}")
    gfc = res["gfc_raw_mass_fraction"]
    if gfc:
        lines.append("GFC recipe (raw mass fraction of feed):")
        for name in sorted(gfc, key=lambda k: -gfc[k]):
            lines.append(f"  {name:<14} {gfc[name]:.6f}")
    return "\n".join(lines)


def _solve_engine(waste, settings, engine):
    conf = settings.get("confidence", 0.90)
    if engine == "apopt":
        from .ewg.solve_apopt import solve_apopt  # gekko-optimizer branch
        return solve_apopt(dict(waste), confidence=conf)
    from .ewg import formulate  # vendored full-application engine
    return formulate(dict(waste), confidence=conf)


def _run_single(waste, settings, engine, out_path) -> int:
    """One waste, classic single-workbook output (slsqp) or batch sheet (apopt)."""
    t0 = time.time()
    res = _solve_engine(waste, settings, engine)
    res["_waste"] = dict(waste)      # attribution-based recipe/sizing
    res["_confidence"] = settings.get("confidence", 0.90)
    elapsed = time.time() - t0
    if engine == "slsqp" and res.get("evaluation") is not None:
        write_output(res, waste, settings, out_path)
        print(_summary_text(res, settings))
    else:
        write_batch_output([dict(res, name="Waste 1", engine=engine,
                                 secs=elapsed)], settings, out_path)
        wl = res.get('wl_physical') or res.get('waste_loading') or 0.0
        print(f"Waste 1: {'PASS' if res.get('success') else 'FAIL'}"
              f"  wl={100.0*wl:.4f}%")
    print(f"Solve time: {elapsed:.1f} s")
    print(f"Workbook written: {os.path.abspath(out_path)}")
    return 0


def _run_batch(pairs, settings, engine, out_path) -> int:
    t0 = time.time()
    results = solve_batch(pairs, settings, engine=engine,
                          on_progress=lambda nm, r: print(
                              f"  {nm}: {'PASS' if r.get('success') else 'FAIL'}"
                              f"  wl={100.0*(r.get('wl_physical') or r.get('waste_loading') or 0.0):.4f}%"
                              f"  {r.get('secs')} s", flush=True))
    write_batch_output(results, settings, out_path)
    npass = sum(1 for r in results if r.get("success"))
    print(f"\n=== Batch complete: {npass}/{len(results)} wastes PASS "
          f"(engine={engine}, confidence {settings.get('confidence', 0.90)}) "
          f"in {time.time()-t0:.1f} s")
    for r in results:
        wl = (r.get("wl_physical") or r.get("waste_loading") or 0.0) * 100.0
        if r.get("error"):
            print(f"  {r['name']:<16} ERROR {r['error']}")
        else:
            print(f"  {r['name']:<16} {wl:10.4f} wt%   "
                  f"{'PASS' if r.get('success') else 'FAIL'}   {r['secs']} s")
    print(f"Workbook written: {os.path.abspath(out_path)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="ewg30-lite",
        description="EWG3.0 glass formulation on user-defined waste vectors "
                    "(CLI; same algorithm as the full application).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_t = sub.add_parser("template", help="write the default Excel input template")
    ap_t.add_argument("-o", "--output", default=DEFAULT_TEMPLATE)
    ap_t.add_argument("--extended", action="store_true",
                      help="write the 60-oxide extended template (all user "
                           "oxides; lanthanides lumped to RE2O3, diluents "
                           "noted per row)")
    ap_t.add_argument("--batch", type=int, default=1, metavar="N",
                      help="add N-1 extra waste columns (each populated, "
                           "labelled data column on Waste_Vector is run as "
                           "its own waste)")

    ap_r = sub.add_parser(
        "run", help="formulate the waste vector(s) in an input template")
    ap_r.add_argument("input", help="filled-in waste-vector .xlsx template")
    ap_r.add_argument(
        "-o", "--output", default=None,
        help="result .xlsx (default: <input>_formulation.xlsx for single-"
             "column inputs, <input>_batch.xlsx for multi-column inputs)")
    ap_r.add_argument(
        "--engine", default="slsqp", choices=("slsqp", "apopt"),
        help="solver engine: slsqp = reference ladder (fast, both branches); "
             "apopt = GEKKO->APOPT direct (gekko-optimizer branch only)")

    args = ap.parse_args(argv)

    if args.cmd == "template":
        if args.batch > 1:
            path = build_batch_template(args.output, n_wastes=args.batch,
                                        extended=args.extended)
        else:
            path = build_template(args.output, extended=args.extended)
        print(f"Template written: {os.path.abspath(path)}"
              + (" (60-oxide extended)" if args.extended else "")
              + (f" (batch: {args.batch} waste columns)" if args.batch > 1 else ""))
        print("Open it, edit Waste_Vector + Settings, then: "
              f"ewg30-lite run {path}")
        return 0

    in_path = args.input
    if not os.path.exists(in_path):
        print(f"ERROR: input file not found: {os.path.abspath(in_path)}",
              file=sys.stderr)
        return 2
    base = os.path.splitext(os.path.basename(in_path))[0]

    try:
        pairs, settings = read_batch_template(in_path)
    except ValueError as e:
        print(f"ERROR in input workbook: {e}", file=sys.stderr)
        return 2

    out_path = args.output or (base + ("_batch.xlsx" if len(pairs) > 1
                                       else "_formulation.xlsx"))
    if len(pairs) == 1:
        return _run_single(pairs[0][1], settings, args.engine, out_path)
    return _run_batch(pairs, settings, args.engine, out_path)


if __name__ == "__main__":
    raise SystemExit(main())
