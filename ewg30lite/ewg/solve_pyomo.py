"""Option 1: Pyomo + local IPOPT binary on the APM-parsed formulation.

Flow: the existing GEKKO builder writes the simultaneous model (m.solve with
MAX_ITER=0 forces compilation only), apm_model.ApmModel parses it, Pyomo
builds the same NLP, and the AMPL-distributed ipopt executable (installed via
`python3 -m amplpy.modules install ipopt`) solves locally.  remote stays False:
nothing leaves the machine.

Verified results only: after a solve the glass is reconstructed with the
engine's own _rows and only accepted when P.evaluate(...).all_pass.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, Optional

import numpy as np


def _ensure_ipopt() -> Optional[str]:
    binp = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        "ampl_module_ipopt", "bin", "ipopt")
    candidates = [
        os.path.join("/Library/Frameworks/Python.framework/Versions/3.14/"
                     "lib/python3.14/site-packages/ampl_module_ipopt/bin/ipopt"),
        binp,
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    import shutil
    return shutil.which("ipopt")


def _apm_from_gekko(waste: Dict[str, float], seed_x: Optional[list],
                    confidence: float, gate: str = "closed"):
    """Compile the simultaneous formulation through the GEKKO builder (one
    MAX_ITER=1 solve attempt forces model writing) and return the APM paths.
    The builder's variant selection is pinned with EWG_ONE=<gate>."""
    import ewg30lite.ewg.optimize_gekko as G

    saved = (os.environ.get("EWG_ONE"), os.environ.get("EWG_NOOBJ"),
             os.environ.get("EWG_SEEDFP"), os.environ.get("EWG_SEEDFP2"))
    os.environ["EWG_ONE"] = gate
    os.environ.pop("EWG_NOOBJ", None)
    os.environ.pop("EWG_SEEDFP", None)
    os.environ.pop("EWG_SEEDFP2", None)
    # scale the seed into the model's S_g = 1 parameterization (the builder
    # holds the GLASS (calcined) mass at 1, so a raw engine recipe sums to
    # S = sum(x @ M); without the scale IPOPT starts far infeasible on S_g)
    from ewg30lite.ewg import optimize as _O
    from ewg30lite.ewg.optimize_gekko import GFC_NAMES as _GN
    if seed_x is not None:
        try:
            import numpy as _np
            _M = _O._rows(dict(waste))
            _raw = _np.asarray(seed_x[:11], dtype=float) @ _M
            _s = float(_raw.sum())
            if _s > 1e-9:
                seed_x = [float(v) / _s for v in seed_x]
                # keep GFC caps satisfied after scaling (Cr2O3 <= 0.6 wt% on
                # the component-oxide-in-glass basis, x <= 0.006): s can be
                # < 1 and inflate capped variables above their bound, which
                # makes the seed infeasible and strands the solver's search
                seed_x = [min(v, 0.006) if nm == "Cr2O3" else v
                          for nm, v in zip(["Waste"] + list(_GN), seed_x)]
                _res = float(
                    (_np.asarray(seed_x[:11], dtype=float) @ _M).sum())
                if abs(_res - 1.0) > 1e-9:
                    seed_x = [float(v) / _res for v in seed_x]
                    seed_x = [min(v, 0.006) if nm == "Cr2O3" else v
                              for nm, v in zip(["Waste"] + list(_GN), seed_x)]
        except Exception:
            pass
    G.formulate_gekko._seed_x = seed_x
    try:
        G.formulate_gekko(dict(waste), confidence=confidence, verbose=False,
                          max_iter=1)
    finally:
        for k in ("EWG_ONE", "EWG_NOOBJ", "EWG_SEEDFP", "EWG_SEEDFP2"):
            os.environ.pop(k, None)
        if saved[0] is not None:
            os.environ["EWG_ONE"] = saved[0]
        if saved[1] is not None:
            os.environ["EWG_NOOBJ"] = saved[1]
        if saved[2] is not None:
            os.environ["EWG_SEEDFP"] = saved[2]
        if saved[3] is not None:
            os.environ["EWG_SEEDFP2"] = saved[3]
    m = G.formulate_gekko.last_m
    import glob
    apms = sorted(glob.glob(os.path.join(m.path, "gk_model*.apm")))
    if not apms:
        raise RuntimeError(f"APM compilation failed: no gk_model*.apm in {m.path}")
    apm = apms[-1]
    csv = apm[:-4] + ".csv"
    return apm, csv


def solve_apm_with_pyomo(apm_path: str, names, M, waste, confidence: float,
                         time_limit: float = 120.0, tee: bool = False):
    from ewg30lite.ewg.apm_model import ApmModel
    import pyomo.environ as pyo

    am = ApmModel()
    csv_path = os.path.join(os.path.dirname(apm_path), "gk_model0.csv")
    am.parse(apm_path, csv_path)

    mdl = pyo.ConcreteModel()
    seen_i = set()

    # variables
    for nm in am.variables:
        lb, ub = am.var_bounds.get(nm, (None, None))
        # keep initial values inside the bounds (IPOPT rejects outside-bounds inits)
        iv = am.var_inits.get(nm, 0.5 if "waste" not in nm.lower() else 0.3)
        if lb is not None and lb < -1e99:
            lb = None
        if ub is not None and ub > 1e99:
            ub = None
        if lb is not None:
            iv = max(iv, lb + 1e-6)
        if ub is not None:
            iv = min(iv, ub - 1e-6)
        mdl.add_component(nm, pyo.Var(bounds=(lb, ub), initialize=iv))

    def _smooth_max_expr(bf, i1, i2, pyo):
        a1, a2 = bf(i1), bf(i2)
        t = a1 - a2
        return 0.5 * (a1 + a2 + pyo.sqrt(t * t + 1e-36))

    # consistent intermediate initial values: evaluate the IR at the var seed
    from ewg30lite.ewg.apm_model import eval_ir, eval_model
    seed_x = {nm: am.var_inits.get(nm, 0.5 if "waste" not in nm.lower() else 0.3)
              for nm in am.variables}
    # exp(lt) overflow guard: GEKKO's ln_t proxy starts at 1e30-style junk
    for _nm in list(seed_x):
        if _nm.startswith("lt"):
            seed_x[_nm] = 0.0
    # drop absurd inits
    for _nm, _v in list(seed_x.items()):
        if isinstance(_v, float) and abs(_v) > 1e10:
            seed_x[_nm] = 0.0
    # max-object aux vars (v-variables): CSV lacks inits for them, so seed
    # each input with the evaluated tot value and the output with smooth max
    from ewg30lite.ewg.apm_model import smooth_max as _smax
    _, seed_ints = eval_model(am, seed_x)
    # lt must start at ln_t so its defining equation holds at the seed
    for _ltnm in [nm for nm in am.intermediate_map if "_ln_tclp" in nm]:
        _ltv = seed_ints.get(_ltnm)
        if _ltv is not None:
            seed_x["lt_tclp"] = _ltv
            seed_ints = {}
            _, seed_ints = eval_model(am, seed_x)
    for _y, (_i1, _i2) in getattr(am, "max_map", {}).items():
        seed_x[_i1] = seed_ints.get(_i1, 0.0)
        seed_x.setdefault(_i2, 0.0)
        seed_x[_y] = _smax(seed_x[_i1], seed_x[_i2])
        # the input var has a defining equation xin == chain, which is a
        # model equation; refresh ints once so downstream chains see it
        _, seed_ints = eval_model(am, seed_x)

    int_cache = {}

    def build(node):
        k = node[0]
        if k == "num":
            return float(node[1])
        if k == "var" and node[1] in getattr(am, "max_map", {}):
            # GEKKO max2 object -> smooth max, INLINED so that the sqrt
            # argument (i1-i2)^2+eps is always non-negative at iterates.
            i1, i2 = am.max_map[node[1]]
            return _smooth_max_expr(
                lambda n: build(("var", n)), i1, i2, pyo)
        if k == "var":
            if node[1] in am.intermediate_map:
                # intermediates are INLINED as expressions (no aux vars):
                # only the 11 GFC masses + lt are decision variables, and
                # log/sqrt arguments stay live expressions.
                if node[1] not in int_cache:
                    int_cache[node[1]] = build(am.intermediate_map[node[1]])
                return int_cache[node[1]]
            return getattr(mdl, node[1])
        if k == "+":
            return build(node[1]) + build(node[2])
        if k == "-":
            return -build(node[1])
        if k == "*":
            return build(node[1]) * build(node[2])
        if k == "/":
            return build(node[1]) / build(node[2])
        if k == "pow":
            return build(node[1]) ** build(node[2])
        if k == "log":
            return pyo.log(build(node[1]))
        if k == "log10":
            return pyo.log10(build(node[1]))
        if k == "sqrt":
            return pyo.sqrt(build(node[1]))
        if k == "exp":
            return pyo.exp(build(node[1]))
        raise ValueError(f"unknown IR node {k!r}")

    import numbers
    mdl.c = pyo.ConstraintList()
    # build equation bodies FIRST so pending_ints captures every intermediate
    # actually used, then emit defining equations, then the model equations.
    built = []
    for lhs, op, rhs in am.equations:
        le, re_ = build(lhs), build(rhs)
        both_num = (isinstance(le, numbers.Number)
                    and isinstance(re_, numbers.Number))
        if both_num:
            # trivially-true constant equations appear in the APM when GEKKO
            # collapses eliminated slacks; skip them.
            continue
        built.append((le, op, re_))
    for le, op, re_ in built:
        if op == "=":
            mdl.c.add(le == re_)
        elif op == ">=":
            mdl.c.add(le >= re_)
        else:
            mdl.c.add(le <= re_)

    obj, sense = am.objective
    mdl.obj = pyo.Objective(expr=(+1 if sense == "minimize" else -1) * build(obj),
                            sense=pyo.minimize)

    import tempfile, subprocess
    _ipopt = _ensure_ipopt()
    if _ipopt and os.environ.get("EWG_IP_DEBUG", "0") != "0":
        d = tempfile.mkdtemp(prefix="ipdb_")
        path = os.path.join(d, "model.nl")
        mdl.write(path, format="nl")
        r2 = subprocess.run([_ipopt, path], capture_output=True, text=True, timeout=240)
        print("IPOPT_STDOUT_TAIL:", r2.stdout[-4000:])
        print("IPOPT_DIR:", d)
    ipopt = _ensure_ipopt()
    if not ipopt:
        raise RuntimeError("ipopt executable not found (install via "
                           "python3 -m amplpy.modules install ipopt)")
    opt = pyo.SolverFactory("ipopt", executable=ipopt)
    if not opt.available(exception_flag=False):
        raise RuntimeError("pyomo ipopt interface unavailable")
    opt.options["max_iter"] = 3000
    from os import getenv
    _dbg = int(getenv("EWG_IP_DEBUG", "0"))
    opt.options["print_level"] = _dbg
    if _dbg > 0:
        opt.options["halt_on_ampl_error"] = "yes"
    opt.options["tol"] = 1e-11
    opt.options["constr_viol_tol"] = 1e-11
    opt.options["acceptable_tol"] = 1e-11
    opt.options["acceptable_constr_viol_tol"] = 1e-11
    try:
        res = opt.solve(mdl, load_solutions=False, tee=tee)
    except Exception as e:
        raise RuntimeError(f"ipopt solve failed: {e}")
    # load primal values into the model (works for optimal runs)
    try:
        mdl.solutions.load_from(res)
    except Exception:
        pass
    st = str(getattr(res.solver, "status", "?"))
    tc = str(getattr(res.solver, "termination_condition", ""))
    if tc not in ("optimal", "TerminationCondition.optimal", "locallyOptimal"):
        raise RuntimeError(f"ipopt status {st} ({tc})")

    lowmap = {nm.lower(): getattr(mdl, nm) for nm in am.variables}
    xv = np.array([float(pyo.value(lowmap[nm.lower()])) for nm in names])
    import numbers as _nm
    return xv, str(getattr(res.solver, "status", "?"))


def formulate_pyomo(waste: Dict[str, float], allow_v2o5=None, allow_cr2o3=True,
                    confidence: float = 0.90, ucomp=None, verbose: bool = False,
                    time_limit: float = 120.0) -> Dict[str, Any]:
    """Same signature/returns as optimize.formulate, solved locally with
    Pyomo + IPOPT."""
    from ewg30lite.ewg import optimize as O, properties as P
    from ewg30lite.ewg.optimize_gekko import GFC_NAMES, GFCS
    if ucomp is None:
        ucomp = {}
    M = O._rows(waste)
    seed = getattr(formulate_pyomo, "_seed_x", None)
    names = ["Waste"] + list(GFC_NAMES)
    # full engine gate ladder: phase 1 = V2O5 closed ("closed"); phase 2 =
    # the engine's gSO3 >= 0.7 re-solve with V2O5 open, TL gates in the same
    # four combinations the reference engine tries.
    best = None
    for gate, vopen in (("closed", False), ("closed", True),
                        ("tp", True), ("tz", True), ("both", True)):
        os.environ.pop("EWG_V2O5", None)
        os.environ.pop("EWG_PYOMO_GATE", None)
        if vopen:
            os.environ["EWG_V2O5"] = "1"
        os.environ["EWG_PYOMO_GATE"] = gate
        try:
            apm, csv = _apm_from_gekko(waste, seed, confidence, gate=gate)
            xv, status = solve_apm_with_pyomo(apm, names, M, waste, confidence,
                                              time_limit, tee=verbose)
        except Exception as e:
            if verbose:
                print(f"   gate {gate} v2o5={vopen}: {e}")
            continue
        finally:
            os.environ.pop("EWG_V2O5", None)
            os.environ.pop("EWG_PYOMO_GATE", None)
        rawv = np.array(xv[:len(M)]) @ M
        s = rawv.sum()
        s = 1.0 if abs(s) < 1e-12 else s
        g = {o: float(rawv[i] / s) for i, o in enumerate(O.FULL_OXIDES)}
        ev = P.evaluate(g, confidence=confidence)
        gfcs_used = {}
        for i, nm in enumerate(GFC_NAMES, start=1):
            y = sum(GFCS[nm].values())
            if xv[i] > 1e-9 and y > 1e-9:
                gfcs_used[nm] = float(xv[i] / y)
        # engine-canonical acceptance: P.evaluate(...) applies its own
        # check tolerances (1e-7 margins / 1e-6 for MV windows).
        _all_pass = bool(ev.all_pass)
        cand = {
            "success": bool(_all_pass),
            "engine_all_pass": bool(ev.all_pass),
            "waste_loading": float(xv[0]),
            "wl_physical": float(xv[0]),
            "x": {nm: float(xv[i]) for i, nm in enumerate(names)},
            "glass": g,
            "gfc_raw_mass_fraction": gfcs_used,
            "evaluation": ev,
            "message": (f"GEKKO->Pyomo->IPOPT (local, {status}, "
                        f"gate={gate}, v2o5={vopen})"),
            "engine": "gekko-pyomo-ipopt",
            "all_pass": bool(ev.all_pass),
        }
        if cand["success"] and (best is None
                                or cand["waste_loading"] > best["waste_loading"]):
            best = cand
        if verbose:
            print(f"   gate {gate} v2o5={vopen}: "
                  f"wl={cand['waste_loading']:.6f} pass={cand['success']}")
    if best is not None:
        return best
    return {
        "success": False,
        "message": ("GEKKO->Pyomo->IPOPT (local): no feasible solution in any "
                    "gate variant"),
        "waste_loading": 0.0, "x": {}, "glass": {},
        "gfc_raw_mass_fraction": {}, "evaluation": None, "wl_physical": 0.0,
        "engine": "gekko-pyomo-ipopt",
        "all_pass": False,
    }
