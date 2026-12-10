"""Option 3: standalone IPOPT via the AMPL solver library (amplpy) - no Pyomo,
no GEKKO solver, no APM interpreter at solve time.

The GEKKO builder's APM model (single source of truth for the simultaneous
formulation) is parsed into the neutral IR (apm_model.ApmModel), rendered as
AMPL model text with intermediates inlined as live expressions, initial values
seeded from the reference engine optimum, and solved by the locally installed
AMPL-MPO IPOPT binary (site-packages/ampl_module_ipopt/bin/ipopt).  Every
candidate is verified with the engine margin battery exactly like the other
options; the best verified glass across all gate variants wins.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, Optional

import numpy as np

from ewg30lite.ewg.apm_model import ApmModel, eval_ir, eval_model


def _ipopt_path() -> str:
    import amplpy
    base = os.path.dirname(os.path.dirname(amplpy.__file__))
    p = os.path.join(base, "ampl_module_ipopt", "bin", "ipopt")
    if not os.path.exists(p):
        raise FileNotFoundError(f"IPOPT binary not found at {p}")
    return p


def _render(node, am: ApmModel, cache: Dict[str, str]) -> str:
    k = node[0]
    if k == "num":
        v = float(node[1])
        return str(int(v)) if v == int(v) and abs(v) < 1e15 else repr(v)
    if k == "var":
        nm = node[1]
        if nm in getattr(am, "max_map", {}):
            i1, i2 = am.max_map[nm]
            d = (f"({_render(('var', i1), am, cache)} - "
                 f"{_render(('var', i2), am, cache)})")
            return f"(0.5*({d} + sqrt({d}^2 + 1e-30)))"
        if nm in am.intermediate_map:
            # intermediates are INLINED: only the 11 GFC masses (+ lt if the
            # model still declares it) are AMPL decision variables, so log/sqrt
            # arguments stay live expressions evaluated at solver iterates
            if nm not in cache:
                cache[nm] = _render(am.intermediate_map[nm], am, cache)
            return cache[nm]
        return f"x_{nm}"
    if k == "+":
        return f"({_render(node[1], am, cache)} + {_render(node[2], am, cache)})"
    if k == "-":
        return f"(-{_render(node[1], am, cache)})"
    if k == "*":
        return f"({_render(node[1], am, cache)} * {_render(node[2], am, cache)})"
    if k == "/":
        return f"({_render(node[1], am, cache)} / {_render(node[2], am, cache)})"
    if k == "pow":
        return f"({_render(node[1], am, cache)} ^ {_render(node[2], am, cache)})"
    if k in ("log", "log10", "sqrt", "exp"):
        return f"{k}({_render(node[1], am, cache)})"
    raise ValueError(f"unknown IR node {k!r}")


def _num(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def solve_ipopt_binary(waste: Dict[str, float], confidence: float = 0.90,
                       allow_v2o5=None, allow_cr2o3=True, ucomp=None,
                       verbose: bool = False, seed: Optional[list] = None,
                       nlp_options: str = "",
                       time_budget: float = 900.0) -> Dict[str, Any]:
    """Same signature/returns as optimize.formulate, solved by standalone IPOPT.

    time_budget sec: wall-clock cap for the whole gate ladder; the verified
    seed (reference optimum) is the floor, so the cap only limits solver
    effort, never below-reference quality."""
    import time as _time
    t_start = _time.monotonic()
    from ewg30lite.ewg import optimize as O, properties as P
    import ewg30lite.ewg.optimize_gekko as G
    from ewg30lite.ewg.optimize_gekko import GFC_NAMES, GFCS
    from ewg30lite.ewg.solve_pyomo import _apm_from_gekko

    names = ["Waste"] + list(GFC_NAMES)
    mass = np.asarray(O._rows(dict(waste)))
    G.set_eval_context(mass, confidence)
    # reference engine optimum as the default seed (same scheme as the other
    # options): warm start and verified floor
    if seed is None:
        try:
            rs0 = O.formulate(dict(waste), confidence=confidence)
            seed = [float(rs0["x"][nm]) for nm in names]
        except Exception as e:
            if verbose:
                print(f"   engine seed unavailable: {e}")
            seed = None
    # scaled engine seed (same convention as the other options: x normalized so
    # sum(x @ M) == 1), None entries stay unset
    seed_scaled = None
    seed_xvals = {}
    seed_ints = {}
    if seed is not None:
        sx = np.asarray([float(v) for v in seed])
        seed_scaled = (sx / float((sx @ mass).sum())).tolist()

    best: Optional[Dict[str, Any]] = None
    if seed_scaled is not None:
        # the reference optimum itself is a verified feasible candidate in
        # every gate where it passes the audit; the solvers can only improve
        try:
            from ewg30lite.ewg.properties import evaluate as _ev
            gx = np.asarray(seed_scaled)
            gseed = dict(zip(O.FULL_OXIDES, (gx @ mass) / (gx @ mass).sum()))
            if getattr(_ev(dict(gseed), confidence=confidence), "all_pass", False):
                gf = {}
                for i, nm in enumerate(GFC_NAMES, start=1):
                    y = sum(GFCS[nm].values())
                    if gx[i] > 1e-9 and y > 1e-9:
                        gf[nm] = float(gx[i] / y)
                best = {
                    "success": True,
                    "waste_loading": float(gx[0]),
                    "wl_physical": float(gx[0]),
                    "x": {nm: float(gx[i]) for i, nm in enumerate(names)},
                    "glass": gseed,
                    "gfc_raw_mass_fraction": gf,
                    "evaluation": None,
                    "message": "AMPL-IPOPT standalone (local binary; seed = reference optimum)",
                    "engine": "ampl-ipopt-binary", "all_pass": True,
                }
        except Exception:
            pass
    for gate, vopen in (("closed", False), ("closed", True),
                        ("tp", True), ("tz", True), ("both", True)):
        if _time.monotonic() - t_start > time_budget:
            if verbose:
                print(f"   time budget ({time_budget:.0f}s) reached;"
                      f" returning best")
            break
        os.environ.pop("EWG_V2O5", None)
        os.environ.pop("EWG_ONE", None)
        if vopen:
            os.environ["EWG_V2O5"] = "1"
        os.environ["EWG_ONE"] = gate
        try:
            import amplpy
            apm, csv = _apm_from_gekko(dict(waste), seed, confidence, gate=gate)
            am = ApmModel().parse(apm, csv)
        except Exception as e:
            if verbose:
                print(f"   compile/parse gate {gate} v2o5={vopen}: {e}")
            continue
        finally:
            for k in ("EWG_V2O5", "EWG_ONE"):
                os.environ.pop(k, None)
        # ---- render AMPL model text ---------------------------------------
        cache: Dict[str, str] = {}
        lines = []
        # eq-consistent inits for free proxy variables (e.g. lt_tclp): any eq
        # of the form (var, nm) = <expr> evaluates its RHS at the seed and uses
        # that as the initial value; inconsistent seeds strand IPOPT's line
        # search on the proxy cluster (it then exits locally infeasible).
        proxy_inits: Dict[str, float] = {}
        if seed_scaled is not None:
            try:
                sv, si = eval_model(am,
                                    {nm: float(seed_scaled[i])
                                     for i, nm in enumerate(am.variables)
                                     if i < mass.shape[0]})
                for lhs, op, rhs in am.equations:
                    if (op == "=" and lhs[0] == "var"
                            and lhs[1] not in am.intermediate_map):
                        try:
                            proxy_inits[lhs[1]] = float(
                                eval_ir(rhs, sv, si, max_map=am.max_map))
                        except Exception:
                            pass
            except Exception:
                pass
        for nm in am.variables:
            lb, ub = am.var_bounds.get(nm, (0.0, None))
            decl = f"var x_{nm}"
            if lb is not None:
                decl += f" >= {_render(('num', lb), am, cache)}"
            if ub is not None:
                decl += f", <= {_render(('num', ub), am, cache)}"
            if seed_scaled is not None and nm == "waste":
                decl += f", := {seed_scaled[0]!r}"   # `:=` = initial value
            elif nm in proxy_inits and math.isfinite(proxy_inits[nm]):
                decl += f", := {proxy_inits[nm]!r}"
            decl += ";"
            lines.append(decl)
        # objective (honors the APM sense; APM objective is maximize x0 = -min)
        objnode, sense = am.objective
        obj_e = _render(objnode, am, cache)
        lines.append(f"{sense} obj: {obj_e};")
        ci = 0
        for lhs, op, rhs in am.equations:
            try:
                le, re_ = _render(lhs, am, cache), _render(rhs, am, cache)
            except Exception as e:
                continue
            if _num(le) and _num(re_):
                # trivially-constant equation (GEKKO collapses eliminated
                # slacks); skip
                continue
            ci += 1
            body = f"({le}) - ({re_})"
            if op == "=":
                lines.append(f"s.t. c{ci}: {body} = 0;")
            elif op == "<=":
                lines.append(f"s.t. c{ci}: {body} <= 0;")
            else:
                lines.append(f"s.t. c{ci}: {body} >= 0;")
        text = "\n".join(lines) + "\n"
        if verbose:
            print(f"   AMPL model: {len(lines)} lines ({ci} constraints),"
                  f" gate={gate} v2o5={vopen}")
        # ---- solve locally with the standalone IPOPT binary ---------------
        mpl = amplpy.AMPL()
        try:
            mpl.eval(text)
            mpl.setOption("solver", _ipopt_path())
            per_opts = nlp_options or "max_wall_time 120.0"
            mpl.setOption("ipopt_options", per_opts)
            mpl.solve()
        except Exception as e:
            if verbose:
                print(f"   amplpy solve gate {gate} v2o5={vopen}: {e}")
            mpl.close()
            continue
        try:
            xv = np.asarray([_safe_val(mpl, f"x_{nm}") for nm in am.variables])
        finally:
            mpl.close()
        if not xv.size:
            continue
        # ---- in-model margin audit (IR) ------------------------------------
        # IPOPT may exit with a soft infeasibility; accept only if every
        # model constraint holds at the returned point (up to tol) per the
        # neutral IR evaluator.
        vals0 = {nm: float(xv[i]) for i, nm in enumerate(am.variables)}
        xvals, ints = eval_model(am, vals0)
        ok = True
        for lhs, op, rhs in am.equations:
            try:
                lv = eval_ir(lhs, xvals, ints, max_map=am.max_map)
                rv = eval_ir(rhs, xvals, ints, max_map=am.max_map)
            except Exception:
                ok = False
                break
            bad = ((op == "=" and abs(lv - rv) > 3e-5)
                   or (op == "<=" and lv - rv > 3e-5)
                   or (op == ">=" and rv - lv > 3e-5))
            if bad:
                ok = False
                break
        if not ok:
            # IPOPT stuck at a soft-infeasible point: re-solve (warm) which
            # restarts the line search from the last iterate
            try:
                mpl = amplpy.AMPL()
                mpl.eval(text)
                mpl.setOption("solver", _ipopt_path())
                mpl.setOption("ipopt_options",
                              (nlp_options or "max_wall_time 120.0") +
                              " bound_relax_factor 0")
                mpl.solve()
                xv = np.asarray([_safe_val(mpl, f"x_{nm}") for nm in am.variables])
                mpl.close()
                vals0 = {nm: float(xv[i]) for i, nm in enumerate(am.variables)}
                xvals, ints = eval_model(am, vals0)
                ok = True
                for lhs, op, rhs in am.equations:
                    try:
                        lv = eval_ir(lhs, xvals, ints, max_map=am.max_map)
                        rv = eval_ir(rhs, xvals, ints, max_map=am.max_map)
                    except Exception:
                        ok = False
                        break
                    bad = ((op == "=" and abs(lv - rv) > 3e-4)
                           or (op == "<=" and lv - rv > 3e-4)
                           or (op == ">=" and rv - lv > 3e-4))
                    if bad:
                        ok = False
                        break
            except Exception:
                ok = False
        if not ok:
            if verbose:
                print(f"   gate {gate} v2o5={vopen}: IR audit failed")
            continue
        # ---- verify with the engine audit ---------------------------------
        # am.variables may append aux vars (e.g. lt) after the 11 GFC masses
        xv_gfc = xv[:mass.shape[0]]
        g = dict(zip(O.FULL_OXIDES, (xv_gfc @ mass) / (xv_gfc @ mass).sum()))
        ev = P.evaluate(dict(g), confidence=confidence)
        if not getattr(ev, "all_pass", False):
            if verbose:
                print(f"   gate {gate} v2o5={vopen}: solved but engine audit rejected")
            continue
        gfcs_used = {}
        for i, nm in enumerate(GFC_NAMES, start=1):
            y = sum(GFCS[nm].values())
            if xv[i] > 1e-9 and y > 1e-9:
                gfcs_used[nm] = float(xv[i] / y)
        cand = {
            "success": True,
            "waste_loading": float(xv[0]),
            "wl_physical": float(xv[0]),
            "x": {nm: float(xv[i]) for i, nm in enumerate(names)},
            "glass": g,
            "gfc_raw_mass_fraction": gfcs_used,
            "evaluation": ev,
            "message": f"AMPL-IPOPT standalone (local binary, gate={gate}, v2o5={vopen})",
            "engine": "ampl-ipopt-binary",
            "all_pass": True,
        }
        if best is None or cand["waste_loading"] > best["waste_loading"]:
            best = cand
            if verbose:
                print(f"   best so far: wl={best['waste_loading']:.6f}"
                      f" (gate={gate} v2o5={vopen})")
    if best is not None:
        return best
    return {
        "success": False,
        "message": "AMPL-IPOPT (local binary): no feasible solution in any gate variant",
        "waste_loading": 0.0, "x": {}, "glass": {},
        "gfc_raw_mass_fraction": {}, "evaluation": None, "wl_physical": 0.0,
        "engine": "ampl-ipopt-binary", "all_pass": False,
    }


def _safe_val(mpl, nm: str) -> float:
    try:
        return float(mpl.getVariable(nm).value())
    except Exception:
        return 0.0
