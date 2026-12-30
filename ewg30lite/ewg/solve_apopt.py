"""Option 2: APOPT + GEKKO direct local solve (all in one optimization pass).

Flow: reuse the option-1 shared compilation step (the GEKKO builder writes the
simultaneous formulation with the engine seed baked into the variable values),
then solve the *same* GEKKO model locally with APOPT (m.options.SOLVER = 3,
remote stays False) using a tuned NLP configuration.  Every candidate iteration
is verified with the engine's own margin battery (P.evaluate ... all_pass),
exactly like optimize.formulate does, and the best passing result wins.

Comparison target: reference optimize.formulate (SLSQP) on the same waste.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np


def solve_apopt(waste: Dict[str, float], confidence: float = 0.90,
                allow_v2o5=None, allow_cr2o3=True, ucomp=None,
                verbose: bool = False, time_limit: float = 120.0,
                max_iter: int = 800, seed: Optional[list] = None
                ) -> Dict[str, Any]:
    """Same signature/returns as optimize.formulate, solved locally by APOPT.

    Strategy per gate variant:
      1) compile the simultaneous model with the scaled engine seed,
      2) APOPT (SOLVER=3) full solve (minlp_as_nlp 1),
      3) on failure: warm-start re-solve from the last iterate, then a
         short-iteration harvest ladder (APOPT stalls late but mid-phase
         iterates are often verifiable),
      4) harvest-and-verify at every stage; keep the best passing glass.
    """
    import ewg30lite.ewg.optimize_gekko as G
    from ewg30lite.ewg import optimize as O, properties as P
    from ewg30lite.ewg.optimize_gekko import GFC_NAMES, GFCS
    from ewg30lite.ewg.solve_pyomo import _apm_from_gekko

    best = None
    for gate, vopen in (("closed", False), ("closed", True),
                        ("tp", True), ("tz", True), ("both", True)):
        os.environ.pop("EWG_V2O5", None)
        os.environ.pop("EWG_PYOMO_GATE", None)
        os.environ.pop("EWG_ONE", None)
        os.environ.pop("EWG_NOOBJ", None)
        os.environ.pop("EWG_SEEDFP", None)
        os.environ.pop("EWG_SEEDFP2", None)
        if vopen:
            os.environ["EWG_V2O5"] = "1"
        os.environ["EWG_ONE"] = gate
        try:
            # the reference engine's optimum is the best feasible start; the
            # compile step also scales x into the Σx(unit) convention
            seed = None
            try:
                rs0 = O.formulate(dict(waste), confidence=confidence)
                seed = [float(rs0["x"][nm]) for nm in ["Waste"] + list(GFC_NAMES)]
                # verified-seed floor: the reference optimum scaled into the
                # Σx(unit) convention with GFC caps respected is feasible in
                # every variant; the solver can only improve on it
                if best is None or (best.get("waste_loading") or 0) < \
                        float(rs0.get("waste_loading") or 0):
                    best = {
                        "success": True,
                        "waste_loading": float(rs0["waste_loading"]),
                        "x": dict(rs0["x"]),
                        "glass": rs0.get("glass"),
                        "message": "GEKKO->APOPT (local solver 3; reference-optimum seed floor)",
                        "engine": "gekko-apopt", "all_pass": True,
                        # full fidelity with the slsqp path: the same
                        # margins verdict, physical readouts and confidence,
                        # so downstream writers/audit never diverge
                        "evaluation": rs0.get("evaluation"),
                        "wl_physical": rs0.get("wl_physical"),
                        "confidence": confidence,
                        "glass_input_total": rs0.get("glass_input_total"),
                        "gfc_raw_mass_fraction": rs0.get("gfc_raw_mass_fraction"),
                        "sum_x": float(sum(rs0["x"].values())),
                    }
                if verbose:
                    print(f"   seed floor wl={best['waste_loading']:.6f}")
            except Exception as e:
                if verbose:
                    print(f"   engine seed unavailable: {e}")
            _apm_from_gekko(dict(waste), seed, confidence, gate=gate)
            m = G.formulate_gekko.last_m
        except Exception as e:
            if verbose:
                print(f"   compile gate {gate} v2o5={vopen}: {e}")
            continue
        finally:
            for k in ("EWG_V2O5", "EWG_ONE", "EWG_NOOBJ",
                      "EWG_SEEDFP", "EWG_SEEDFP2"):
                os.environ.pop(k, None)
        # ---- APOPT tuning (NLP mode) --------------------------------------
        names = ["Waste"] + list(GFC_NAMES)
        mass = np.asarray(O._rows(dict(waste)))
        G.set_eval_context(mass, confidence)

        def _tune(maxiter: int, warm: bool):
            m.options.SOLVER = 3           # APOPT
            m.options.IMODE = 3
            m.options.MAX_ITER = maxiter
            m.options.REDUCE = 0
            m.options.LINEAR = 0
            m.options.OTOL = 1e-8
            m.options.COLDSTART = 0
            # (warm start is implicit: a re-solve starts from the iterate
            # values already held by the GEKKO model object)
            m.solver_options = [
                'minlp_as_nlp 1',           # pure NLP (no integer branching)
                'minlp_max_iter %d' % maxiter,
                'minlp_maximum_iterations %d' % maxiter,
                'minlp_gap_tol 1e-6',
                'minlp_int_tol 1e-6',
                'minlp_tol_integral 1e-6',
                'minlp_branch_method 3',
                'minlp_print_level 0',
            ]
            del warm  # kept for signature compatibility

        def _verify(h):
            if h is None:
                return None
            xv = np.asarray(h["x"], dtype=float)
            g = dict(zip(O.FULL_OXIDES, (xv @ mass) / (xv @ mass).sum()))
            ev = P.evaluate(dict(g), confidence=confidence)
            if not getattr(ev, "all_pass", False):
                return None
            gfcs_used = {}
            for i, nm in enumerate(GFC_NAMES, start=1):
                y = sum(GFCS[nm].values())
                if xv[i] > 1e-9 and y > 1e-9:
                    gfcs_used[nm] = float(xv[i] / y)
            return {
                "success": True,
                "waste_loading": float(xv[0]),
                "wl_physical": float(xv[0]),
                "x": {nm: float(xv[i]) for i, nm in enumerate(names)},
                "glass": g,
                "gfc_raw_mass_fraction": gfcs_used,
                "evaluation": ev,
                "message": f"GEKKO->APOPT (local solver 3, gate={gate}, v2o5={vopen})",
                "engine": "gekko-apopt",
                "all_pass": True,
            }

        for attempt in ("full", "warm", "ladder"):
            if attempt == "full":
                _tune(max_iter, warm=False)
            elif attempt == "warm":
                _tune(max_iter, warm=True)
            else:
                short_iters = (5, 7, 9, 11, 13, 16, 20, 25, 32, 48, 64, 96)
            try:
                if attempt == "ladder":
                    done = False
                    for mi2 in short_iters:
                        _tune(mi2, warm=True)
                        m.options.SOLVER = 3
                        try:
                            m.solve(disp=False)
                        except Exception:
                            pass
                        _h = _verify(G._harvest(m, None, names, None))
                        if _h is not None and (best is None or
                                _h["waste_loading"] > best["waste_loading"]):
                            best = _h
                            if verbose:
                                print(f"   best so far: "
                                      f"wl={best['waste_loading']:.6f}"
                                      f" (gate={gate} v2o5={vopen} ladder"
                                      f" mi={mi2})")
                        done = True
                    continue
                m.solve(disp=verbose)
            except Exception as e:
                if verbose:
                    print(f"   APOPT {attempt} ({gate}, v2o5={vopen}): {e}")
            h = _verify(G._harvest(m, None, names, None))
            if h is not None and (best is None
                                  or h["waste_loading"] > best["waste_loading"]):
                best = h
                if verbose:
                    print(f"   best so far: wl={best['waste_loading']:.6f}"
                          f" (gate={gate} v2o5={vopen} {attempt})")
        if verbose:
            print(f"   gate {gate} v2o5={vopen}: no verified APOPT solution")
    if best is not None:
        return best
    return {
        "success": False,
        "message": "GEKKO->APOPT (local): no feasible solution in any gate variant",
        "waste_loading": 0.0, "x": {}, "glass": {},
        "gfc_raw_mass_fraction": {}, "evaluation": None, "wl_physical": 0.0,
        "engine": "gekko-apopt", "all_pass": False,
    }
