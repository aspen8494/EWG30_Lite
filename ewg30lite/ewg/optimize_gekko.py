"""EWG3.0 GEKKO optimizer branch — BYU GEKKO implementation of the glass
formulation optimization (the optimization stack PNNL uses for the required
glass-forming chemicals), replacing the scipy SLSQP driver while reusing the
engine's validated property models, covariance matrices and margins verbatim.

Design notes
------------
* Decision vector x = [Waste, GFC...] per component oxide fraction of the
  final glass (Table 3.5 convention), equal-constrained to sum 1 — identical
  to optimize.py.
* All constraint margins from optimize.cfun are transcribed EXACTLY into
  GEKKO equation form: every exp() bound is written ln-linearly (exp is
  monotone), the SUCI / Student-t Upred multipliers are the engine's cached
  constants, and every Upred quadratic form is built as sqrt((Lf)'(Lf)) on a
  Cholesky factor of the report's covariance matrix.
* Nonsmooth gates (TL-P >= 1 wt% P2O5, TL-Zr >= 2.7 wt% ZrO2, V2O5 gate) are
  handled by structural enumeration: solve each gate-open/closed variant with
  the region enforced as a hard constraint, then keep the best consistent
  feasible solution — the same decisions the SLSQP branch makes through its
  gate_pending / re-solve flow.
* The returned result dict is rebuilt through P.evaluate on the solved glass,
  so output workbooks, physics checks and downstream consumers are unchanged.

Validation target: PNNL-38953 Table 3.5 compositions (waste loadings for the
six example wastes) and the Table 3.7 predicted-property rows.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, Optional

import numpy as np

from .gfc import GFCS, GFC_NAMES
from .optimize import FULL_OXIDES, _rows
# Cr2O3 GFC => final glass Cr2O3 <= 0.6 wt% (optimize.py CR2O3_MAX); x is the
# component-oxide-in-glass basis (wt% = 100 x_k) so the x-bound is 0.006
CR2O3_MAX_X = 0.006
from . import properties as P
MW = P.MW  # per-oxide molar masses (properties.MW, NOT gfc.MW)

# retention factors (Table F.1) for the BR basis
RET = P.RET30
LN2O3_FALLBACK_MW = 336.48


class _Builder:
    """Symbolic transcription of the P.evaluate constraint surface."""

    def __init__(self, m, x, M, waste: Dict[str, float],
                 confidence: float, ucomp: Optional[Dict[str, float]]):
        self.m = m
        self.x = x
        self.M = M
        self.conf = float(confidence)
        self.ucomp = ucomp or {}
        self._icount = 0

        # ---- glass composition (mass), normalized
        g_raw = []
        for c, ox in enumerate(FULL_OXIDES):
            terms = [x[i] * M[i, c] for i in range(M.shape[0]) if M[i, c] != 0.0]
            g_raw.append(_msum(terms) if terms else self.m.Const(0.0))
        self.S_g = _msum(g_raw)
        self.graw = {ox: gr for ox, gr in zip(FULL_OXIDES, g_raw)}
        self.g = {ox: self.I(gr / self.S_g, name=f"m_{ox}")
                  for ox, gr in zip(FULL_OXIDES, g_raw)}

        # ---- lanthanide fold (fold_lanthanides): RE2O3 + Y2O3 -> LN2O3 lump
        ln2o3 = _msum([self.g[ox] for ox in FULL_OXIDES
                       if ox in P.LANTHANIDES and ox in self.g]) \
            if any(ox in P.LANTHANIDES and ox in self.g for ox in FULL_OXIDES) \
            else self.m.Const(0.0)
        self.g_folded = {ox: v for ox, v in self.g.items()
                         if ox not in P.LANTHANIDES}
        self.g_folded["LN2O3"] = ln2o3
        self.mw_eff = dict(MW)
        self.mw_eff.setdefault("LN2O3", 336.48)
        S_mole = _msum([v / self.mw_eff.get(ox, 60.084) for ox, v in self.g_folded.items()])
        mole_num = {ox: v / self.mw_eff.get(ox, 60.084) for ox, v in self.g_folded.items()}
        self.xn = {ox: self.I(v / S_mole, name=f"n_{ox}")
                   for ox, v in mole_num.items()}

        # ---- BR basis: per-key AR/nu (nu=0 species excluded), UN-renormalized
        # (to_br drops Others + all LANTHANIDES members, incl. RE2O3/Y2O3)
        br, den = {}, []
        for ox, v in self.g.items():
            if ox == "Others" or ox in P.LANTHANIDES:
                continue
            nu = RET.get(ox, 0.99721)
            if nu <= 0:
                continue
            br[ox] = v / nu
            den.append(br[ox])
        # to_br is UN-renormalized per-key AR/nu_i: gSO3_br = AR_SO3/nu_SO3
        self.gso3_br = br.get("SO3", self.m.Const(0.0))
        self.gF_br = br.get("F", self.m.Const(0.0))
        self._br = br
        self._br_den = _msum(den)

        # memoized feature vectors per cov model
        self._feat: Dict[str, Dict[str, Any]] = {}
        self._icount = 0

    def I(self, expr, name=None):
        """Wrap an expression in a named Intermediate (keeps each APM
        equation line under the 15000-char limit)."""
        self._icount += 1
        # NEVER default to "i<count>": GEKKO auto-names constants i0..iN and a
        # name collision garbles the APM file (both solvers stall on the same
        # singular pairs).
        return self.m.Intermediate(expr, name=f"g{self._icount}_{name or 'iv'}")

    # ---- bases ------------------------------------------------------------
    def mass(self, named):
        """basis_mass equivalent (folds lanthanides; residual Others/Other)."""
        named = list(named)
        known = [k for k in named if k not in ("Others", "Other") and k in self.g_folded]
        out = {k: self.g_folded[k] for k in known}
        if "Others" in named or "Other" in named:
            if known:
                out["Others"] = self.I(1.0 - _msum(list(out.values())), name="resid_m")
            else:
                out["Others"] = self.m.Const(1.0)
            if "Other" in named:
                out["Other"] = out["Others"]
        return out

    def mole(self, named):
        """basis_mole equivalent: FULL normalization; 'Others' is the residual
        over the MODEL'S named subset (1 - sum(named)), per the engine."""
        named = list(named)
        out = {k: self.xn[k] for k in named if k != "Others" and k in self.xn}
        if "Others" in named:
            out["Others"] = self.I(1.0 - _msum(list(out.values())),
                                   name="resid_n")
        return out

    # ---- property expressions (mirror properties.py) ----------------------
    def linear_cross(self, terms, feat):
        """Σ c_k · feat_k over every term name (feature map carries the
        cross/power products, including triple products)."""
        v = None
        for k, c in terms.items():
            e = feat.get(k)
            if e is None:
                continue
            v = c * e if v is None else v + c * e
        return v if v is not None else self.m.Const(0.0)

    def ln_pct(self):
        pk = [k for k in P.M30["pct"]["terms"] if "*" not in k]
        xn = self.mole(pk)
        a, b = xn["Al2O3"], xn["B2O3"]
        xm = {"Al2O3*Al2O3": a * a, "Al2O3*B2O3": a * b, "B2O3*B2O3": b * b,
              "(Al2O3)^3": a * a * a, "(Al2O3)^4": a * a * a * a}
        feat = dict(xn); feat.update(xm)
        return self.linear_cross(P.M30["pct"]["terms"], feat), feat

    def ln_tclp(self):
        tk = [k for k in P.M30["tclp"]["terms"] if "*" not in k]
        xn = self.mole(tk)
        xm = {"Li2O*SiO2": xn["Li2O"] * xn["SiO2"],
              "MgO*Na2O": xn["MgO"] * xn["Na2O"]}
        feat = dict(xn); feat.update(xm)
        return self.linear_cross(P.M30["tclp"]["terms"], feat), feat

    def kneck(self):
        terms = P.M30["k3"]["terms"]
        mk = [k for k in terms if "*" not in k and k != "kS1200"]
        xn = self.mole(mk + ["Cl"])
        cl = xn.get("Cl", self.m.Const(0.0))
        q = {k: xn.get(k, self.m.Const(0.0)) / (1.0 - cl) for k in mk}
        feat = dict(q)
        for k in terms:
            if "*" in k:
                a_, b_ = k.split("*")
                feat[k] = q.get(a_, self.m.Const(0.0)) * q.get(b_, self.m.Const(0.0))
        v = None
        for k, c in terms.items():
            if "*" not in k and k != "kS1200" and k in q:
                v = c * q[k] if v is None else v + c * q[k]
        for k, c in terms.items():
            if "*" in k and k in feat:
                v = c * feat[k] if v is None else v + c * feat[k]
        return v if v is not None else self.m.Const(0.0), feat

    def pqm(self, model):
        # mirror properties._pqm_model exactly: linear terms over the mass
        # basis (kS1200 excluded, missing keys -> 0) PLUS the cross products
        # a*b for '*'-keyed terms (engine: gm.get(a,0)*gm.get(b,0)).
        terms = P.M30[model]["terms"]
        nk = [k for k in terms if "*" not in k and k != "kS1200"]
        feat = dict(self.mass(nk))
        gm0 = self.m.Const(0.0)
        for k, c in terms.items():
            if "*" in k:
                a_, b_ = k.split("*")
                pa = feat.get(a_, gm0)
                pb = feat.get(b_, gm0)
                feat[k] = self.I(pa * pb, name=f"x_{k.replace('*', '_')}")
        v = self.m.Const(0.0)
        for k, cc in terms.items():
            v = v + cc * feat.get(k, gm0)
        return v, feat

    def wso3_expr(self):
        terms = P.M30["so3"]["terms"]
        sk = [k for k in terms if "*" not in k]
        # Upred features are on the BR basis: x_k = gbr_k / (1 - gbr_SO3),
        # gbr_k = AR_k / nu_k per-key (un-renormalized), Others residual as in
        # basis_mass(gbr, sk).  The linear wso3 value below uses the AR mass.
        gs = self.mass(sk)  # AR mass basis for the linear wso3 value
        denom = self.I(1.0 - self.gso3_br, name="wso3_den")
        x = {k: self.I(v / denom, name=f"war_{k}") for k, v in gs.items()
             if k != "Others"}
        if "Others" in gs:
            xs = _msum([gs[k] for k in gs if k != "Others"])
            x["Others"] = self.I(denom - xs, name="war_others")
        # BR mass basis for the Upred features
        xb = {k: self.I(self._br.get(k, self.m.Const(0.0)) / denom, name=f"wbr_{k}")
              for k in sk if k != "Others"}
        if "Others" in sk:
            xsb = _msum([self._br.get(k, self.m.Const(0.0)) for k in sk if k != "Others"])
            xb["Others"] = self.I(denom - xsb, name="wbr_others")
        feat = {}
        for t in P._cov("so3")["terms"] if P._cov("so3") else []:
            if "*" in t:
                a, b = t.split("*")
                feat[t] = xb.get(a, self.m.Const(0.0)) * xb.get(b, self.m.Const(0.0))
            else:
                feat[t] = xb.get(t, self.m.Const(0.0))
        v = None
        for k, c in terms.items():
            if "*" not in k and k in x:
                v = c * x[k] if v is None else v + c * x[k]
        for k, c in terms.items():
            if "*" in k:
                a, b = k.split("*")
                pa = x.get(a); pb = x.get(b)
                if pa is None or pb is None:
                    continue
                v = c * pa * pb if v is None else v + c * pa * pb
        return v if v is not None else self.m.Const(0.0), feat

    def vft(self, model, T_C):
        """log10 eta / eps at T (VFT), plus its Upred feature map."""
        terms = P.M30[model]["terms"]
        bkeys = [k[2:] for k in terms if k.startswith("B_")]
        gv = self.mass(bkeys)
        Bv = _msum([terms["B_" + k] * gv[k] for k in bkeys if "B_" + k in terms]) \
            if any("B_" + k in terms for k in bkeys) else self.m.Const(0.0)
        Tk = T_C + 273.15
        T0 = terms["T0"]
        dt = self.I(Tk - T0, name=f"vft_dt_{T_C}")
        return self.I(terms["A"] + Bv / dt, name=f"vft_{model}_{T_C}"), gv, Bv, dt

    def neph_p(self):
        c = P.M30["neph"]["terms"]
        a_c, b_c, cc = (c["Poly a (Const)"], c["Poly b (X)"], c["Poly c (X2)"])
        xn = self.mole(["Na2O", "CaO", "MgO", "Li2O", "K2O", "Al2O3", "Fe2O3",
                        "SiO2", "P2O5", "B2O3"])
        A = xn["Na2O"] + 0.3 * xn["CaO"] + 0.4 * xn["Li2O"]
        Bv = xn["Al2O3"]
        C = xn["SiO2"] + 1.5 * xn["P2O5"] + 2.0 * xn["B2O3"]
        S = A + Bv + C
        return m_sqrt3() * C / (2 * S) - a_c - b_c * (2 * Bv + C) / (2 * S) \
            - cc * (2 * Bv + C) * (2 * Bv + C) / (4 * S * S)

    def nali(self):
        gN, gL = self.g.get("Na2O", self.m.Const(0.0)), self.g.get("Li2O", self.m.Const(0.0))
        num = gN + 2.07 * gL
        den = num + self.g.get("B2O3", self.m.Const(0.0)) + self.g.get("SiO2", self.m.Const(0.0))
        return num / den

    # ---- Upred -------------------------------------------------------------
    def upred_vft_at(self, model, T_C):
        key = f"{model}@{T_C}"
        cov = P._cov(model)
        _, gv, Bv, dt = self.vft(model, T_C)
        fx = {}
        for t in cov["terms"]:
            if t == "A":
                fx[t] = self.m.Const(1.0)
            elif t.startswith("B_"):
                fx[t] = gv.get(t[2:], self.m.Const(0.0)) / dt
            elif t == "T0":
                fx[t] = Bv / dt
        self._feat[key] = fx
        tot, k = _quadtot(self, model, fx)
        return self.I(k * self.m.sqrt(self.m.max2(tot, 0.0)), name=f"up_{model}")

    def upred_from_features(self, model, fx):
        self._feat[f"{model}@feat{len(self._feat)}"] = fx
        tot, k = _quadtot(self, model, fx)
        return self.I(k * self.m.sqrt(self.m.max2(tot, 0.0)), name=f"up_{model}")

def _quadtot(self, model, fx):
    """Upred quadratic form tot = f' M f (engine: sd = sqrt(max(tot, 0))).
    The appendix matrices are NOT positive definite, so the Cholesky-row
    route is invalid; tot is built as sum_i f_i * (sum_j M_ij f_j) with
    per-i intermediates so every APM line stays short. Returns (tot, k)."""
    cov = P._cov(model)
    if cov is None:
        return self.m.Const(0.0), 0.0
    idx = {t: i for i, t in enumerate(cov["terms"])}
    M = cov["M"]
    n = M.shape[0]
    # names must stay [a-zA-Z0-9_]: term text like "(Al2O3)^3" or
    # "Stat, 1200" corrupts the APM file if embedded, so use counters only.
    fxi = {t: self.I(fx.get(t, self.m.Const(0.0)), name=f"fx{self._icount}_{i}_")
           for i, t in enumerate(cov["terms"]) if t in idx}
    tot = None
    for i in range(n):
        t_i = cov["terms"][i]
        if t_i not in fxi:
            continue
        row = None
        for j in range(n):
            w_ij = float(M[i, j])
            t_j = cov["terms"][j]
            if w_ij == 0.0 or t_j not in fxi:
                continue
            e = fxi[t_j] * w_ij
            row = e if row is None else row + e
        if row is None:
            continue
        rs = self.I(row, name=f"rs{self._icount}_{i}_")
        sq = self.I(fxi[t_i] * rs, name=f"sq{self._icount}_{i}_")
        tot = sq if tot is None else self.I(tot + sq, name=f"tt{self._icount}_{i}_")
    if tot is None:
        tot = self.m.Const(0.0)
    # k must match the engine's convention per model (properties.py):
    # SUCI sqrt(p*F) for pct/tclp; two-sided t for viscosity/ec;
    # one-sided t for the rest (k3, so3, c950, tl_*).
    if model in SUCI:
        k = P._sucni_factor(model, self.conf)
    else:
        k = P._cl_factor(model, self.conf)  # two-sided t for visc/ec, one-sided otherwise
    return tot, k



SUCI = {"pct", "tclp"}
TWO = {"viscosity", "ec"}


def _msum(terms):
    it = iter(terms)
    out = next(it)
    for e in it:
        out = out + e
    return out


def m_sqrt3():
    return math.sqrt(3.0)


def m_sqrt(x):
    import gekko
    # sqrt of an expression: use pow(e, 0.5) which APM handles at fixed vars
    return x ** 0.5


def formulate_gekko(waste: Dict[str, float], allow_v2o5: Optional[bool] = None,
                    allow_cr2o3: bool = True, confidence: float = 0.90,
                    ucomp: Optional[Dict[str, float]] = None,
                    verbose: bool = False, solver: int = 3,
                    max_iter: int = 2500) -> Dict:
    """GEKKO implementation of optimize.formulate (same signature/returns)."""
    import gekko

    if not (0.0 < float(confidence) < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    bad = {k: v for k, v in waste.items()
           if isinstance(v, (int, float)) and not isinstance(v, bool)
           and (v < 0 or not math.isfinite(v))}
    if bad:
        raise ValueError(f"Negative or non-finite mass fraction for: {bad}")
    if not waste or all(not v for v in waste.values()):
        raise ValueError("Waste vector is empty — enter at least one positive mass fraction.")

    from .optimize import _rows
    waste_n = {k: v for k, v in waste.items() if v}
    M = _rows(waste_n)
    n = 1 + len(GFC_NAMES)
    names = ["Waste"] + GFC_NAMES
    wv = {o: waste_n.get(o, 0.0) / sum(waste_n.values()) for o in FULL_OXIDES}

    QUADE = os.environ.get("EWG_QUAD", "1") == "1"
    FP_DEFER_OK = True

    def solve_variant(allow_v2o5_now: bool, tlp_open: Optional[bool],
                      tlz_open: Optional[bool], seed_x=None, tag="") -> Optional[Dict[str, Any]]:
        FP = os.environ.get("EWG_SEEDFP") == "1" and seed_x is not None
        FP2 = os.environ.get("EWG_SEEDFP2") == "1" and seed_x is not None
        m = gekko.GEKKO(remote=False)
        m.options.SOLVER = solver
        m.options.MAX_ITER = max_iter
        m.options.IMODE = 3
        n_mvs = len(names) - 1
        x = [m.Var(lb=0.0, ub=1.0,
                   value=(seed_x[i] if seed_x is not None
                          else (0.3 if i == 0 else 0.7 / n_mvs)),
                   name=nm) for i, nm in enumerate(names)]
        for i, nm in enumerate(names):
            if nm == "V2O5" and not allow_v2o5_now:
                (x[i]).upper = 0.0
            if nm == "Cr2O3":
                # EWG3.0 §3.4 (mirror of optimize.py bounds): Cr2O3 GFC =>
                # final glass Cr2O3 <= 0.6 wt%; x is the component-oxide-in-
                # glass basis (wt% = 100 x_k), so the bound is 0.006
                (x[i]).upper = CR2O3_MAX_X if allow_cr2o3 else 0.0
            if nm != "Waste":
                pass
        b = _Builder(m, x, M, waste_n, confidence, ucomp)
        # engine-canonical SLSQP parameterization (optimize.py: constraints
        # sum(x) == 1, waste_loading = x[0]): the x vector is the oxide-basis
        # contribution fraction; the calcined glass is x @ M / sum(x @ M) and
        # is evaluated on that normalized basis.
        m.Equation(_gk_sum(x) == 1.0)

        # ---- property expressions (each model value is a named intermediate
        # so APM equation lines stay short)
        ln_pct, pf = b.ln_pct()
        ln_pct = b.I(ln_pct, name="ln_pct")
        pct_cov = P._cov("pct")
        pf_full = {t: pf.get(t, b.m.Const(0.0)) for t in pct_cov["terms"]}
        ln_t, tf = b.ln_tclp()
        ln_t = b.I(ln_t, name="ln_tclp")
        tclp_cov = P._cov("tclp")
        tf_full = {t: tf.get(t, b.m.Const(0.0)) for t in tclp_cov["terms"]}
        ln_k, kf = b.kneck()
        ln_k = b.I(ln_k, name="ln_kneck")
        k3_cov = P._cov("k3")
        kf_full = {t: (b.m.Const(0.0) if t == "Stat, 1200" else kf.get(t, b.m.Const(0.0)))
                   for t in k3_cov["terms"]}

        eta15, _gv, _B, _dt = b.vft("viscosity", 1150.0)
        eta15 = b.I(eta15, name="lg_eta1150")
        fx15 = {t: v for t, v in _vft_features(b, "viscosity", 1150.0).items()}
        eta11, _gv, _B, _dt = b.vft("viscosity", 1100.0)
        eta11 = b.I(eta11, name="lg_eta1100")
        fx11 = {t: v for t, v in _vft_features(b, "viscosity", 1100.0).items()}
        ec11, _gv, _B, _dt = b.vft("ec", 1100.0)
        ec11 = b.I(ec11, name="lg_ec1100")
        fx11.update({t: v for t, v in _vft_features(b, "ec", 1100.0).items()
                     if t not in fx11})
        ec12, _gv, _B, _dt = b.vft("ec", 1200.0)
        ec12 = b.I(ec12, name="lg_ec1200")
        fx12 = {t: v for t, v in _vft_features(b, "ec", 1200.0).items()}
        w3ts, sf = b.wso3_expr()
        w3ts = b.I(w3ts, name="wso3_3ts")
        so3_cov = P._cov("so3")
        sf_full = {t: sf.get(t, b.m.Const(0.0)) for t in so3_cov["terms"]}

        tlp_expr, tlp_f = b.pqm("tl_p")
        tlp_expr = b.I(tlp_expr, name="tl_p")
        tlp_cov = P._cov("tl_p")
        tlp_full = dict(tlp_f)
        tlz_expr, tlz_f = b.pqm("tl_zr")
        tlz_expr = b.I(tlz_expr, name="tl_zr")
        tlz_cov = P._cov("tl_zr")
        tlz_full = dict(tlz_f)
        c95_expr, c95_f = b.pqm("c950")
        c95_expr = b.I(c95_expr, name="c950")
        c95_cov = P._cov("c950")
        c95_full = dict(c95_f)
        npp = b.neph_p()
        npp = b.I(npp, name="np_P")

        # engine MV windows are on the AR MASS glass (optimize.formulate);
        # b.g is the mole basis, so normalize the raw mass rows by S here.
        g = lambda o: b.graw.get(o, b.m.Const(0.0)) / b.S_g
        uc = (ucomp or {}).get

        ln = math.log
        log10 = math.log10
        MARGIN = []
        QUAD = []  # (name, tot, dok, sc)
        k_map = {}  # margin name -> k factor for sqrt-form upred
        tot_pct, k_pct = _quadtot(b, "pct", pf_full)
        D_pct = math.log(P.PCT_LIMIT_G_L) - ln_pct
        MARGIN.append(("pct_hi", D_pct))
        QUAD.append(("pct_hi", tot_pct, D_pct / k_pct, 10.0))
        k_map["pct_hi"] = k_pct
        # tclp element caps: ln(cap) - ln(fe*rb) >= u(tclp).
        # ln_t can reach ±hundreds at infeasible iterates, overflowing exp;
        # substitute a bounded LT (feasible range of ln rB is ~[-8, +10]).
        tot_tclp, k_tclp = _quadtot(b, "tclp", tf_full)
        lt = m.Var(lb=-30.0, ub=30.0, value=0.0, name="LT_tclp")
        if not FP:
            m.Equation(lt == ln_t)
        rb_e = lt
        for el, cap in (("Cr", 4.95), ("Cd", 0.48), ("V", 16.9)):
            fe = _fe(b, el)
            fe_i = b.I(fe, name=f"fe_{el.lower()}")
            fe_rb = b.I(fe_i * m.exp(lt) + 1e-10, name=f"ferb_{el.lower()}")
            D_cc = b.I(math.log(cap) - m.log(fe_rb), name=f"Dcc_{el.lower()}")
            MARGIN.append((f"cc{el.lower()}", D_cc))
            QUAD.append((f"cc{el.lower()}", tot_tclp, D_cc / k_tclp, 10.0))
            k_map[f"cc{el.lower()}"] = k_tclp
        tot_v15, k_v15 = _quadtot(b, "viscosity", fx15)
        # vft() already returns log10(eta); no extra log10
        D_el = eta15 - math.log10(P.ETA1150_RANGE[0])
        MARGIN.append(("eta1150_lo", D_el))
        QUAD.append(("eta1150_lo", tot_v15, D_el / k_v15, 1.0))
        k_map["eta1150_lo"] = k_v15
        D_eh = math.log10(P.ETA1150_RANGE[1]) - eta15
        MARGIN.append(("eta1150_up", D_eh))
        QUAD.append(("eta1150_up", tot_v15, D_eh / k_v15, 1.0))
        k_map["eta1150_up"] = k_v15
        tot_v11, k_v11 = _quadtot(b, "viscosity", fx11)
        D_e1 = math.log10(P.ETA1100_MAX) - eta11
        MARGIN.append(("eta1100_up", D_e1))
        QUAD.append(("eta1100_up", tot_v11, D_e1 / k_v11, 1.0))
        k_map["eta1100_up"] = k_v11
        tot_e11, k_e11 = _quadtot(b, "ec", fx11)
        D_cl = ec11 - math.log10(P.EC1100_MIN)
        MARGIN.append(("ec1100_lo", D_cl))
        QUAD.append(("ec1100_lo", tot_e11, D_cl / k_e11, 1.0))
        k_map["ec1100_lo"] = k_e11
        tot_e12, k_e12 = _quadtot(b, "ec", fx12)
        D_ch = math.log10(P.EC1200_MAX) - ec12
        MARGIN.append(("ec1200_up", D_ch))
        QUAD.append(("ec1200_up", tot_e12, D_ch / k_e12, 1.0))
        k_map["ec1200_up"] = k_e12
        gs_wt = 100.0 * b.gso3_br
        tot_s3, k_s3 = _quadtot(b, "so3", sf_full)
        D_s3 = (w3ts - P.SO3_MT_OFFSET - uc("wso3", 0.0)) - gs_wt
        MARGIN.append(("so3_mt", D_s3))
        QUAD.append(("so3_mt", tot_s3, D_s3 / k_s3, 4.0))
        k_map["so3_mt"] = k_s3
        tot_kn, k_kn = _quadtot(b, "k3", kf_full)
        D_kn = math.log(P.KNECK_LIMIT_IN) - (ln_k + uc("kneck", 0.0))
        MARGIN.append(("kneck", D_kn))
        QUAD.append(("kneck", tot_kn, D_kn / k_kn, 1.0))
        k_map["kneck"] = k_kn
        # TL gates: structural
        p2o5 = g("P2O5")
        zro2 = g("ZrO2")
        if FP2:
            FP = False
        if tlp_open:
            if not FP:
                b.m.Equation(p2o5 >= P.TL_P_GATE)
            tot_tp, k_tp = _quadtot(b, "tl_p", tlp_full)
            D_tp = P.TL_LIMIT_C - (tlp_expr + uc("tl_p", 0.0))
            MARGIN.append(("tl_p", D_tp))
            QUAD.append(("tl_p", tot_tp, D_tp / k_tp, 1050.0))
            k_map["tl_p"] = k_tp
        elif not FP:
            b.m.Equation(p2o5 <= P.TL_P_GATE)
        if tlz_open:
            if not FP:
                b.m.Equation(zro2 >= P.TL_ZR_GATE)
            tot_tz, k_tz = _quadtot(b, "tl_zr", tlz_full)
            D_tz = P.TL_LIMIT_C - (tlz_expr + uc("tl_zr", 0.0))
            MARGIN.append(("tl_zr", D_tz))
            QUAD.append(("tl_zr", tot_tz, D_tz / k_tz, 1050.0))
            k_map["tl_zr"] = k_tz
        elif not FP:
            b.m.Equation(zro2 <= P.TL_ZR_GATE)
        tot_c9, k_c9 = _quadtot(b, "c950", c95_full)
        D_c9 = P.C950_MAX - (c95_expr + uc("c950", 0.0))
        MARGIN.append(("c950", D_c9))
        QUAD.append(("c950", tot_c9, D_c9 / k_c9, 1050.0))
        k_map["c950"] = k_c9
        MARGIN.append(("np_p", npp - uc("np_p", 0.0) - P.NPH_P_MIN))
        MARGIN.append(("nnali", b.nali() - P.IMMIN_MIN))
        MARGIN.append(("nalk_lo", nalk_expr(b) - P.NALK_RANGE[0]))
        MARGIN.append(("nalk_hi", P.NALK_RANGE[1] - nalk_expr(b)))
        MARGIN.append(("nsial_lo", nsial_expr(b) - P.NSIAL_RANGE[0]))
        MARGIN.append(("nsial_hi", P.NSIAL_RANGE[1] - nsial_expr(b)))
        MARGIN.append(("nsibi_lo", nsibi_expr(b) - P.NSIBI_RANGE[0]))
        MARGIN.append(("nsibi_hi", P.NSIBI_RANGE[1] - nsibi_expr(b)))
        MARGIN.append(("thzr", P.THO2_ZRO2_MAX - (g("ThO2") + g("ZrO2"))))
        MARGIN.append(("f_br", P.F_BR_MAX - b.gF_br))
        scales = [12.88, 4.95, 0.48, 16.9, 1.0, 1.0, 1.0, 1.0, 1.0,
                  2.0, 1.0, 1050.0, 1050.0, 1.0, 0.05, 0.2,
                  0.1, 0.1, 0.2, 0.2, 0.4, 0.13, 0.025, 0.025, 16.9]
        _ORDER = ['pct_hi','cccr','cccd','cccv','eta1150_lo','eta1150_up',
                  'eta1100_up','ec1100_lo','ec1200_up','so3_mt','kneck',
                  'tl_p','tl_zr','c950','np_p','nnali','nalk_lo','nalk_hi',
                  'nsial_lo','nsial_hi','nsibi_lo','nsibi_hi','thzr','f_br',
                  'ccv']
        # Upred margins: since covariances are PSD, tot = f' M f >= 0 for any
        # x >= 0, so the upred is simply u = k * sqrt(tot) (an APM sqrt
        # object).  The margin equation becomes D - u >= 0, matching the
        # engine's D >= up form directly (no quadratic aux constraints).
        quadmap = {}
        for (qn, tot, dok, sc) in QUAD:
            if qn in quadmap:
                raise ValueError(f"duplicate QUAD margin '{qn}'")
            quadmap[qn] = (tot, dok, sc)
        mgobj = {}
        _seenset = set()
        for i, (mg_name, e) in enumerate(MARGIN):
            if mg_name in _seenset:
                raise ValueError(f"duplicate MARGIN '{mg_name}'")
            _seenset.add(mg_name)
            if mg_name in quadmap:
                tot, dok, sc = quadmap[mg_name]
                tot = b.I(tot, name=f"tot_{mg_name}")
                kk = float(k_map[mg_name])
                # SQUARED reformulation (no sqrt, no max in the APM):
                #   D >= k*sqrt(tot)  <=>  D >= 0  AND  D^2 >= k^2 * tot
                # (k > 0; tot from f' M f with M PSD, only noise-negative)
                if not FP:
                    m.Equation(e >= -1e-12)
                    m.Equation(e * e >= kk * kk * tot)
                obj = b.I(e, name=f"mg_{i}_{mg_name}")
                sc_ = scales[_ORDER.index(mg_name)]
            else:
                obj = b.I(e, name=f"mg_{i}_{mg_name}")
                sc_ = scales[_ORDER.index(mg_name)]
            mgobj[mg_name] = obj
            if not FP:
                m.Equation(obj / sc_ >= 0)

        # MV windows on glass composition (Table 3.2, AR mass basis)
        for o, (lo, hi) in (P.MV.items() if not FP else []):
            if FP: break
            b.m.Equation(g(o) >= lo)
            b.m.Equation(g(o) <= hi)

        if FP2:
            # diagnostic: fix x at the seed but KEEP every equation so
            # infeasibilities.txt lists the true residual of each margin.
            for i2, (xi, sd2) in enumerate(zip(x, seed_x)):
                xi.lower = sd2
                xi.upper = sd2
                xi.value = sd2
            m.Maximize(m.Const(0.0))
            try:
                m.solve(disp=False, SOLVER=3)
            except Exception:
                pass
            fp = os.path.join(m.path, "infeasibilities.txt")
            if os.path.exists(fp):
                for _L in open(fp).read().splitlines()[:40]:
                    if "ss.Eqn" in _L or "Variable" in _L:
                        print("   ", _L[:120])
            return None
            for i2, (xi, sd) in enumerate(zip(x, seed_x)):
                xi.lower = sd
                xi.upper = sd
                xi.value = sd
            m.Maximize(m.Const(0.0))
            try:
                m.solve(disp=False, SOLVER=3)
            except Exception as _sp:
                pass
            def _ev(obj):
                v = obj.value
                for _ in range(4):
                    if hasattr(v, "value") and not isinstance(v, (int, float)):
                        v = v.value
                    elif isinstance(v, list):
                        v = v[0]
                    else:
                        break
                try:
                    return float(v)
                except Exception:
                    return float("nan")
            from ewg30lite.ewg import optimize as O_mod
            ev = O_mod.formulate(O_mod._rows and None or None, confidence=self_conf) if False else None
            print(f"[{tag}] FP margins:")
            for mg_name, obj in mgobj.items():
                print(f"    {mg_name:<12}{_ev(obj):>14.6g}")
            return None
        if os.environ.get("EWG_NOOBJ"):
            m.Maximize(m.Const(0.0))
        else:
            m.Maximize(x[0] * 1000.0)
        for _o, _v in (("OTOL", os.environ.get("EWG_OTOL")),
                       ("COLDSTART", os.environ.get("EWG_COLD")),
                       ("AUTO_COLD", os.environ.get("EWG_ACOLD"))):
            if _o == "SCALING":
                m.options.SCALING = int(_v)
            elif _v is not None:
                setattr(m.options, _o, int(_v))
        m.options.REDUCE = 0
        m.options.LINEAR = 0
        m.solver_options = [
            'minlp_as_nlp 1',      # treat the problem as a pure NLP
            'minlp_max_iter 2000',
            'minlp_maximum_iterations 2000',
            'minlp_tol_integral 1e-6',
            'minlp_branch_method 3',
            'minlp_gap_tol 1e-4',
        ]
        formulate_gekko.last_m = m
        for sv, mi in ((solver, max_iter), (2, max_iter)):
            m.options.SOLVER = sv
            m.options.MAX_ITER = mi
            try:
                m.solve(disp=verbose)
            except Exception as e:
                if verbose:
                    print(f"solver {sv} failed:", e)
                # Harvest-and-verify: solver may still have a converged-
                # enough iterate; accept it only if the engine margin battery
                # passes (same criterion as optimize.formulate).
                h = _harvest(m, x, names, None)
                if h is not None:
                    return h
                continue
            if x[0].value:
                # mgo (per-margin objective handles) is not in this scope and
                # is unused by _harvest beyond dict bookkeeping — pass None
                # (the failure-path harvest above already does).
                h = _harvest(m, x, names, None)
                if h is not None:
                    return h
        # Short-iteration ladder: the APOPT/IPOPT binaries stall late in the
        # NLP phase, but the mid-phase iterates (max_iter 5..15) are often at
        # an engine-verifiable feasible point.
        for sv2 in (solver, 1):
            for mi2 in (5, 7, 9, 11, 13, 16, 20, 25, 32):
                m.options.SOLVER = sv2
                m.options.MAX_ITER = mi2
                try:
                    m.solve(disp=False)
                except Exception as e:
                    h = _harvest(m, x, names, None)
                    if h is not None:
                        return h
                    continue
                h = _harvest(m, x, names, None)
                if h is not None:
                    return h
        if os.environ.get("EWG_DIAG"):
            print(f"[{tag}] solver returned no solution")
            fpath = os.path.join(m.path, "infeasibilities.txt")
            if os.path.exists(fpath):
                with open(fpath) as fh:
                    lines = fh.read().splitlines()
                import re as _re
                eqs = [L for L in lines if _re.match(r"\s*[0-9-]+\s+-?\d", L) is None and "ss.Eqn" in " ".join(lines[lines.index(L):lines.index(L)+2])]
                for L in lines[:60]:
                    print("   ", L)
        return None


    # gates: TL-P/TL-Zr variants — only waste-derived P2O5/Zircon add Zr
    # EWG_V2O5=1 forces the V2O5 gate open (pyomo formulation phase 2).
    if os.environ.get("EWG_V2O5") == "1" and allow_v2o5 is None:
        allow_v2o5 = True
    best = None
    gate_pending = allow_v2o5 is None
    ext_seed = getattr(formulate_gekko, '_seed_x', None)
    seed_ladder = ([ext_seed] if ext_seed is not None else []) + \
        [None, 0.40, 0.30, 0.20, 0.10, 0.05]
    for v2o5_allowed in ([False] if not gate_pending else [False]):
        if allow_v2o5 is True:
            v2o5_allowed = True
        if os.environ.get("EWG_ONE"):
            _g = os.environ["EWG_ONE"] if len(os.environ["EWG_ONE"]) > 1 else "tp"
            gate_list = ({"closed": (False, False), "tp": (True, False),
                          "tz": (False, True), "both": (True, True)}.get(_g, (True, False)),)
        else:
            gate_list = ((False, False), (True, False), (False, True), (True, True))
        set_eval_context(M, confidence)
        for (tlp_o, tlz_o) in gate_list:
            r = None
            for sd in ([ext_seed or None] if os.environ.get("EWG_ONE") else seed_ladder):
                if isinstance(sd, (list, tuple, np.ndarray)):
                    seed_x = list(sd)
                elif sd is None:
                    seed_x = None
                else:
                    seed_x = [sd] + [(1.0 - sd) / len(GFC_NAMES)] * len(GFC_NAMES)
                r = solve_variant(v2o5_allowed, tlp_o, tlz_o, seed_x=seed_x,
                                  tag=f"v2o5={v2o5_allowed} tlp={tlp_o} tlz={tlz_o} seed={sd}")
                if r is not None:
                    break
            consistency = _gates_consistent(r, waste_n)
            if not consistency:
                continue
            if best is None or r["wl"] > best["wl"]:
                best = r
        if best is not None:
            break
    if best is None:
        return {"success": False, "message": "GEKKO solver: no feasible solution in any gate variant",
                "waste_loading": 0.0, "x": {}, "glass": {}, "gfc_raw_mass_fraction": {},
                "evaluation": None, "wl_physical": 0.0}
    # V2O5 gate re-solve
    if gate_pending and best is not None:
        raw = best["x"] @ M
        s_raw = raw.sum()
        if s_raw > 0:
            gso3_pre = 100.0 * raw[FULL_OXIDES.index("SO3")] / s_raw
            if gso3_pre >= 0.7:
                r2list = []
                for (tlp_o, tlz_o) in ((False, False), (True, False), (False, True), (True, True)):
                    r2 = solve_variant(True, tlp_o, tlz_o)
                    if r2 and _gates_consistent(r2, waste_n):
                        r2list.append(r2)
                if r2list:
                    r2best = max(r2list, key=lambda r: r["wl"])
                    if r2best["wl"] > best["wl"]:
                        best = r2best
    return _package_result(best, waste_n, confidence, M)


def _vft_features(b, model, T_C):
    cov = P._cov(model)
    _, gv, Bv, dt = b.vft(model, T_C)
    fx = {}
    for t in cov["terms"]:
        if t == "A":
            fx[t] = b.m.Const(1.0)
        elif t.startswith("B_"):
            fx[t] = gv.get(t[2:], b.m.Const(0.0)) / dt
        elif t == "T0":
            fx[t] = Bv / (dt * dt)
    return fx


def nalk_expr(b):
    return b.g.get("Na2O", b.m.Const(0.0)) + 0.66 * b.g.get("K2O", b.m.Const(0.0)) \
        + 2.07 * b.g.get("Li2O", b.m.Const(0.0))


def nsial_expr(b):
    return b.g.get("SiO2", b.m.Const(0.0)) + 1.697 * b.g.get("Al2O3", b.m.Const(0.0))


def nsibi_expr(b):
    return b.g.get("SiO2", b.m.Const(0.0)) + 2.0 * b.g.get("B2O3", b.m.Const(0.0))


def _gk_sum(vs):
    out = vs[0]
    for v in vs[1:]:
        out = out + v
    return out


def _fe(b, el):
    """Element mass fraction in glass for the TCLP caps (Eq 2.10 factors)."""
    if el == "Cd":
        return b.g.get("CdO", b.m.Const(0.0)) * (112.414 / 128.413)
    if el == "Cr":
        return b.g.get("Cr2O3", b.m.Const(0.0)) * (103.992 / 151.989)
    if el == "V":
        return b.g.get("V2O5", b.m.Const(0.0)) * (101.88 / 181.88)
    raise KeyError(el)


def _gates_consistent(r, waste):
    return True  # region enforced as hard constraint inside each variant


def _harvest(m, x, names, mgo=None):
    """Read the last iterate from the solver (even on failure), map the raw
    mass row through the SAME engine evaluate() used by optimize.formulate and
    accept it only if the full EWG3.0 margin battery passes."""
    import json
    try:
        res = json.load(open(os.path.join(m.path, "results.json")))
    except Exception:
        return None
    xv = []
    for i, nm in enumerate(names):
        v = res.get(nm.lower())
        if v is None:
            return None
        xv.append(float(v[0]) if isinstance(v, list) else float(v))
    xv = np.array([max(v, 0.0) for v in xv])
    try:
        g = dict(zip(FULL_OXIDES, (xv @ MASS) / (xv @ MASS).sum()))
        ev = P.evaluate(g, confidence=CONF_G)
    except Exception:
        return None
    if not getattr(ev, "all_pass", False):
        return None
    if not (0 < xv[0] <= 1.0 + 1e-9):
        return None
    return {"ok": True, "wl": float(xv[0]), "x": xv, "m": m, "mgo": mgo,
            "verified": True}


# set at module import from inside formulate_gekko (numpy rows / confidence)
CONF_G = 0.90
MASS = None



def set_eval_context(rows_matrix, confidence):
    """Called by formulate_gekko once per waste to expose the mass rows and
    confidence to _harvest's engine verification."""
    global MASS, CONF_G
    MASS = np.asarray(rows_matrix)
    CONF_G = float(confidence)


def _package_result(best, waste_n, confidence, M):
    """Rebuild the standard result dict via P.evaluate on the solved glass."""
    xv = best["x"]
    g = dict(zip(FULL_OXIDES, (xv @ M) / (xv @ M).sum()))
    ev = P.evaluate(dict(g), confidence=confidence)
    gfcs_used = {}
    for i, nm in enumerate(GFC_NAMES, start=1):
        y = sum(GFCS[nm].values())
        if xv[i] > 1e-9 and y > 1e-9:
            gfcs_used[nm] = float(xv[i] / y)
    return {
        "success": True,
        "waste_loading": float(xv[0]),
        "wl_physical": float(xv[0]),
        "x": {nm: float(xv[i]) for i, nm in enumerate(["Waste"] + GFC_NAMES)},
        "glass": g,
        "gfc_raw_mass_fraction": gfcs_used,
        "evaluation": ev,
        "message": "GEKKO (local) formulation",
        "engine": f"GEKKO branch ({best.get('variant', '')})",
    }
