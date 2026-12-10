"""Parse GEKKO's generated APM model file (gk_model0.apm) into a neutral
expression IR.

The APM text is the single source of truth for the simultaneous formulation:
the GEKKO builder in optimize_gekko.py already writes the full property model
there, so any local solver backend (Pyomo/IPOPT, AMPL, APOPT) can reuse it
without re-transcribing the EWG3.0 math.

IR node shapes:
    ("num", float)
    ("var", name)
    ("+", a, b)   ("-", a)   ("*", a, b)   ("/", a, b)
    ("pow", a, b)
    named functions: ("log", a) ("log10", a) ("sqrt", a) ("exp", a)
Intermediates become ("var", name) nodes resolved through the intermediate
map (topologically ordered as written in the file - APM intermediates may
only reference earlier ones, so order is the topological order).
"""
from __future__ import annotations

import re
import math
from typing import Dict, List, Tuple


class ApmModel:
    def __init__(self) -> None:
        self.constants: Dict[str, float] = {}
        self.variables: List[str] = []          # ordered, objective vars first
        self.var_bounds: Dict[str, Tuple[float, float]] = {}
        self.var_inits: Dict[str, float] = {}
        self.intermediates: List[Tuple[str, tuple]] = []   # (name, expr) ordered
        self.intermediate_map: Dict[str, tuple] = {}
        self.max_map: Dict[str, Tuple[str, str]] = {}  # output var -> (i1, i2)
        self._obj_inputs: Dict[str, Dict[str, str]] = {}
        self.equations: List[Tuple[tuple, str, tuple]] = []  # (lhs, op, rhs)
        self.objective: Tuple[tuple, str] = (("num", 0.0), "minimize")

    # ---------------------------------------------------------------- parse
    def parse(self, apm_path: str, csv_path: str | None = None) -> "ApmModel":
        sec = None
        with open(apm_path, "r") as fh:
            for raw in fh:
                line = raw.rstrip("\n")
                if not line.strip():
                    continue
                head = line.strip()
                if head == "Model":
                    sec = None
                    continue
                if head.startswith("End "):
                    sec = None
                    continue
                if head in ("Constants", "Variables", "Intermediates",
                            "Equations", "Connections", "Objects", "Model"):
                    sec = head
                    continue
                if sec == "Objects" and head.endswith("= max"):
                    self._last_max = head.split("=", 1)[0].strip()
                    continue
                if sec == "Connections":
                    for mk in list(self.max_map) + [getattr(self, "_last_max", None)]:
                        if not mk:
                            continue
                        if head.split("=", 1)[0].strip() == f"{mk}.y":
                            pass
                    # match  a = max2_N.x[1] / .x[2] / .y
                    import re as _re
                    mm = _re.match(r"([A-Za-z0-9_]+)\s*=\s*([A-Za-z0-9_]+)\.(x\[1\]|x\[2\]|y)", head)
                    if mm:
                        a, obj = mm.group(1), mm.group(2)
                        if obj not in getattr(self, "_obj_inputs", {}):
                            self._obj_inputs[obj] = {}
                        self._obj_inputs[obj][mm.group(3)] = a
                        ins = self._obj_inputs[obj]
                        if "x[1]" in ins and "x[2]" in ins and "y" in ins:
                            self.max_map[ins["y"]] = (ins["x[1]"], ins["x[2]"])
                    continue
                if sec == "Constants":
                    if "=" not in head:
                        continue
                    name, val = head.split("=", 1)
                    self.constants[name.strip()] = float(val.strip())
                elif sec == "Variables":
                    m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*(.*)", head)
                    if not m:
                        continue
                    nm, rest = m.group(1), m.group(2)
                    self.variables.append(nm)
                    ub, lb = 1e100, -1e100
                    parts = [p.strip() for p in rest.split(",") if p.strip()]
                    for p in parts:
                        mm = re.match(r"(<=|>=)\s*(-?[\d.]+(?:[Ee][-+]?\d+)?)", p)
                        if not mm:
                            continue
                        op, val = mm.group(1), float(mm.group(2))
                        if op == "<=":
                            ub = val
                        else:
                            lb = val
                    self.var_bounds[nm] = (lb, ub)
                elif sec == "Intermediates":
                    if "=" not in head:
                        continue
                    nm, expr = head.split("=", 1)
                    self.intermediate_map[nm.strip()] = self.parse_expr(expr.strip())
                elif sec == "Equations":
                    self._parse_equation(head)
        if csv_path and os_path_exists(csv_path):
            with open(csv_path) as fh:
                hdr = [c.strip() for c in fh.readline().split(",")]
                for vals in fh:
                    row = [v.strip() for v in vals.strip().split(",")]
                    if len(row) != len(hdr):
                        break
                    for nm, val in zip(hdr, row):
                        if nm in self.var_bounds:
                            self.var_inits[nm] = float(val)
        return self

    def _parse_equation(self, head: str) -> None:
        if head.startswith("maximize ") or head.startswith("minimize "):
            sense, rest = head.split(" ", 1)
            self.objective = (self.parse_expr(rest.strip()), sense)
            return
        for op in (">=", "<=", "="):
            if op in head:
                lhs, rhs = head.split(op, 1)
                self.equations.append((self.parse_expr(lhs.strip()), op,
                                       self.parse_expr(rhs.strip())))
                return
        raise ValueError(f"unparseable APM equation: {head!r}")

    # ----------------------------------------------------------- expression
    _TOK = re.compile(
        r"\s*(?:(\d+\.?\d*(?:[Ee][-+]?\d+)?)"
        r"|(log10|log|sqrt|exp)\("
        r"|([A-Za-z_][A-Za-z0-9_]*)"
        r"|(\()|(\))|(\^|\*|/|\+|-))")

    def parse_expr(self, text: str) -> tuple:
        pos = 0
        pos_ref = {"pos": 0}
        n = len(text)
        lowmap = {nm.lower(): nm for nm in self.variables}
        lowint = {nm.lower(): nm for nm in self.intermediate_map}

        def canon(nm: str) -> str:
            return lowmap.get(nm, lowint.get(nm, nm))

        def toks():
            while pos_ref["pos"] < n:
                m = self._TOK.match(text, pos_ref["pos"])
                if not m:
                    if text[pos_ref["pos"]] == " ":
                        pos_ref["pos"] += 1
                        continue
                    return ("end", None, None, None, None, None, None)
                num, fn, name, lpar, rpar, sym = m.groups()
                pos_ref["pos"] = m.end()
                if num is not None:
                    return ("num", float(num), None, None, None, None, None)
                if fn is not None:
                    return ("fn", fn, None, None, None, None, None)
                if name is not None:
                    return ("name", name, None, None, None, None, None)
                if lpar is not None:
                    return ("(", None, None, None, None, None, None)
                if rpar is not None:
                    return (")", None, None, None, None, None, None)
                return ("sym", sym, None, None, None, None, None)
            return ("end", None, None, None, None, None, None)

        # Pratt-ish parser: prec levels  ^ > * / > + -
        PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}

        def parse_atom():
            kind = toks()
            if kind[0] == "num":
                return ("num", kind[1])
            if kind[0] == "name":
                nm = canon(kind[1])
                if nm in self.constants:
                    return ("num", self.constants[nm])
                return ("var", nm)
            if kind[0] == "fn":
                arg = parse_bin(0)
                close = toks()
                if close[0] != ")":
                    raise ValueError(f"function '{kind[1]}' missing ')' near "
                                     f"{pos_ref['pos']} in {text!r}")
                return (kind[1], arg)
            if kind[0] == "(":
                e = parse_bin(0)
                close = toks()
                if close[0] != ")":
                    raise ValueError(f"unbalanced parens at pos_ref['pos'] in {text}")
                return e
            if kind[0] == "sym" and kind[1] == "-":
                return ("-", parse_bin(3))
            if kind[0] == "sym" and kind[1] == "+":
                return parse_atom()
            raise ValueError(f"unexpected token {kind[0]}={kind[1]!r} at pos_ref['pos'] in {text!r}")

        def parse_bin(min_prec: int):
            lhs = parse_atom()
            while True:
                save = pos_ref['pos']
                op = toks()
                if op[0] == "end":
                    break
                if op[0] != "sym":
                    pos_ref['pos'] = save
                    break
                sym = op[1]
                prec = PREC.get(sym, 0)
                if prec < min_prec or prec == 0:
                    pos_ref['pos'] = save
                    break
                if sym == "^":
                    rhs = parse_bin(prec)
                else:
                    rhs = parse_bin(prec + 1)
                if sym == "+":
                    lhs = ("+", lhs, rhs)
                elif sym == "-":
                    lhs = ("+", lhs, ("-", rhs))
                elif sym == "*":
                    lhs = ("*", lhs, rhs)
                elif sym == "/":
                    lhs = ("/", lhs, rhs)
                elif sym == "^":
                    lhs = ("pow", lhs, rhs)
            return lhs

        out = parse_bin(0)
        return out if out is not None else ("num", 0.0)


def os_path_exists(path: str) -> bool:
    import os
    return os.path.exists(path)


def smooth_max(a: float, b: float, eps: float = 1e-36) -> float:
    """C0/C1/C2 smooth stand-in for max(a, b): 0.5*(a+b+sqrt((a-b)^2+eps))."""
    t = a - b
    return 0.5 * (a + b + math.sqrt(t * t + eps))


def eval_ir(node, vals, ints, depth=0, max_map=None):
    """Numeric IR evaluator: vals = var->float, ints = intermediate->float (memo)."""
    if depth > 2000:
        raise RuntimeError("eval depth exceeded")
    k = node[0]
    if k == "num":
        return float(node[1])
    if k == "var":
        nm = node[1]
        if nm in ints:
            return ints[nm]
        if nm in vals:
            return float(vals[nm])
        raise KeyError(nm)
    if k == "+":
        return eval_ir(node[1], vals, ints, depth+1, max_map) + eval_ir(node[2], vals, ints, depth+1, max_map)
    if k == "-":
        return -eval_ir(node[1], vals, ints, depth+1, max_map)
    if k == "*":
        return eval_ir(node[1], vals, ints, depth+1, max_map) * eval_ir(node[2], vals, ints, depth+1, max_map)
    if k == "/":
        return eval_ir(node[1], vals, ints, depth+1, max_map) / eval_ir(node[2], vals, ints, depth+1, max_map)
    if k == "pow":
        return eval_ir(node[1], vals, ints, depth+1, max_map) ** eval_ir(node[2], vals, ints, depth+1, max_map)
    if k == "log":
        return math.log(eval_ir(node[1], vals, ints, depth+1, max_map))
    if k == "log10":
        return math.log10(eval_ir(node[1], vals, ints, depth+1, max_map))
    if k == "sqrt":
        return math.sqrt(eval_ir(node[1], vals, ints, depth+1, max_map))
    if k == "exp":
        return math.exp(eval_ir(node[1], vals, ints, depth+1, max_map))
    if k == "var":
        pass
    raise ValueError(k)


def eval_model(am, xvals, names=None):
    """Ordered evaluation of all intermediates at x; returns (x, ints).  Max
    objects are folded in via am.max_map (smooth stand-in)."""
    vals = {}
    for nm, v in (xvals or {}).items():
        vals[nm] = v
    ints = {}
    lowx = {nm.lower(): nm for nm in vals}
    for nm, expr in am.intermediate_map.items():
        try:
            if nm in getattr(am, "max_map", {}):
                a = eval_ir(("var", am.max_map[nm][0]), vals, ints)
                b = eval_ir(("var", am.max_map[nm][1]), vals, ints)
                ints[nm] = smooth_max(a, b)
            else:
                ints[nm] = eval_ir(expr, vals, ints, max_map=getattr(am, "max_map", None))
        except Exception:
            ints[nm] = float("nan")
    return vals, ints
