"""Command-line interface: egfrref {egfr, percentile, table, fit}.

Research and education use only; not a medical device. Not for diagnosing or managing kidney disease.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import resources
from pathlib import Path

import numpy as np

from egfrref.equations import UMOL_PER_MGDL, ckdepi2021_cr, ekfc_cr
from egfrref.reference import LMSModel, QuantileCurves, fit_lms, fit_quantile_curves

NOTICE = "Research and education use only; not a medical device."


def load_reference(path: str | None = None) -> dict:
    """The bundled NHANES reference (healthy US adults 20-79, EKFC eGFR with US Q) or a user reference file."""
    if path:
        p = Path(path)
        if not p.is_file():
            raise SystemExit(f"error: reference file {path!r} not found")
        try:
            with p.open(encoding="utf-8") as f:
                ref = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"error: cannot read reference file {path!r}: {exc}") from exc
    else:
        with resources.files("egfrref").joinpath("bundled/nhanes_reference.json").open() as f:
            ref = json.load(f)
    if not isinstance(ref, dict) or not isinstance(ref.get("models"), dict):
        raise SystemExit("error: reference file has no 'models' section")
    return ref


def get_model(sex: str, model: str, path: str | None = None):
    """Return (model object, reference dict)."""
    ref = load_reference(path)
    try:
        d = ref["models"][sex][model]
        m = QuantileCurves.from_dict(d) if model == "qr" else LMSModel.from_dict(d)
    except (KeyError, TypeError) as exc:
        raise SystemExit(f"error: no valid model {model!r} for sex {sex!r} in the reference file") from exc
    return m, ref


def _age_range(ref: dict) -> tuple[float, float] | None:
    r = ref.get("age_range")
    return (float(r[0]), float(r[1])) if isinstance(r, list) and len(r) == 2 else None


def _check_age(age: float, ref: dict) -> None:
    r = _age_range(ref)
    if r is not None and not r[0] <= age <= r[1]:
        raise SystemExit(f"error: age {age:g} is outside the reference age range {r[0]:g}-{r[1]:g} (no extrapolation)")


def _sex(v: str) -> str:
    u = v.strip().upper()
    if u in ("M", "MALE", "1"):
        return "M"
    if u in ("F", "FEMALE", "2"):
        return "F"
    raise argparse.ArgumentTypeError("sex must be M or F")


def _finite(name: str, v: float) -> float:
    if not np.isfinite(v):
        raise SystemExit(f"error: {name} must be a finite number")
    return v


def _egfr(args) -> float:
    if args.scr is None:
        raise SystemExit("error: --scr (serum creatinine) is required")
    _finite("--scr", args.scr)
    if args.units == "mgdl" and args.scr > 20:
        raise SystemExit(f"error: creatinine {args.scr:g} mg/dL is implausible; for umol/L add --units umol")
    if args.units == "umol" and 0 < args.scr < 20:
        raise SystemExit(f"error: creatinine {args.scr:g} umol/L is implausible; for mg/dL use --units mgdl")
    if not 18 <= args.age <= 110:
        raise SystemExit("error: these adult equations need an age between 18 and 110 years")
    scr = args.scr / UMOL_PER_MGDL if args.units == "umol" else args.scr
    if args.equation == "ckdepi2021":
        return float(ckdepi2021_cr(scr, args.age, args.sex)[()])
    return float(ekfc_cr(scr, args.age, args.sex, q=args.q)[()])


def _print(obj: dict) -> None:
    print(json.dumps(obj, allow_nan=False))


def cmd_egfr(args) -> int:
    _print({"egfr": round(_egfr(args), 1), "equation": args.equation,
            "q": args.q if args.equation == "ekfc" else None, "notice": NOTICE})
    return 0


def cmd_percentile(args) -> int:
    if args.egfr is None and args.scr is None:
        raise SystemExit("error: give --egfr or --scr")
    if args.egfr is not None and args.scr is not None:
        raise SystemExit("error: give either --egfr or --scr, not both")
    _finite("--age", args.age)
    if args.reference is None and args.egfr is None and (args.equation != "ekfc" or args.q != "us"):
        raise SystemExit("error: the bundled reference uses EKFC with US Q; use --equation ekfc --q us")
    m, ref = get_model(args.sex, args.model, args.reference)
    _check_age(args.age, ref)
    value = _finite("--egfr", args.egfr) if args.egfr is not None else _egfr(args)
    if value <= 0:
        raise SystemExit("error: eGFR must be positive")
    pct = float(m.percentile(np.array([value]), np.array([args.age]))[0])
    out = {"egfr": round(value, 1), "age": args.age, "sex": args.sex, "model": args.model,
           "percentile": round(pct, 1),
           "p2_5": round(float(m.centile(np.array([args.age]), 0.025)[0]), 1),
           "p5": round(float(m.centile(np.array([args.age]), 0.05)[0]), 1),
           "median": round(float(m.centile(np.array([args.age]), 0.5)[0]), 1), "notice": NOTICE}
    if args.model == "qr":
        lo, hi = 100 * m.taus[0], 100 * m.taus[-1]
        if pct <= lo:
            out["percentile"] = f"<{lo:g}"
        elif pct >= hi:
            out["percentile"] = f">{hi:g}"
    _print(out)
    return 0


def cmd_table(args) -> int:
    m, ref = get_model(args.sex, args.model, args.reference)
    try:
        ages = [float(a) for a in args.ages.split(",")]
        probs = [float(p) / 100 for p in args.percentiles.split(",")]
    except ValueError as exc:
        raise SystemExit("error: --ages and --percentiles must be comma-separated numbers") from exc
    for a in ages:
        _check_age(a, ref)
    rows = [[float(m.centile(np.array([a]), p)[0]) for p in probs] for a in ages]  # validates p before printing
    print("age," + ",".join(f"p{p * 100:g}" for p in probs))
    for a, r in zip(ages, rows, strict=True):
        print(f"{a:g}," + ",".join(f"{v:.1f}" for v in r))
    return 0


def cmd_fit(args) -> int:
    import warnings

    import pandas as pd

    try:
        df = pd.read_csv(args.csv)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise SystemExit(f"error: cannot read {args.csv!r}: {exc}") from exc
    cols = [args.age_col, args.value_col, args.sex_col] + ([args.weight_col] if args.weight_col else [])
    for c in cols:
        if c not in df.columns:
            raise SystemExit(f"error: column {c!r} not in {args.csv}")
    sexcode = df[args.sex_col].astype(str).str.strip().str.upper().map(
        {"M": "M", "MALE": "M", "1": "M", "1.0": "M", "F": "F", "FEMALE": "F", "2": "F", "2.0": "F"})
    out = {"description": f"fitted by egfrref from {Path(args.csv).name}", "models": {}, "warnings": []}
    lo_all, hi_all = [], []
    for sex in ("M", "F"):
        s = df[sexcode == sex].dropna(subset=cols)
        a, y = s[args.age_col].to_numpy(float), s[args.value_col].to_numpy(float)
        w = s[args.weight_col].to_numpy(float) if args.weight_col else None
        ok = np.isfinite(a) & np.isfinite(y) & (y > 0) & (np.isfinite(w) & (w >= 0) if w is not None else True)
        a, y, w = a[ok], y[ok], (w[ok] if w is not None else None)
        if len(a) < 30 or np.unique(np.round(a, 1)).size < 10:
            out["warnings"].append(f"sex {sex}: fewer than 30 valid rows or 10 distinct ages; not fitted")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                normal = fit_lms(a, y, w, 5, 3, fixed_nu=1.0)
                qr = fit_quantile_curves(a, y, w, 4)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                raise SystemExit(f"error: fit failed for sex {sex}: {exc}") from exc
        if not normal.meta.get("converged", True):
            out["warnings"].append(f"sex {sex}: normal model did not fully converge")
        out["models"][sex] = {"normal": normal.to_dict(), "qr": qr.to_dict()}
        lo_all.append(float(a.min()))
        hi_all.append(float(a.max()))
    if not out["models"]:
        raise SystemExit("error: no sex had at least 30 valid rows (sex must be M/F or 1/2)")
    out["age_range"] = [min(lo_all), max(hi_all)]
    try:
        Path(args.out).write_text(json.dumps(out))
    except OSError as exc:
        raise SystemExit(f"error: cannot write {args.out!r}: {exc}") from exc
    _print({"written": args.out, "sexes": sorted(out["models"]), "age_range": out["age_range"],
            "warnings": out["warnings"], "notice": NOTICE})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="egfrref", description=f"eGFR equations and age-specific reference "
                                f"percentiles. {NOTICE}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_scr(q):
        q.add_argument("--scr", type=float, help="serum creatinine")
        q.add_argument("--units", choices=["mgdl", "umol"], default="mgdl")
        q.add_argument("--equation", choices=["ekfc", "ckdepi2021"], default="ekfc")
        q.add_argument("--q", choices=["us", "eu"], default="us", help="EKFC adult Q set")

    e = sub.add_parser("egfr", help="compute eGFR from creatinine")
    add_scr(e)
    e.add_argument("--age", type=float, required=True)
    e.add_argument("--sex", type=_sex, required=True)
    e.set_defaults(func=cmd_egfr)
    pc = sub.add_parser("percentile", help="reference percentile of an eGFR for age and sex")
    pc.add_argument("--egfr", type=float)
    add_scr(pc)
    pc.add_argument("--age", type=float, required=True)
    pc.add_argument("--sex", type=_sex, required=True)
    pc.add_argument("--model", choices=["qr", "normal", "lms"], default="qr",
                    help="qr (default) or normal; lms only if present in a --reference file")
    pc.add_argument("--reference", help="reference JSON (default: bundled NHANES reference)")
    pc.set_defaults(func=cmd_percentile)
    t = sub.add_parser("table", help="print reference percentiles by age")
    t.add_argument("--sex", type=_sex, required=True)
    t.add_argument("--model", choices=["qr", "normal", "lms"], default="qr")
    t.add_argument("--ages", default="20,30,40,50,60,70,79")
    t.add_argument("--percentiles", default="2.5,5,50,95,97.5")
    t.add_argument("--reference")
    t.set_defaults(func=cmd_table)
    f = sub.add_parser("fit", help="fit reference curves to your own CSV",
                       description="Fit weighted normal and spline quantile-regression reference curves by sex. "
                                   "CSV columns: age (years), value (e.g. eGFR, positive), sex (M/F or 1/2), "
                                   "optional non-negative survey weight. At least 30 rows and 10 distinct ages "
                                   "per sex. The output JSON records the fitted age range.")
    f.add_argument("--csv", required=True, help="input CSV file")
    f.add_argument("--age-col", default="age", help="age column (default: age)")
    f.add_argument("--value-col", default="egfr", help="value column (default: egfr)")
    f.add_argument("--sex-col", default="sex", help="sex column, M/F or 1/2 (default: sex)")
    f.add_argument("--weight-col", help="optional weight column")
    f.add_argument("--out", required=True, help="output reference JSON")
    f.set_defaults(func=cmd_fit)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
