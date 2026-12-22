"""All egfrref experiments on NHANES 2001-March 2020 (run scripts/download_nhanes.py first).

Writes results/*.json and src/egfrref/bundled/nhanes_reference.json. Fixed seeds; CPU only.
Usage: python experiments/run_all.py [--boot 500] [--raw data/raw]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from egfrref import fit_lms, fit_quantile_curves
from egfrref.nhanes import CRITERIA, add_health_status, load_nhanes, reference_sample
from egfrref.paper import AGES, PERCENTILES, US_MEN, US_WOMEN
from egfrref.survey import cluster_folds, rao_wu_weights

OUT = Path("results")
PAPER = {"M": US_MEN, "F": US_WOMEN}
PROBS = [p / 100 for p in PERCENTILES]
SEED = 20261220


def fit_all(s: pd.DataFrame, col: str, weighted: bool = True, qr: bool = True,
            taus: tuple[float, ...] | None = (0.025, 0.05, 0.5)) -> dict:
    a, y = s["age"].to_numpy(), s[col].to_numpy()
    w = s["w_mec"].to_numpy() if weighted else None
    models = {"normal": fit_lms(a, y, w, 5, 3, fixed_nu=1.0), "lms": fit_lms(a, y, w, 5, 3)}
    if qr:
        models["qr"] = fit_quantile_curves(a, y, w, 4) if taus is None else fit_quantile_curves(a, y, w, 4, taus=taus)
    return models


def table(model, ages=AGES) -> list[list[float]]:
    return [[round(float(model.centile(np.array([a]), p)[0]), 2) for p in PROBS] for a in ages]


def coverage(model, a, y, w) -> list[float]:
    return [round(100 * float(np.average(y < model.centile(a, p), weights=w)), 2) for p in PROBS]


def r1(x) -> float:
    return round(float(x), 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--raw", default="data/raw")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    d = load_nhanes(args.raw)
    adults = d[d["age"].between(20, 79) & d["egfr_ekfc_us"].notna()]
    ref = reference_sample(d)
    rng = np.random.default_rng(SEED)

    # ---------- E0 sample ----------
    e0 = {"n_examined_20_79_with_creatinine": int(len(adults)),
          "n_excluded_3plus_missing": int(adults["healthy"].isna().sum()),
          "n_healthy": int(len(ref)), "n_healthy_men": int((ref.sex == "M").sum()),
          "n_healthy_women": int((ref.sex == "F").sum()),
          "paper_n_healthy": 9485, "paper_n_men": 4042, "paper_n_women": 5443,
          "weighted_pct_healthy": r1(100 * np.average(adults["healthy"].fillna(0), weights=adults["w_mec"])),
          "weighted_prevalence_pct": {c: r1(100 * np.average(adults[c].fillna(0), weights=adults["w_mec"]))
                                      for c in CRITERIA},
          "n_by_cycle": {k: int(v) for k, v in ref.groupby("cycle").size().items()},
          "n_by_age_band": {f"{lo}-{lo + 9}": int(ref["age"].between(lo, lo + 9).sum()) for lo in range(20, 80, 10)}}
    json.dump(e0, open(OUT / "e0_sample.json", "w"), indent=1)
    print("E0", e0["n_healthy"], round(time.time() - t0), "s", flush=True)

    # ---------- E1 reproduce the published US table + E2 calibration ----------
    e1, e2, ref_models = {}, {}, {}
    for sex in "MF":
        s = ref[ref.sex == sex]
        a, y, w = s["age"].to_numpy(), s["egfr_ekfc_us"].to_numpy(), s["w_mec"].to_numpy()
        models = fit_all(s, "egfr_ekfc_us", taus=None)
        models_unw = fit_all(s, "egfr_ekfc_us", weighted=False, qr=False)
        paper = np.array([PAPER[sex][x] for x in AGES], dtype=float)
        sex_res = {}
        for name, m in list(models.items()) + [(f"{k}_unweighted", v) for k, v in models_unw.items()]:
            tab = np.array(table(m))
            diff = tab - paper
            sex_res[name] = {"table": tab.tolist(), "diff_vs_paper": np.round(diff, 2).tolist(),
                             "mad": r1(np.abs(diff).mean()), "max_abs": r1(np.abs(diff).max()),
                             "mean_diff_by_percentile": np.round(diff.mean(axis=0), 2).tolist(),
                             "loglik": r1(m.loglik) if hasattr(m, "loglik") else None}
        sex_res["paper_table"] = paper.tolist()
        e1[sex] = sex_res
        # in-sample and out-of-fold calibration
        cl = (s["cycle"].astype(str) + "_" + s["strata"].astype(int).astype(str) + "_"
              + s["psu"].astype(int).astype(str)).to_numpy()
        folds = cluster_folds(cl, 5, rng)
        oof = {k: np.full((len(s), len(PROBS)), np.nan) for k in ("normal", "lms", "qr")}
        for f in range(5):
            tr, te = folds != f, folds == f
            mf = fit_all(s[tr], "egfr_ekfc_us", taus=tuple(PROBS))
            for k in oof:
                oof[k][te] = np.column_stack([mf[k].centile(a[te], p) for p in PROBS])
        cal = {"in_sample": {k: coverage(models[k], a, y, w) for k in models},
               "out_of_fold": {k: [round(100 * float(np.average(y < oof[k][:, j], weights=w)), 2)
                                   for j in range(len(PROBS))] for k in oof}}
        bands = {}
        for lo, hi in ((20, 39), (40, 59), (60, 79)):
            b = (a >= lo) & (a <= hi)
            bands[f"{lo}-{hi}"] = {k: [round(100 * float(np.average(y[b] < oof[k][b, j], weights=w[b])), 2)
                                       for j in range(len(PROBS))] for k in oof}
            bands[f"{lo}-{hi}"]["n"] = int(b.sum())
        cal["out_of_fold_by_age"] = bands
        e2[sex] = cal
        ref_models[sex] = {k: v.to_dict() for k, v in models.items()}
    json.dump({"percentiles": list(PERCENTILES), "ages": list(AGES), "results": e1},
              open(OUT / "e1_reproduction.json", "w"), indent=1)
    json.dump({"percentiles": list(PERCENTILES), "results": e2}, open(OUT / "e2_calibration.json", "w"), indent=1)
    print("E1/E2", round(time.time() - t0), "s", flush=True)

    # ---------- E9 calibration of the published table itself (linear interpolation across ages) ----------
    e9 = {}
    for sex in "MF":
        s = ref[ref.sex == sex]
        a, y, w = s["age"].to_numpy(), s["egfr_ekfc_us"].to_numpy(), s["w_mec"].to_numpy()
        tabp = np.array([PAPER[sex][x] for x in AGES], dtype=float)
        res = {}
        for j, p in enumerate(PERCENTILES):
            thr = np.interp(a, np.array(AGES, dtype=float), tabp[:, j])
            res[str(p)] = {"below_pct": r1(100 * np.average(y < thr, weights=w)),
                           "at_or_below_pct": r1(100 * np.average(y <= thr, weights=w))}
        e9[sex] = res
    json.dump({"method": "published Table 3 values interpolated linearly between tabulated ages; weighted share of "
                         "our healthy sample below each value (in-sample; table rounded to integers)",
               "results": e9}, open(OUT / "e9_published_table_calibration.json", "w"), indent=1)

    # ---------- E3 Q choice, E4 equation, E8 temporal ----------
    key_ages = [20, 30, 40, 50, 60, 70, 79]
    e3 = {}
    for col in ("egfr_ekfc_us", "egfr_ekfc_eu", "egfr_ekfc_us_scaled", "egfr_ckdepi21"):
        e3[col] = {}
        for sex in "MF":
            s = ref[ref.sex == sex]
            ms = fit_all(s, col)
            e3[col][sex] = {k: {str(x): [r1(ms[k].centile(np.array([x]), p)[0]) for p in (0.025, 0.05, 0.5)]
                                for x in key_ages} for k in ("normal", "qr")}
    early = ref[ref.cycle.isin(["B", "C", "D", "E", "F"])]
    late = ref[ref.cycle.isin(["G", "H", "I", "P"])]
    e8 = {}
    for name, part in (("2001-2010", early), ("2011-2020", late)):
        e8[name] = {}
        for sex in "MF":
            s = part[part.sex == sex]
            ms = fit_all(s, "egfr_ekfc_us")
            e8[name][sex] = {"n": int(len(s)),
                             **{k: {str(x): [r1(ms[k].centile(np.array([x]), p)[0]) for p in (0.025, 0.05, 0.5)]
                                    for x in key_ages} for k in ("normal", "qr")}}
    diffs = {}
    for k in ("normal", "qr"):
        for sex in "MF":
            arr = np.array([[e8["2011-2020"][sex][k][str(x)][j] - e8["2001-2010"][sex][k][str(x)][j]
                             for j in range(3)] for x in key_ages])
            diffs[f"{k}_{sex}"] = {"max_abs_diff": r1(np.abs(arr).max()),
                                   "max_abs_diff_ages_30_60": r1(np.abs(arr[1:5]).max()),
                                   "median_diff_by_age": {str(x): r1(arr[i, 2]) for i, x in enumerate(key_ages)}}
    e8["late_minus_early"] = diffs
    json.dump({"ages": key_ages, "probs": [0.025, 0.05, 0.5], "equations": e3, "temporal": e8},
              open(OUT / "e3_equation_q_temporal.json", "w"), indent=1)
    print("E3/E8", round(time.time() - t0), "s", flush=True)

    # ---------- E5 healthy-definition sensitivity ----------
    def variant(df: pd.DataFrame) -> dict:
        r = reference_sample(df)
        res = {"n": int(len(r))}
        for sex in "MF":
            s = r[r.sex == sex]
            ms = fit_all(s, "egfr_ekfc_us")
            res[sex] = {k: {str(x): [r1(ms[k].centile(np.array([x]), p)[0]) for p in (0.025, 0.5)]
                            for x in (30, 50, 70)} for k in ("normal", "qr")}
        return res

    e5 = {"primary": variant(d)}
    dd = d.copy()
    dd["smoking"] = dd["current_smoking"]
    e5["current_smoking_only"] = variant(add_health_status(dd))
    e5["exclude_pregnant"] = variant(d[d["pregnant"] != 1])
    e5["exclude_2001_2006"] = variant(d[~d["cycle"].isin(["B", "C", "D"])])
    e5["complete_case_criteria"] = variant(add_health_status(d, max_missing=0))
    for c in CRITERIA:
        e5[f"drop_{c}"] = variant(add_health_status(d, [x for x in CRITERIA if x != c]))
    json.dump(e5, open(OUT / "e5_healthy_definition.json", "w"), indent=1)
    print("E5", round(time.time() - t0), "s", flush=True)

    # ---------- E7 application: reduced eGFR in all adults ----------
    e7 = {}
    pop = adults
    for sex in "MF":
        ps = pop[pop.sex == sex]
        mod = {k: ref_models[sex][k] for k in ref_models[sex]}
        from egfrref.reference import LMSModel, QuantileCurves
        m_norm, m_lms = LMSModel.from_dict(mod["normal"]), LMSModel.from_dict(mod["lms"])
        m_qr = QuantileCurves.from_dict(mod["qr"])
        a, y, w = ps["age"].to_numpy(), ps["egfr_ekfc_us"].to_numpy(), ps["w_mec"].to_numpy()
        flags = {"kdigo_lt60": y < 60,
                 "categorical_age_adapted": y < np.where(a < 40, 75, np.where(a <= 65, 60, 45)),
                 "below_p2.5_normal": y < m_norm.centile(a, 0.025), "below_p2.5_lms": y < m_lms.centile(a, 0.025),
                 "below_p2.5_qr": y < m_qr.centile(a, 0.025), "below_p5_qr": y < m_qr.centile(a, 0.05),
                 "below_p5_normal": y < m_norm.centile(a, 0.05)}
        res = {}
        for lo, hi in ((20, 39), (40, 59), (60, 79), (20, 79)):
            b = (a >= lo) & (a <= hi)
            res[f"{lo}-{hi}"] = {"n": int(b.sum()),
                                 **{k: r1(100 * np.average(v[b], weights=w[b])) for k, v in flags.items()}}
        e7[sex] = res
    json.dump(e7, open(OUT / "e7_reduced_egfr_prevalence.json", "w"), indent=1)
    print("E7", round(time.time() - t0), "s", flush=True)

    # ---------- E6 bootstrap of tail percentiles ----------
    e6 = {}
    bages = [30, 50, 70, 79]
    for sex in "MF":
        s = ref[ref.sex == sex]
        a, y = s["age"].to_numpy(), s["egfr_ekfc_us"].to_numpy()
        reps = {k: [] for k in ("normal", "qr")}
        for _ in range(args.boot):
            wb = rao_wu_weights(s["strata"].to_numpy(), s["psu"].to_numpy(), s["w_mec"].to_numpy(), rng)
            keep = wb > 0
            mn = fit_lms(a[keep], y[keep], wb[keep], 5, 3, fixed_nu=1.0)
            mq = fit_quantile_curves(a[keep], y[keep], wb[keep], 4, taus=(0.025, 0.05, 0.5))
            reps["normal"].append([[float(mn.centile(np.array([x]), p)[0]) for p in (0.025, 0.05, 0.5)] for x in bages])
            reps["qr"].append([[float(mq.centile(np.array([x]), p)[0]) for p in (0.025, 0.05, 0.5)] for x in bages])
        res = {}
        for k, v in reps.items():
            arr = np.array(v)
            res[k] = {str(x): {str(p): [r1(np.percentile(arr[:, i, j], 2.5)), r1(np.percentile(arr[:, i, j], 97.5))]
                               for j, p in enumerate((0.025, 0.05, 0.5))} for i, x in enumerate(bages)}
        e6[sex] = res
    json.dump({"n_boot": args.boot, "method": "Rao-Wu rescaling bootstrap of PSUs within strata, percentile CI",
               "results": e6}, open(OUT / "e6_bootstrap.json", "w"), indent=1)
    print("E6", round(time.time() - t0), "s", flush=True)

    # ---------- bundled reference ----------
    bundle = {"description": "Healthy US adults 20-79, NHANES 2001-March 2020 (MEC weights), EKFC eGFR with US Q "
                             "(0.97/0.73 mg/dL; published Q polynomials below age 25). Models: weighted normal "
                             "(LMS with nu=1) and weighted spline quantile regression (qr). Research and "
                             "education use only; not a medical device. The LMS/BCCG fit (constant nu) misfits "
                             "these data and is reported in results/ only, not bundled.",
              "age_range": [20, 79], "equation": "ekfc_cr q=us young=published",
              "models": {sex: {k: v for k, v in ref_models[sex].items() if k != "lms"} for sex in ref_models}}
    Path("src/egfrref/bundled").mkdir(parents=True, exist_ok=True)
    json.dump(bundle, open("src/egfrref/bundled/nhanes_reference.json", "w"))
    json.dump({"seconds": round(time.time() - t0)}, open(OUT / "runtime.json", "w"))
    print("done", round(time.time() - t0), "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
