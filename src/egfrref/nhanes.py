"""NHANES 2001-2016 and 2017-March 2020 loader and healthy-reference definition.

Health status follows the 14 criteria of Astley et al. (CJASN 2026): no history or presence of myocardial
infarction, angina, heart failure, coronary heart disease, hypertension, stroke, cancer, diabetes, kidney disease,
BMI > 30 kg/m^2, smoking (ever, i.e. history or presence), urine albumin-to-creatinine ratio > 30 mg/g, lipid-
lowering medication or cardiac glycosides, ACE inhibitors or ARBs. The NHANES variables below are our
operationalisation (the authors' exact variable mapping is in their supplement, which we did not have); differences
are listed in the README. People with 3 or more criteria not collected are excluded; fewer missing criteria count
as absent. Refused / don't know answers count as not collected.

NHANES data: NCHS/CDC, public domain. Research and education use only; not a medical device.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from egfrref.equations import ckdepi2021_cr, ekfc_cr

CYCLES = ["B", "C", "D", "E", "F", "G", "H", "I", "P"]
CYCLE_YEARS = {"B": 2.0, "C": 2.0, "D": 2.0, "E": 2.0, "F": 2.0, "G": 2.0, "H": 2.0, "I": 2.0, "P": 3.2}
CRITERIA = ["mi", "angina", "heart_failure", "chd", "hypertension", "stroke", "cancer", "diabetes", "kidney",
            "obesity", "smoking", "albuminuria", "lipid_or_glycoside_med", "acei_arb"]

LIPID = ("VASTATIN", "EZETIMIBE", "FENOFIBR", "GEMFIBROZIL", "NIACIN", "COLESEVELAM", "COLESTIPOL",
         "CHOLESTYRAMINE", "OMEGA-3", "ICOSAPENT", "ALIROCUMAB", "EVOLOCUMAB", "BEMPEDOIC", "CLOFIBRATE")
GLYCOSIDE = ("DIGOXIN", "DIGITOXIN")
ACEI = ("BENAZEPRIL", "CAPTOPRIL", "ENALAPRIL", "FOSINOPRIL", "LISINOPRIL", "MOEXIPRIL", "PERINDOPRIL",
        "QUINAPRIL", "RAMIPRIL", "TRANDOLAPRIL")
ARB = ("LOSARTAN", "VALSARTAN", "IRBESARTAN", "CANDESARTAN", "OLMESARTAN", "TELMISARTAN", "EPROSARTAN",
       "AZILSARTAN")


def _name(generic: str, letter: str) -> str:
    if letter == "P":
        return f"P_{generic}"
    early = {"BIOPRO": "L40", "ALB_CR": "L16"}
    return f"{early.get(generic, generic) if letter in ('B', 'C') else generic}_{letter}"


def _read(raw: Path, generic: str, letter: str) -> pd.DataFrame:
    f = raw / f"{_name(generic, letter)}.xpt"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run python scripts/download_nhanes.py first")
    d = pd.read_sas(f, format="xport", encoding="latin1")
    d["SEQN"] = d["SEQN"].astype(int)
    return d.set_index("SEQN")


def yes_no(s: pd.Series | None) -> pd.Series:
    """Map NHANES 1=yes / 2=no codes to 1.0 / 0.0; everything else (refused, don't know, missing) to NaN."""
    if s is None:
        return pd.Series(dtype=float)
    return s.map({1.0: 1.0, 2.0: 0.0})


def _drug_flags(rx: pd.DataFrame, letter: str) -> pd.DataFrame:
    name_col = "RXD240B" if letter == "B" else "RXDDRUG"
    use_col = "RXD030" if letter == "B" else "RXDUSE"
    names = rx[name_col].fillna("").astype(str).str.upper()
    flags = pd.DataFrame({
        "lipid_or_glycoside_med": names.str.contains("|".join(LIPID + GLYCOSIDE), regex=True),
        "acei_arb": names.str.contains("|".join(ACEI + ARB), regex=True),
    }, index=rx.index)
    per = flags.groupby(level=0).max().astype(float)
    use = rx[use_col].groupby(level=0).first().map({1.0: 1.0, 2.0: 0.0})
    per = per.reindex(use.index)
    per[use.isna()] = np.nan  # medication use not collected
    per[(use == 0)] = 0.0
    return per


def load_cycle(raw: Path, letter: str) -> pd.DataFrame:
    """One NHANES cycle: demographics, standard creatinine, the 14 criteria and design variables."""
    demo = _read(raw, "DEMO", letter)
    out = pd.DataFrame(index=demo.index)
    out["cycle"] = letter
    out["age"] = demo["RIDAGEYR"]
    out["sex"] = demo["RIAGENDR"].map({1.0: "M", 2.0: "F"})
    out["race"] = demo["RIDRETH1"]
    out["pregnant"] = (demo.get("RIDEXPRG") == 1).astype(float)
    wcol = "WTMECPRP" if letter == "P" else "WTMEC2YR"
    out["w_mec"] = demo[wcol] * CYCLE_YEARS[letter] / sum(CYCLE_YEARS.values())
    out["psu"] = demo["SDMVPSU"]
    out["strata"] = demo["SDMVSTRA"]
    bio = _read(raw, "BIOPRO", letter)
    scr = bio["LBDSCR"] if letter == "B" else bio["LBXSCR"]
    if letter == "D":  # NCHS-recommended recalibration to standard (IDMS-traceable) creatinine
        scr = -0.016 + 0.978 * scr
    out["scr"] = scr.reindex(out.index)
    alb = _read(raw, "ALB_CR", letter)
    acr = alb["URXUMA"] / alb["URXUCR"] * 100.0  # mg/L over mg/dL -> mg/g
    out["acr"] = acr.reindex(out.index)
    mcq = _read(raw, "MCQ", letter).reindex(out.index)
    out["mi"] = yes_no(mcq.get("MCQ160E"))
    out["angina"] = yes_no(mcq.get("MCQ160D"))
    out["heart_failure"] = yes_no(mcq.get("MCQ160B"))
    out["chd"] = yes_no(mcq.get("MCQ160C"))
    out["stroke"] = yes_no(mcq.get("MCQ160F"))
    out["cancer"] = yes_no(mcq.get("MCQ220"))
    bpq = _read(raw, "BPQ", letter).reindex(out.index)
    out["hypertension"] = yes_no(bpq.get("BPQ020"))
    diq = _read(raw, "DIQ", letter).reindex(out.index)
    dm = diq.get("DIQ010").map({1.0: 1.0, 2.0: 0.0, 3.0: 0.0})  # 3 = borderline, not diabetes
    ins = yes_no(diq.get("DIQ050"))
    out["diabetes"] = np.where((dm == 1) | (ins == 1), 1.0, np.where(dm == 0, 0.0, np.nan))
    kiq = _read(raw, "KIQ_U", letter).reindex(out.index)
    weak = yes_no(kiq.get("KIQ022"))
    dial = yes_no(kiq.get("KIQ025"))
    out["kidney"] = np.where((weak == 1) | (dial == 1), 1.0, np.where(weak == 0, 0.0, np.nan))
    bmx = _read(raw, "BMX", letter).reindex(out.index)
    out["bmi"] = bmx["BMXBMI"]
    out["obesity"] = np.where(out["bmi"].isna(), np.nan, (out["bmi"] > 30).astype(float))
    smq = _read(raw, "SMQ", letter).reindex(out.index)
    ever = yes_no(smq.get("SMQ020"))
    now = smq.get("SMQ040").map({1.0: 1.0, 2.0: 1.0, 3.0: 0.0})
    # "no history or presence": smoking = ever smoked 100 cigarettes (SMQ020); current smoking kept for sensitivity
    out["smoking"] = ever
    out["current_smoking"] = np.where(ever == 0, 0.0, np.where(ever == 1, now, np.nan))
    out["albuminuria"] = np.where(out["acr"].isna(), np.nan, (out["acr"] > 30).astype(float))
    rx = _read(raw, "RXQ_RX", letter)
    flags = _drug_flags(rx, letter).reindex(out.index)
    out["lipid_or_glycoside_med"] = flags["lipid_or_glycoside_med"]
    out["acei_arb"] = flags["acei_arb"]
    out["htn_med"] = yes_no(bpq.get("BPQ050A"))
    return out


def load_nhanes(raw: str | Path = "data/raw", cycles: list[str] | None = None) -> pd.DataFrame:
    """All requested cycles, adults with an examination weight; adds eGFR columns and health status."""
    raw = Path(raw)
    frames = [load_cycle(raw, c) for c in (cycles or CYCLES)]
    d = pd.concat(frames)
    d = d[(d["w_mec"] > 0) & d["age"].notna()]
    ok = d["scr"].notna() & (d["scr"] > 0) & (d["age"] >= 18)
    d["egfr_ekfc_us"] = np.nan
    d["egfr_ekfc_eu"] = np.nan
    d["egfr_ckdepi21"] = np.nan
    d["egfr_ekfc_us_scaled"] = np.nan
    d.loc[ok, "egfr_ekfc_us_scaled"] = ekfc_cr(d.loc[ok, "scr"].to_numpy(), d.loc[ok, "age"].to_numpy(),
                                               d.loc[ok, "sex"].to_numpy(), q="us", young="scaled")
    d.loc[ok, "egfr_ekfc_us"] = ekfc_cr(d.loc[ok, "scr"].to_numpy(), d.loc[ok, "age"].to_numpy(),
                                        d.loc[ok, "sex"].to_numpy(), q="us")
    d.loc[ok, "egfr_ekfc_eu"] = ekfc_cr(d.loc[ok, "scr"].to_numpy(), d.loc[ok, "age"].to_numpy(),
                                        d.loc[ok, "sex"].to_numpy(), q="eu")
    d.loc[ok, "egfr_ckdepi21"] = ckdepi2021_cr(d.loc[ok, "scr"].to_numpy(), d.loc[ok, "age"].to_numpy(),
                                               d.loc[ok, "sex"].to_numpy())
    return add_health_status(d)


def add_health_status(d: pd.DataFrame, criteria: list[str] | None = None, max_missing: int = 2) -> pd.DataFrame:
    """Add n_missing, any_condition and healthy (True/False; NaN when too many criteria were not collected)."""
    crit = criteria or CRITERIA
    m = d[crit]
    d = d.copy()
    d["n_missing"] = m.isna().sum(axis=1)
    d["any_condition"] = (m.fillna(0) > 0).any(axis=1)
    d["healthy"] = (~d["any_condition"]).astype(float)
    d.loc[d["n_missing"] > max_missing, "healthy"] = np.nan
    return d


def reference_sample(d: pd.DataFrame, age_min: float = 20, age_max: float = 79,
                     egfr_col: str = "egfr_ekfc_us") -> pd.DataFrame:
    """Healthy adults in the age range with a valid eGFR (the reference population)."""
    sel = (d["healthy"] == 1) & d["age"].between(age_min, age_max) & d[egfr_col].notna()
    return d[sel]
