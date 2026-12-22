"""Creatinine-based eGFR equations (adults), vectorised with NumPy.

* EKFC (Pottel et al., Ann Intern Med 2021;174:183-191): eGFR = 107.3 x (SCr/Q)^a x 0.990^(age-40 if age>40),
  a = -0.322 if SCr/Q < 1 else -1.132. Q is the median serum creatinine of healthy people of that age and sex:
  for ages <= 25 years Q follows the published age polynomials (umol/L); above 25 years Q is a constant.
  Europe: 0.90 mg/dL (men), 0.70 mg/dL (women). US population Q used by Astley et al. (CJASN 2026):
  0.97 mg/dL (men), 0.73 mg/dL (women).
* CKD-EPI 2021 race-free creatinine equation (Inker et al., N Engl J Med 2021;385:1737-1749):
  142 x min(SCr/k,1)^a x max(SCr/k,1)^-1.200 x 0.9938^age x 1.012 [female]; k 0.7/0.9, a -0.241/-0.302 (F/M).

Serum creatinine in mg/dL (IDMS-traceable). Sex coded "M"/"F" (also accepts 1/2 as in NHANES RIAGENDR).
Research and education use only; not a medical device.
"""

from __future__ import annotations

from typing import Union

import numpy as np

ArrayLike = Union[float, int, np.ndarray, list]  # noqa: UP007 (runtime alias, Python 3.10)
UMOL_PER_MGDL = 88.4

#: adult (age > 25 y) Q values in mg/dL: name -> (men, women)
Q_VALUES: dict[str, tuple[float, float]] = {"eu": (0.90, 0.70), "us": (0.97, 0.73)}


def _female(sex: ArrayLike) -> np.ndarray:
    s = np.asarray(sex, dtype=object)
    out = np.empty(s.shape, dtype=bool)
    for idx, v in np.ndenumerate(s):
        if isinstance(v, str):
            u = v.strip().upper()
            if u in ("F", "FEMALE", "W", "WOMAN"):
                out[idx] = True
            elif u in ("M", "MALE", "MAN"):
                out[idx] = False
            else:
                raise ValueError(f"unknown sex code: {v!r}")
        elif v in (2, 2.0):
            out[idx] = True
        elif v in (1, 1.0):
            out[idx] = False
        else:
            raise ValueError(f"unknown sex code: {v!r}")
    return out


def _check(scr: np.ndarray, age: np.ndarray) -> None:
    if np.any(~np.isfinite(scr)) or np.any(scr <= 0):
        raise ValueError("serum creatinine must be positive and finite (mg/dL)")
    if np.any(~np.isfinite(age)) or np.any(age < 18):
        raise ValueError("these adult equations need age >= 18 years")


def ekfc_q(age: ArrayLike, sex: ArrayLike, q: str | tuple[float, float] = "eu",
           young: str = "published") -> np.ndarray:
    """Return the EKFC Q value (mg/dL) for each age and sex.

    For ages <= 25 the published (European) Q polynomials are used. young="published" keeps them unchanged for
    any adult Q set (so Q steps at age 25 when the adult Q is not the European one); young="scaled" multiplies
    the young-age curve by the ratio of adult Q values (continuous at 25; an assumption, see the README).
    """
    if young not in ("published", "scaled"):
        raise ValueError("young must be 'published' or 'scaled'")
    a = np.asarray(age, dtype=float)
    f = _female(sex)
    qm, qf = Q_VALUES[q] if isinstance(q, str) else q
    qm_eu, qf_eu = Q_VALUES["eu"]
    with np.errstate(divide="ignore", invalid="ignore"):
        young_m = np.exp(3.200 + 0.259 * a - 0.543 * np.log(a) - 0.00763 * a**2 + 0.0000790 * a**3) / UMOL_PER_MGDL
        young_f = np.exp(3.080 + 0.177 * a - 0.223 * np.log(a) - 0.00596 * a**2 + 0.0000686 * a**3) / UMOL_PER_MGDL
    if young == "scaled":
        young_m, young_f = young_m * qm / qm_eu, young_f * qf / qf_eu
    young_q = np.where(f, young_f, young_m)
    adult = np.where(f, qf, qm)
    return np.where(a <= 25, young_q, adult)


def ekfc_cr(scr: ArrayLike, age: ArrayLike, sex: ArrayLike, q: str | tuple[float, float] = "eu",
            young: str = "published") -> np.ndarray:
    """EKFC creatinine eGFR (mL/min/1.73 m^2) for adults (see ekfc_q for q and young)."""
    s = np.asarray(scr, dtype=float)
    a = np.asarray(age, dtype=float)
    s, a = np.broadcast_arrays(s, a)
    _check(s, a)
    ratio = s / ekfc_q(a, np.broadcast_to(np.asarray(sex, dtype=object), s.shape), q, young)
    expo = np.where(ratio < 1, -0.322, -1.132)
    age_term = np.where(a > 40, 0.990 ** (a - 40), 1.0)
    return 107.3 * ratio**expo * age_term


def ckdepi2021_cr(scr: ArrayLike, age: ArrayLike, sex: ArrayLike) -> np.ndarray:
    """CKD-EPI 2021 race-free creatinine eGFR (mL/min/1.73 m^2) for adults."""
    s = np.asarray(scr, dtype=float)
    a = np.asarray(age, dtype=float)
    s, a = np.broadcast_arrays(s, a)
    _check(s, a)
    f = _female(np.broadcast_to(np.asarray(sex, dtype=object), s.shape))
    k = np.where(f, 0.7, 0.9)
    alpha = np.where(f, -0.241, -0.302)
    r = s / k
    return 142.0 * np.minimum(r, 1) ** alpha * np.maximum(r, 1) ** -1.200 * 0.9938**a * np.where(f, 1.012, 1.0)
