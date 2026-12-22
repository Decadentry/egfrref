# egfrref

[![tests](https://github.com/Decadentry/egfrref/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/egfrref/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25542212.svg)](https://doi.org/10.5281/zenodo.25542212)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)

Open EKFC and CKD-EPI 2021 eGFR equations and **survey-weighted, age- and sex-specific eGFR reference
percentiles** for healthy US adults (NHANES 2001 to March 2020), with an independent re-analysis of
the US reference values published by Astley et al. (Clin J Am Soc Nephrol 2026).

> **Research and education use only. Not a medical device.** Do not use it to diagnose, stage or
> treat any person. Reference percentiles describe a selected healthy survey sample; they are not
> clinical thresholds.

## Quickstart

```bash
pip install git+https://github.com/Decadentry/egfrref
egfrref egfr --scr 0.9 --age 55 --sex F                 # EKFC with US Q -> 72.8
egfrref percentile --egfr 70 --age 55 --sex F           # where 70 falls among healthy 55-year-old women
egfrref table --sex M --model qr                        # reference percentiles by age
egfrref fit --csv my_data.csv --out my_reference.json   # fit curves to your own data (see --help)
```

```python
from egfrref import ekfc_cr, ckdepi2021_cr
ekfc_cr(0.9, 55, "F", q="us")       # EKFC, US Q (0.97/0.73 mg/dL)
ekfc_cr(0.9, 55, "F", q="eu")       # EKFC, European Q (0.90/0.70 mg/dL)
ckdepi2021_cr(0.9, 55, "F")         # CKD-EPI 2021 race-free creatinine equation
```

The bundled reference (`src/egfrref/bundled/nhanes_reference.json`) holds two models per sex:
`qr` (weighted spline quantile regression on 23 probabilities, default) and `normal` (a normal
distribution with age-varying mean and SD, i.e. LMS with the Box-Cox power fixed at 1). An LMS/BCCG
fit with a constant Box-Cox power was also run but misfits these data (see results) and is not bundled.
Ages outside 20-79 are refused (no extrapolation).

Note the Python default: `ekfc_cr()` uses the **European** Q (`q="eu"`, as in the original EKFC
paper), while the CLI and the bundled US reference use the **US** Q. Pass `q="us"` when comparing
with the bundled percentiles.

## What it does

* `egfrref.equations`: EKFC (Pottel et al. 2021) with European or US Q values (and the published
  Q polynomials up to age 25), and the CKD-EPI 2021 race-free creatinine equation. Vectorised, tested
  against hand calculations.
* `egfrref.nhanes`: loader for nine NHANES cycles (2001-2002 to 2017-March 2020) and an
  operationalisation of the paper's 14 health criteria (see "Differences from the paper").
* `egfrref.reference`: weighted LMS/BCCG and normal reference curves (penalty-free restricted cubic
  splines in age, maximum likelihood) and weighted spline quantile regression; centiles, z-scores
  and percentiles for new values.
* `egfrref.survey`: Rao-Wu rescaling bootstrap over primary sampling units within strata, and
  cluster-level cross-validation folds.
* `experiments/run_all.py`: all analyses below (about 20 minutes on 2 CPU cores after
  `python scripts/download_nhanes.py`, most of it the 500 bootstrap replicates).

## Source paper

Astley ME, Ortiz A, Hallan S, Gambaro G, Carrero JJ, ..., Jager KJ, Stel VS, Chesnaye NC.
Comparing age- and sex-specific reference values of eGFR between the United States and Europe.
*Clin J Am Soc Nephrol* 2026;21(11):2051-2061. doi:[10.2215/CJN.0000000956](https://doi.org/10.2215/CJN.0000000956)

The authors derived reference values from about 9,500 healthy NHANES adults with the EKFC equation
(US Q) and GAMLSS in R, and found them close to European values. The paper states that its data are not
available for sharing because of data protection rules and references no code; **egfrref is an
independent implementation** built from the paper's text and public NHANES files. It is not endorsed
by the authors.

## Results (NHANES 2001 to March 2020, healthy adults 20-79 years)

All numbers come from `results/*.json` (written by `experiments/run_all.py`, fixed seed).

**Sample (E0).** 44,591 examined adults 20-79 with serum creatinine; 9,613 met all 14 health
criteria (4,095 men, 5,518 women) versus 9,485 (4,042 / 5,443) in the paper. Smoking was read as
"ever smoked" (history or presence); with current smoking only, the sample grows to 12,433. Like the
paper's text, our primary sample does not exclude pregnant women (440 of the healthy women).

**Reproduction of the published US table (E1).** Over 13 ages x 7 percentiles per sex:

| Model (survey-weighted) | Men: mean abs. difference (max) | Women: mean abs. difference (max) |
|---|---|---|
| normal (mean and SD vary with age) | 0.69 (2.21) | 0.96 (3.16) |
| LMS / BCCG, constant Box-Cox power | 3.12 (11.04) | 2.75 (7.84) |
| spline quantile regression | 3.34 (7.79) | 3.60 (8.73) |
| normal, unweighted | 1.11 (3.03) | 2.13 (4.17) |

Units are ml/min per 1.73 m². The published table is reproduced closely by a weighted normal model.
The paper used GAMLSS in R; the distribution family is not stated in the main text, so we cannot tell
whether this matches the authors' exact choice. Our LMS fit is misspecified (fitted Box-Cox power
about 3.9 in men and 3.2 in women, constant over age; about 45% of healthy people fall below its
median), so its differences from the paper reflect our model as much as the data.

**Calibration on these data (E2, out-of-fold, 5 folds over PSUs).** Share of healthy people below
each fitted percentile (ideal: 2.5 / 5 / 50%):

| Model | Men below 2.5th / 5th / 50th | Women below 2.5th / 5th / 50th |
|---|---|---|
| normal | 4.51 / 8.58 / 40.96% | 4.33 / 7.63 / 41.43% |
| LMS / BCCG | 2.17 / 5.84 / 45.62% | 2.14 / 5.58 / 44.57% |
| quantile regression | 2.58 / 5.03 / 49.93% | 2.68 / 4.95 / 50.07% |

EKFC eGFR in healthy adults is left-skewed (largely because of the equation's two-slope form, which
compresses values above Q and stretches values below it), so a normal model puts the "median" at the
mean (too low, about 41% below it) and its lower tail percentiles too high (about 4.3-4.5% fall below
the "2.5th percentile"). Quantile regression is calibrated overall, but not in every age band: at
60-79 years 86.6% of men fall below its fitted 90th percentile. Its tails are also more uncertain at
the oldest ages (E6).

**The published table itself (E9).** Interpolating the published US values linearly between the
tabulated ages and applying them to our healthy sample (in-sample; the table is rounded and our sample
differs by 128 people): 4.56% of men and 4.22% of women fall below the published 2.5th percentile,
7.86% / 7.87% below the 5th and 40.64% / 41.30% below the 50th. This check does not depend on which
distribution the authors used.

**Equation and Q choice (E3).** Men aged 50, median (quantile regression): EKFC US Q 97.3,
EKFC European Q 89.7, CKD-EPI 2021 95.5. EKFC has no age term from 25 to 40 and declines after 40,
while CKD-EPI 2021 declines from age 20, so reference curves partly reflect the equation, not only
kidney function.

*Young adults.* Below age 26, EKFC uses the published (European) Q polynomials. With the US adult Q
this makes Q step up at age 25 (men 0.915 to 0.97 mg/dL, women 0.706 to 0.73 mg/dL), so eGFR curves
for ages 20-25 depend on how Q is extended. The paper derived young-age US Q from an equation in its
supplement, which we did not have. Men aged 20, median (quantile regression): 99.7 with the published
polynomials, 107.6 with polynomials scaled to the US adult Q (`young="scaled"`), and 120.4 with CKD-EPI
2021. Treat the 20-25 part of the bundled curves with caution.

**Healthy-definition sensitivity (E5).** Dropping one criterion at a time moved the age-50
percentiles by at most 1.2 ml/min (dropping obesity, n 13,768: men's quantile-regression 2.5th
percentile 69.7 vs 68.5). At age 70 the quantile-regression 2.5th percentile is less stable: women
46.8 vs 44.7 when smoking is dropped or when only current smoking counts. Excluding pregnant women
(n 9,173) lowers women's median at age 30 from 105.8 to 104.6 (normal model). Requiring all 14
criteria to be collected (n 9,367) changes little. Excluding 2001-2006 (n 6,850) raises women's
median at 30 to 106.8.

**Uncertainty (E6, 500 Rao-Wu bootstrap replicates).** 95% interval of the 2.5th percentile at age
79: men normal 47.0-53.7, quantile regression 41.7-54.2; women normal 42.0-48.6, quantile regression
32.2-45.1 (at age 50: men 72.2-75.2 and 66.6-71.1; women 67.4-70.2 and 64.4-68.9). The tail at the
oldest ages rests on few people (264 healthy adults aged 70-79).

**Temporal stability (E8).** Fitting 2001-2010 and 2011-2020 separately: across ages 20-79 and the
2.5th, 5th and 50th percentiles, the largest change was 2.5 (men) and 1.8 (women) ml/min in the normal
model, and 4.4 (men) and 14.0 (women) in quantile regression; for women the large changes are in the
tails at ages 70-79, and the median at ages 40-50 rose by 3.1-3.7. Earlier cycles reported creatinine
to 0.1 mg/dL, and 2005-2006 values were recalibrated, so part of this may be measurement rather than
population change.

**Application (E7): share of all adults (not only healthy) flagged as low.**

| Rule | Men 20-79 | Women 20-79 | Men 60-79 | Women 60-79 |
|---|---|---|---|---|
| eGFR < 60 (KDIGO) | 3.95% | 6.40% | 15.79% | 22.92% |
| age-adapted thresholds (75/60/45) | 2.66% | 4.24% | 6.21% | 10.36% |
| below normal-model 2.5th percentile | 6.40% | 6.87% | 12.27% | 12.31% |
| below quantile-regression 2.5th percentile | 4.50% | 4.12% | 10.06% | 6.21% |
| below LMS/BCCG 2.5th percentile (misfit, not bundled) | 3.26% | 3.64% | 5.02% | 6.02% |

The choice of model alone changes the share flagged in adults aged 60-79 from 5.0% to 12.3% (men) and
6.0% to 12.3% (women).

Figures: `docs/figures/reference_curves.png`, `docs/figures/calibration.png`.

## Differences from the paper

* Health criteria are our mapping of NHANES variables (questionnaires, BMI, urine albumin-to-
  creatinine ratio, prescription names); the authors' supplement with their exact mapping was not
  available to us. Our sample is 128 people (1.3%) larger. Pregnant women are kept in the primary
  sample (as far as the paper's text says, so did the authors); E5 shows the effect of excluding them.
* We fitted LMS/normal models by maximum likelihood with restricted cubic splines (5 knots for the
  location, 3 for scale and shape) instead of the authors' R GAMLSS/GAM fit. Weights are the NHANES
  MEC weights rescaled by cycle length (2 years; 3.2 years for 2017-March 2020).
* We report out-of-fold calibration, bootstrap intervals, a quantile-regression comparison, equation
  and Q sensitivity and a temporal split. These are additions, not claims about the paper's numbers.
* European reference values (the paper's main comparison) need non-public European data and are not
  reproduced.

## Limitations

* Cross-sectional survey data; single creatinine measurements; no measured GFR. Reference values
  describe eGFR in selected healthy people, not true kidney function.
* Healthy selection removes common conditions; the oldest healthy group is small and selected.
* Survey-design uncertainty is approximated by a Rao-Wu bootstrap of PSUs within strata with MEC
  weights.
* Hypertension and diabetes are taken from self-report (as "history or presence"); undiagnosed
  disease (measured blood pressure, HbA1c) is not used to exclude people.
* Results depend on the eGFR equation and Q values; no ethnicity-specific analysis.

## Intended use

Research and teaching about eGFR reference values, survey-weighted centile estimation and
calibration. Not for clinical decisions.

## Reproduce

```bash
pip install -e ".[dev,plots]"
python scripts/download_nhanes.py        # NHANES public-use files (CDC/NCHS, public domain), ~90 files
python experiments/run_all.py --boot 500 # results/*.json and the bundled reference (~20 min)
python experiments/make_figures.py
python -m pytest -q
```

NHANES data are produced by the National Center for Health Statistics (CDC). They are downloaded
on demand and not redistributed here.

## How to cite

Boustani Hezarani H. egfrref: open eGFR reference percentiles from NHANES (v1.0.0). Decadentry; 2026.
doi:10.5281/zenodo.25542212. Technical note: doi:[10.5281/zenodo.25542228](https://doi.org/10.5281/zenodo.25542228)
(PDF also in `docs/technical_note.pdf`). Please also cite Astley et al. 2026 (above). See `CITATION.cff`.

## Acknowledgement

This tool follows the design of Astley et al. (CJASN 2026) and uses the EKFC equation (Pottel et
al., Ann Intern Med 2021) and the CKD-EPI 2021 equation (Inker et al., N Engl J Med 2021).

## Licence

MIT, copyright (c) 2026 Hossein Boustani Hezarani / Decadentry.
