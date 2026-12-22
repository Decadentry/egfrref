"""egfrref: open eGFR equations and survey-weighted age- and sex-specific eGFR reference curves.

Research and education use only; not a medical device.
"""

from egfrref.equations import Q_VALUES, ckdepi2021_cr, ekfc_cr, ekfc_q
from egfrref.reference import (
    LMSModel,
    QuantileCurves,
    fit_lms,
    fit_quantile_curves,
    spline_basis,
    weighted_quantile,
    weighted_quantile_regression,
)

__version__ = "1.0.0"
__all__ = [
    "Q_VALUES",
    "LMSModel",
    "QuantileCurves",
    "__version__",
    "ckdepi2021_cr",
    "ekfc_cr",
    "ekfc_q",
    "fit_lms",
    "fit_quantile_curves",
    "spline_basis",
    "weighted_quantile",
    "weighted_quantile_regression",
]
