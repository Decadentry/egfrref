"""Figures from results files and the bundled reference (run experiments/run_all.py first)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from egfrref.cli import load_reference  # noqa: E402
from egfrref.paper import AGES, US_MEN, US_WOMEN  # noqa: E402
from egfrref.reference import LMSModel, QuantileCurves  # noqa: E402

FIG = Path("docs/figures")
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = {"normal": "#8a8f98", "qr": "#0f6e6e", "lms": "#c0703a", "paper": "black"}


def fig_curves() -> None:
    ref = load_reference()["models"]
    ages = np.linspace(20, 79, 120)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, sex, tab, title in ((axes[0], "M", US_MEN, "Men"), (axes[1], "F", US_WOMEN, "Women")):
        qr = QuantileCurves.from_dict(ref[sex]["qr"])
        nm = LMSModel.from_dict(ref[sex]["normal"])
        for p, ls in ((0.025, "-"), (0.5, "-"), (0.975, "-")):
            ax.plot(ages, qr.centile(ages, p), color=C["qr"], ls=ls, lw=1.6,
                    label="quantile regression" if p == 0.5 else None)
            ax.plot(ages, nm.centile(ages, p), color=C["normal"], ls="--", lw=1.2,
                    label="weighted normal" if p == 0.5 else None)
        pa = np.array([tab[a] for a in AGES])
        for j in (0, 3, 6):
            ax.scatter(AGES, pa[:, j], s=10, color=C["paper"], zorder=3,
                       label="published (Astley et al.)" if j == 3 else None)
        ax.set_title(f"{title}: 2.5th, 50th, 97.5th percentiles")
        ax.set_xlabel("Age (years)")
    axes[0].set_ylabel("EKFC eGFR (mL/min/1.73 m$^2$)")
    axes[1].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "reference_curves.png", dpi=200)
    plt.close(fig)


def fig_calibration() -> None:
    e2 = json.load(open("results/e2_calibration.json"))
    pct = e2["percentiles"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, sex, title in ((axes[0], "M", "Men"), (axes[1], "F", "Women")):
        oof = e2["results"][sex]["out_of_fold"]
        x = np.arange(len(pct))
        for k, off in (("normal", -0.25), ("lms", 0.0), ("qr", 0.25)):
            err = np.array(oof[k]) - np.array(pct)
            ax.bar(x + off, err, width=0.24, color=C[k], label={"normal": "weighted normal", "lms": "LMS (BCCG)",
                                                                 "qr": "quantile regression"}[k])
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x, [f"{p:g}" for p in pct])
        ax.set_xlabel("Nominal percentile")
        ax.set_title(f"{title}: % below curve minus nominal")
    axes[0].set_ylabel("Percentage points (out of fold)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_curves()
    fig_calibration()
    print("figures written to docs/figures")
