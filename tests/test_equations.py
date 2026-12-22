import numpy as np
import pytest

from egfrref import ckdepi2021_cr, ekfc_cr, ekfc_q


def test_ekfc_hand_values():
    assert ekfc_cr(1.0, 50, "M") == pytest.approx(107.3 * (1 / 0.9) ** -1.132 * 0.99**10)
    assert ekfc_cr(0.7, 30, "F") == pytest.approx(107.3)
    assert ekfc_cr(0.97, 35, "M", q="us") == pytest.approx(107.3)
    assert ekfc_cr(0.5, 30, "F") == pytest.approx(107.3 * (0.5 / 0.7) ** -0.322)


def test_ekfc_young_q_published_polynomial():
    q20 = np.exp(3.200 + 0.259 * 20 - 0.543 * np.log(20) - 0.00763 * 400 + 0.0000790 * 8000) / 88.4
    assert ekfc_q(20, "M") == pytest.approx(q20)
    assert ekfc_q(20, "M", q="us") == pytest.approx(q20)  # published curve kept below 25
    assert ekfc_q(20, "M", q="us", young="scaled") == pytest.approx(q20 * 0.97 / 0.90)
    assert ekfc_q(30, "F", q="us") == pytest.approx(0.73)
    with pytest.raises(ValueError):
        ekfc_q(30, "F", young="other")


def test_ckdepi2021_against_niddk_examples():
    assert round(float(ckdepi2021_cr(1.0, 50, "M"))) == 92
    assert round(float(ckdepi2021_cr(0.7, 30, "F"))) == 119


def test_vectorised_and_codes():
    out = ekfc_cr([0.8, 1.2], [40, 60], ["F", 1])
    assert out.shape == (2,)
    assert ckdepi2021_cr(np.array([1.0, 1.0]), 50, ["male", "female"])[1] > 0


def test_monotone_in_creatinine():
    s = np.linspace(0.4, 5, 50)
    for f in (lambda x: ekfc_cr(x, 55, "F"), lambda x: ckdepi2021_cr(x, 55, "F")):
        assert np.all(np.diff(f(s)) < 0)


@pytest.mark.parametrize("bad", [dict(scr=0, age=40, sex="M"), dict(scr=1, age=10, sex="M"),
                                 dict(scr=float("nan"), age=40, sex="M"), dict(scr=1, age=40, sex="X")])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        ekfc_cr(**bad)
