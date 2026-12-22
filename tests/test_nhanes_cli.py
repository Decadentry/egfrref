import json

import numpy as np
import pandas as pd
import pytest

from egfrref.cli import main
from egfrref.nhanes import CRITERIA, add_health_status, yes_no
from egfrref.paper import US_MEN, US_WOMEN


def test_yes_no_mapping():
    out = yes_no(pd.Series([1.0, 2.0, 7.0, 9.0, np.nan]))
    assert out.iloc[0] == 1 and out.iloc[1] == 0 and out.iloc[2:].isna().all()


def test_health_status_missing_rule():
    d = pd.DataFrame(0.0, index=range(4), columns=CRITERIA)
    d.loc[1, "smoking"] = 1.0
    d.loc[2, CRITERIA[:2]] = np.nan  # 2 missing -> treated as absent
    d.loc[3, CRITERIA[:3]] = np.nan  # 3 missing -> excluded
    h = add_health_status(d)["healthy"]
    assert h.iloc[0] == 1 and h.iloc[1] == 0 and h.iloc[2] == 1 and np.isnan(h.iloc[3])


def test_paper_tables_monotone():
    for tab in (US_MEN, US_WOMEN):
        for row in tab.values():
            assert list(row) == sorted(row)


def test_download_file_names():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("dl", Path(__file__).parents[1] / "scripts" / "download_nhanes.py")
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    assert dl.file_name("BIOPRO", "B") == "L40_B"
    assert dl.file_name("ALB_CR", "D") == "ALB_CR_D"
    assert dl.file_name("DEMO", "P") == "P_DEMO"


def run(capsys, argv):
    code = main(argv)
    return code, capsys.readouterr()


def test_cli_egfr(capsys):
    code, out = run(capsys, ["egfr", "--scr", "1.0", "--age", "50", "--sex", "M", "--q", "eu"])
    assert code == 0 and json.loads(out.out)["egfr"] == pytest.approx(86.1)
    code, out = run(capsys, ["egfr", "--scr", "88.4", "--units", "umol", "--age", "50", "--sex", "M",
                             "--equation", "ckdepi2021"])
    assert json.loads(out.out)["egfr"] == pytest.approx(91.7)
    code, out = run(capsys, ["egfr", "--scr", "-1", "--age", "50", "--sex", "M"])
    assert code == 2 and "error" in out.err


def test_cli_percentile_and_table(capsys):
    code, out = run(capsys, ["percentile", "--egfr", "60", "--age", "70", "--sex", "F"])
    res = json.loads(out.out)
    assert code == 0 and 0 < res["percentile"] < 50 and res["p2_5"] < res["median"]
    code, out = run(capsys, ["percentile", "--scr", "0.8", "--age", "40", "--sex", "M", "--model", "normal"])
    assert code == 0
    with pytest.raises(SystemExit):  # LMS is not bundled
        main(["percentile", "--egfr", "60", "--age", "50", "--sex", "F", "--model", "lms"])
    with pytest.raises(SystemExit):
        main(["percentile", "--egfr", "60", "--age", "90", "--sex", "F"])
    with pytest.raises(SystemExit):
        main(["percentile", "--age", "50", "--sex", "F"])
    with pytest.raises(SystemExit):
        main(["percentile", "--scr", "1", "--q", "eu", "--age", "50", "--sex", "F"])
    code, out = run(capsys, ["table", "--sex", "M", "--ages", "30,70"])
    lines = out.out.strip().splitlines()
    assert lines[0].startswith("age,") and len(lines) == 3


def test_cli_fit(tmp_path, capsys):
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"age": rng.uniform(20, 80, n), "sex": rng.choice(["M", "F"], n)})
    df["egfr"] = 100 - 0.5 * df["age"].clip(40) + rng.normal(0, 10, n) + 20
    f = tmp_path / "d.csv"
    df.to_csv(f, index=False)
    out = tmp_path / "ref.json"
    code, _ = run(capsys, ["fit", "--csv", str(f), "--out", str(out)])
    assert code == 0 and set(json.load(open(out))["models"]) == {"M", "F"}
    code, o = run(capsys, ["percentile", "--egfr", "80", "--age", "50", "--sex", "M", "--reference", str(out)])
    assert code == 0
    with pytest.raises(SystemExit):
        main(["fit", "--csv", str(f), "--value-col", "nope", "--out", str(out)])


@pytest.mark.parametrize("argv", [
    ["egfr", "--age", "55", "--sex", "F"],                                   # missing --scr
    ["egfr", "--scr", "80", "--age", "55", "--sex", "F"],                    # umol typed as mg/dL
    ["egfr", "--scr", "0.9", "--units", "umol", "--age", "55", "--sex", "F"],
    ["egfr", "--scr", "nan", "--age", "55", "--sex", "F"],
    ["percentile", "--egfr", "nan", "--age", "55", "--sex", "F"],
    ["percentile", "--egfr", "60", "--scr", "1", "--age", "55", "--sex", "F"],
    ["percentile", "--egfr", "60", "--age", "55", "--sex", "F", "--reference", "/nonexistent.json"],
    ["table", "--sex", "M", "--ages", "10,50"],
    ["table", "--sex", "M", "--percentiles", "0.5"],
    ["fit", "--csv", "/nonexistent.csv", "--out", "x.json"],
])
def test_cli_clean_errors(argv, capsys):
    try:
        code = main(argv)
    except SystemExit as exc:
        code = exc.code
    assert code not in (0, None)
    assert "Traceback" not in capsys.readouterr().err


def test_cli_qr_edges_and_sex_codes(tmp_path, capsys):
    code, out = run(capsys, ["percentile", "--egfr", "5", "--age", "50", "--sex", "M"])
    assert json.loads(out.out)["percentile"] == "<1"
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({"age": rng.uniform(30, 60, n), "sex": rng.choice([1, 2], n)})
    df["egfr"] = 110 - 0.4 * df["age"] + rng.normal(0, 10, n)
    f = tmp_path / "d.csv"
    df.to_csv(f, index=False)
    ref = tmp_path / "r.json"
    code, out = run(capsys, ["fit", "--csv", str(f), "--out", str(ref)])
    res = json.loads(out.out)
    assert code == 0 and res["sexes"] == ["F", "M"] and 30 <= res["age_range"][0] < 31
    with pytest.raises(SystemExit):  # outside the user reference's age range
        main(["percentile", "--egfr", "80", "--age", "70", "--sex", "M", "--reference", str(ref)])
