"""Download the NHANES 2001-2016 and 2017-March 2020 (pre-pandemic) files used by egfrref into data/raw/.

Data source: National Center for Health Statistics (NCHS), Centers for Disease Control and Prevention,
National Health and Nutrition Examination Survey (https://www.cdc.gov/nchs/nhanes/). NHANES public-use files
are US government works in the public domain; please cite NCHS and follow the NCHS data-use restrictions
(no attempt to identify participants). The files are downloaded on demand and never redistributed here.
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
#: cycle letter -> (first survey year, prefix/suffix style)
CYCLES = {"B": 2001, "C": 2003, "D": 2005, "E": 2007, "F": 2009, "G": 2011, "H": 2013, "I": 2015, "P": 2017}
GENERIC = ("DEMO", "BIOPRO", "ALB_CR", "MCQ", "BPQ", "DIQ", "KIQ_U", "SMQ", "BMX", "RXQ_RX")
#: early cycles used laboratory file numbers instead of names
EARLY = {"BIOPRO": "L40", "ALB_CR": "L16"}


def file_name(generic: str, letter: str) -> str:
    """Return the NHANES file stem for a generic file name and cycle letter."""
    if letter == "P":
        return f"P_{generic}"
    stem = EARLY.get(generic, generic) if letter in ("B", "C") else generic
    return f"{stem}_{letter}"


def main(out: str = "data/raw") -> int:
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    for letter, year in CYCLES.items():
        for generic in GENERIC:
            name = file_name(generic, letter)
            target = dest / f"{name}.xpt"
            if target.exists() and target.stat().st_size > 0:
                print(f"cached  {target}")
                continue
            url = BASE.format(year=year, name=name)
            print(f"fetch   {url}", flush=True)
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=300) as r:
                        data = r.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(5)
            if not data.startswith(b"HEADER RECORD"):
                raise RuntimeError(f"not an XPT file: {url}")
            tmp = target.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(target)
    print("NHANES files ready (public domain, CDC/NCHS).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
