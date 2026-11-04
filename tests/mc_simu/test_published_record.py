"""The published scorecard must still reproduce from the frozen campaign record.

Runs verify_scorecard.py (the script readers are told to run) and checks the
headline figures. Fails if anyone regenerates data/mc_simu/ with newer code.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_published_scorecard_reproduces():
    out = subprocess.run([sys.executable, str(ROOT / "verify_scorecard.py")],
                         capture_output=True, text=True, check=True).stdout
    out = re.sub(r"[ \t]+", " ", out)
    for line in [
        "Spain 19.11 16.45 17.35 16.23",          # champion market, 10 June
        "champion: Spain",
        "Spain 43.92 40.03 yes",                  # semifinal reach, 10 June
        "France 39.64 37.33 yes",
        "England 34.47 31.04 yes",
        "Argentina 32.01 27.44 yes",
        "-> 4 of 4 reached the semifinals",
        "GROUP STAGE n=72",
        "outcome hit rate 63.9%",
        "multiclass Brier 0.514",
        "ties called correctly 25 of 31 (80.6%)",
        "two-way Brier 0.156",
    ]:
        assert line in out, f"published figure no longer reproduces: {line!r}"
