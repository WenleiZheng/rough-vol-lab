import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from roughvol.data import load_log_vol
from roughvol.forecast import simulate_fou

ROOT = Path(__file__).resolve().parents[1]


def test_loader_drops_bad_rows_and_sorts(tmp_path):
    f = tmp_path / "rv.csv"
    pd.DataFrame({"date": ["2020-01-03", "2020-01-01", "2020-01-02"], "rv": [4e-4, 1e-4, -1.0]}).to_csv(f, index=False)
    s = load_log_vol(str(f))
    assert len(s) == 2
    assert s.iloc[0] == np.log(1e-2) and s.iloc[1] == np.log(2e-2)


def test_end_to_end_with_real_data_section(tmp_path):
    x = simulate_fou(800, 0.15, kappa=0.003, nu=0.3, mu=-4.5, rng=3)
    f = tmp_path / "rv.csv"
    pd.DataFrame({"date": pd.bdate_range("2015-01-01", periods=800), "rv": np.exp(2 * x)}).to_csv(f, index=False)
    env = dict(os.environ, ROUGHVOL_OUT=str(tmp_path / "out"), ROUGHVOL_FAST="1", ROUGHVOL_DATA=str(f), MPLBACKEND="Agg")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_analysis.py")], check=True, env=env, cwd=ROOT)
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    assert set(res) == {"roughness", "rbergomi", "forecast", "real_data"}
    assert abs(res["real_data"]["hurst"]["scaling"] - 0.15) < 0.06
    assert all((tmp_path / "out" / n).exists() for n in ("hurst_recovery.png", "skew_term_structure.png", "paths.png"))
    # Rough models: the skew exponent is H - 1/2, much more negative at H=0.1 than at H=0.5
    ex = {k: v["exponent"] for k, v in res["rbergomi"]["by_H"].items()}
    assert ex["0.1"] < ex["0.5"] - 0.1
