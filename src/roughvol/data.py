"""Loading a realized-variance series from a CSV file supplied by the user.

No market data is bundled or downloaded. Any daily realized-variance estimate works, for example
5-minute realized variance of an equity index, as long as the file has a date column and a
variance column (daily variance, not annualised volatility).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_log_vol(path: str, date_col: str = "date", var_col: str = "rv") -> pd.Series:
    """Read a CSV and return x_t = log(sigma_t) = 0.5 * log(daily variance), indexed by date."""
    df = pd.read_csv(path, parse_dates=[date_col]).sort_values(date_col)
    var = pd.to_numeric(df[var_col], errors="coerce")
    ok = var > 0
    return pd.Series(0.5 * np.log(var[ok].to_numpy()), index=df.loc[ok, date_col].to_numpy(), name="log_vol")
