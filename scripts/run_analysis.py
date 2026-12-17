"""Reproduce every number and figure in the README.

    python scripts/run_analysis.py            # writes results/ (override with ROUGHVOL_OUT)

Optional: set ROUGHVOL_DATA=path/to/daily_rv.csv (columns date, rv) to add a real-data section.
"""

import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from roughvol.data import load_log_vol  # noqa: E402
from roughvol.fbm import simulate_fbm  # noqa: E402
from roughvol.forecast import evaluate_forecasts, simulate_fou  # noqa: E402
from roughvol.rbergomi import atm_skew, fit_skew_exponent, simulate_terminal, smile  # noqa: E402
from roughvol.roughness import estimate_all, mean_estimates  # noqa: E402

OUT = Path(os.environ.get("ROUGHVOL_OUT", "results"))
OUT.mkdir(parents=True, exist_ok=True)
FAST = os.environ.get("ROUGHVOL_FAST") == "1"  # smaller runs for the CI smoke test
results = {}
t0 = time.time()

# 1. Measuring roughness: estimators on simulated paths with known H, clean and noisy -------------------
HS = [0.1, 0.2, 0.3, 0.5, 0.7]
NOISE = 0.3
rows = []
for H in HS:
    x = np.stack([simulate_fou(2500, H, kappa=0.003, nu=0.3, mu=-4.5, rng=s) for s in range(10 if FAST else 40)])
    noisy = x + np.random.default_rng(7).standard_normal(x.shape) * NOISE
    rows.append({"H": H, "clean": mean_estimates(x), "noisy": mean_estimates(noisy)})
results["roughness"] = {"noise_sd": NOISE, "rows": rows}
print("roughness done", round(time.time() - t0, 1), "s")

# 2. Rough Bergomi smile and skew term structure -------------------------------------------------------
N_STEPS, IDX = 100, [5, 10, 20, 40, 80, 100]
TS = np.array(IDX) / N_STEPS
N_PATHS = 20000 if FAST else 200000
bergomi = {}
for H in (0.1, 0.25, 0.5):
    s_T = simulate_terminal(H, eta=1.9, rho=-0.9, xi0=0.235**2, n=N_STEPS, T=1.0, maturity_idx=IDX, n_paths=N_PATHS, seed=11)
    skews = [atm_skew(s_T[:, i], T) for i, T in enumerate(TS)]
    bergomi[H] = {
        "skew": skews,
        "exponent": fit_skew_exponent(TS, skews),
        "smile_T0.1": smile(s_T[:, 1], TS[1], np.linspace(-0.15, 0.15, 7)).tolist(),
    }
results["rbergomi"] = {"maturities": TS.tolist(), "params": {"eta": 1.9, "rho": -0.9, "xi0": 0.235**2}, "n_paths": N_PATHS, "by_H": bergomi}
print("rbergomi done", round(time.time() - t0, 1), "s")

# 3. Forecasting log-vol: naive / AR / HAR / RFSV, with and without measurement noise ----------------
H_TRUE, N_OBS, N_SEEDS = 0.15, 3000, 6 if FAST else 20
forecast = {}
for noise in (0.0, NOISE):
    acc = {}
    for seed in range(N_SEEDS):
        x = simulate_fou(N_OBS, H_TRUE, kappa=0.003, nu=0.3, mu=-4.5, rng=seed)
        y = x + np.random.default_rng(1000 + seed).standard_normal(N_OBS) * noise
        for h in (1, 5, 22):
            for name, mse in evaluate_forecasts(y, h, H_TRUE, target=x).items():
                acc.setdefault(h, {}).setdefault(name, []).append(mse)
    forecast[str(noise)] = {str(h): {k: float(np.mean(v)) for k, v in d.items()} for h, d in acc.items()}
results["forecast"] = {"H": H_TRUE, "n_obs": N_OBS, "n_seeds": N_SEEDS, "by_noise": forecast}
print("forecast done", round(time.time() - t0, 1), "s")

# 4. Optional real data ------------------------------------------------------------------------------
data_path = os.environ.get("ROUGHVOL_DATA")
if data_path:
    x = load_log_vol(data_path).to_numpy()
    real = {"n_obs": len(x), "hurst": estimate_all(x)}
    for h in (1, 5, 22):
        real[f"forecast_h{h}"] = evaluate_forecasts(x, h, real["hurst"]["scaling"])
    results["real_data"] = real

(OUT / "results.json").write_text(json.dumps(results, indent=2))

# Figures ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(HS, HS, "k--", label="truth")
for key, style in (("clean", "o-"), ("noisy", "s-")):
    ax.plot(HS, [r[key]["scaling"] for r in rows], style, label=f"{key} proxy")
ax.set_xlabel("true H"); ax.set_ylabel("estimated H"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "hurst_recovery.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 4))
for H, d in bergomi.items():
    ax.loglog(TS, np.abs(d["skew"]), "o-", label=f"H={H}: slope {d['exponent']:.2f} (theory {H - 0.5:.2f})")
ax.set_xlabel("maturity T (years)"); ax.set_ylabel("|ATM skew|"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(OUT / "skew_term_structure.png", dpi=140); plt.close(fig)

path = simulate_fbm(1000, 0.1, T=1000, rng=1)[0]
smooth = simulate_fbm(1000, 0.5, T=1000, rng=1)[0]
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(path / path.std(), label="H = 0.1"); ax.plot(smooth / smooth.std(), label="H = 0.5")
ax.set_xlabel("t"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "paths.png", dpi=140); plt.close(fig)
print("all done", round(time.time() - t0, 1), "s")
