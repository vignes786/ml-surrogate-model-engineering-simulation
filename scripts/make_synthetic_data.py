"""Generate a SYNTHETIC dataset with the same layout as the real IGSM sweep.

The real dataset (10,000 configurations from an IGSM geometry model, Lacevic 2025)
is not public, so this script lets anyone run the pipeline end to end.

The curves are made-up smooth shapes driven by the 9 inputs. They are NOT real
screw machine physics, so results on this data will not match the dissertation.

Layout of each row (6,409 columns):
    9 scalar inputs | 1600 LP angles | 1600 LP areas | 1600 HP angles | 1600 HP areas

Usage:
    python scripts/make_synthetic_data.py --n 1000 --out data/synthetic_igsm_sample.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

S = 1600


def make_dataset(n, seed=42):
    rng = np.random.default_rng(seed)

    # 9 scalar inputs, sampled within the ranges used in the dissertation (Table 1)
    n1 = rng.integers(2, 8, n).astype(float)        # main rotor lobes [2, 7]
    lam = rng.uniform(1.01, 10.0, n)                 # pin-generation parameter
    sigma = rng.uniform(0.10, 0.99, n)               # pin-generation parameter
    wrap = rng.uniform(100.0, 500.0, n)              # main rotor wrap angle [deg]
    vi = rng.uniform(1.5, 10.0, n)                   # built-in volume index
    wrap_norm = wrap / 500.0                         # normalised wrap angle
    wc_start = np.radians(rng.uniform(20.0, 60.0, n))   # LP window start [rad]
    wc_end = np.radians(rng.uniform(280.0, 330.0, n))   # LP window end [rad]
    wc_area = 1e-3 * (0.5 + sigma) * (1 + 0.05 * n1)    # max chamber area [m^2]

    X = np.column_stack([n1, lam, sigma, wrap, vi, wrap_norm, wc_start, wc_end, wc_area])

    # LP curve: smooth single hump inside [wc_start, wc_end]
    phi_lp = np.linspace(0.0, 2 * np.pi, S)
    lp = np.zeros((n, S))
    for i in range(n):
        t = (phi_lp - wc_start[i]) / (wc_end[i] - wc_start[i])
        inside = (t >= 0) & (t <= 1)
        skew = 1.5 + 0.1 * lam[i]
        shape = np.zeros(S)
        shape[inside] = (t[inside] ** skew) * ((1 - t[inside]) ** 1.5)
        shape /= shape.max() + 1e-12
        lp[i] = wc_area[i] * (0.6 + 0.3 * sigma[i]) * shape

    # HP curve: narrow peak whose position depends on the volume index
    phi_hp = np.linspace(4.0, 6.5, S)
    hp = np.zeros((n, S))
    for i in range(n):
        centre = 5.0 + 0.05 * vi[i]
        width = 0.08 + 0.04 * wrap_norm[i]
        hp[i] = wc_area[i] * 0.3 * np.exp(-0.5 * ((phi_hp - centre) / width) ** 2)

    noise = rng.normal(0, 1e-7, lp.shape)
    lp = np.clip(lp + noise, 0, None)

    cols = (["N1", "lambda", "sigma", "wrap_deg", "VI", "wrap_norm",
             "wc_start", "wc_end", "wc_area_max"]
            + [f"phi_lp_{j}" for j in range(S)] + [f"lp_{j}" for j in range(S)]
            + [f"phi_hp_{j}" for j in range(S)] + [f"hp_{j}" for j in range(S)])
    data = np.hstack([X, np.tile(phi_lp, (n, 1)), lp, np.tile(phi_hp, (n, 1)), hp])
    return pd.DataFrame(data, columns=cols)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="number of configurations")
    ap.add_argument("--out", default="data/synthetic_igsm_sample.csv")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df = make_dataset(a.n, a.seed)
    df.to_csv(a.out, index=False, float_format="%.6g")
    print(f"Wrote {df.shape[0]} synthetic configurations x {df.shape[1]} columns to {a.out}")
