# IGSM Port Flow Area Surrogate Models
# EG3000 Individual Project - Vigneswaran Vimal Kumar
# City St George's, University of London, 2025-2026
#
# Trains and compares three ML surrogate models that replace a slow
# polygon-based geometry calculation of port flow area curves:
#   A. Pointwise MLP (with and without Savitzky-Golay smoothing)
#   B. PCA-compressed Ridge regression
#   C. PCA-compressed MLP
#
# Usage:
#   python src/surrogate_models.py                      # LP port, default data path
#   python src/surrogate_models.py --target HP
#   python src/surrogate_models.py --csv data/synthetic_igsm_sample.csv --no-show

import argparse
import os
import time

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────
parser = argparse.ArgumentParser(description="IGSM port flow area surrogate models")
parser.add_argument("--csv", default="data/igsm_sweep_matrix_lp_hp_fixed.csv",
                    help="path to the sweep dataset CSV")
parser.add_argument("--target", default="LP", choices=["LP", "HP"],
                    help="which port curve to model")
parser.add_argument("--out", default="outputs", help="folder for results and plots")
parser.add_argument("--no-show", action="store_true",
                    help="save plots without opening pop-up windows")
args = parser.parse_args()

if args.no_show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CSV_NAME = args.csv
TARGET = args.target
OUT_DIR = args.out
os.makedirs(OUT_DIR, exist_ok=True)

P = 9              # number of parameter columns
S = 1600           # number of angle points per curve
TEST_SIZE = 0.2
RANDOM_STATE = 42
PW_HIDDEN = (256, 256, 128)
PW_MAX_ITER = 500
SAVGOL_WINDOW = 31
SAVGOL_POLY = 3
N_PCA = 80
PCA_MLP_HIDDEN = (256, 256)
PCA_MLP_MAX_ITER = 800
CAP_QUANTILE = 0.999
OPEN_FRAC = 0.01
N_PLOTS = 3
RESULTS_CSV = os.path.join(OUT_DIR, f"results_{TARGET.lower()}_wc_norm_fixed.csv")
RESULTS_TXT = os.path.join(OUT_DIR, f"results_{TARGET.lower()}_summary.txt")

print("Outputs will be saved to:", os.path.abspath(OUT_DIR))


# ─────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────
def get_blocks(P=9, S=1600):
    phi_lp_cols = list(range(P, P + S))
    lp_cols = list(range(P + S, P + 2 * S))
    phi_hp_cols = list(range(P + 2 * S, P + 3 * S))
    hp_cols = list(range(P + 3 * S, P + 4 * S))
    return phi_lp_cols, lp_cols, phi_hp_cols, hp_cols


def to_degrees_if_radians_array(x):
    x = np.asarray(x, dtype=float)
    if np.nanmax(np.abs(x)) <= 10.0:
        return np.degrees(x)
    return x


def to_deg_safe(v):
    v = np.asarray(v, dtype=float)
    return np.where(np.abs(v) <= (2 * np.pi + 0.1), np.degrees(v), v)


def shift_hp_for_plot(phi_lp_deg, phi_hp_deg):
    if np.nanmean(phi_hp_deg) < np.nanmean(phi_lp_deg):
        return phi_hp_deg + 360.0
    return phi_hp_deg


def cap_outliers(Y_phys, q=0.999):
    pos = Y_phys[Y_phys > 0]
    if pos.size == 0:
        return Y_phys, None
    cap = np.quantile(pos, q)
    return np.clip(Y_phys, 0.0, cap), cap


def sort_by_phi(phi_deg, Y):
    idx = np.argsort(phi_deg)
    return phi_deg[idx], Y[:, idx], idx


def time_ms(fn, n_runs=200):
    t0 = time.perf_counter()
    for _ in range(n_runs):
        fn()
    return (time.perf_counter() - t0) / n_runs * 1000.0


def auc_trapz(phi_deg, y):
    return float(np.trapezoid(np.asarray(y, float), np.asarray(phi_deg, float)))


def smooth_savgol(y, window=31, poly=3):
    y = np.asarray(y, float)
    w = int(window)
    if w % 2 == 0:
        w += 1
    w = max(w, poly + 2 + ((poly + 2) % 2))
    ys = savgol_filter(y, window_length=w, polyorder=poly, mode="interp")
    return np.clip(ys, 0.0, None)


def open_mask_threshold(y, frac=0.01):
    y = np.asarray(y, float)
    peak = float(np.max(y))
    if peak <= 0:
        return np.zeros_like(y, dtype=bool)
    return y >= frac * peak


def get_window_mask(phi_deg, y_phys, target, wc_start_deg=None, wc_end_deg=None, frac=0.01):
    phi = np.asarray(phi_deg, float)
    if target.upper() == "LP":
        if wc_start_deg is not None and wc_end_deg is not None:
            mask = (phi >= wc_start_deg) & (phi <= wc_end_deg)
            if np.count_nonzero(mask) >= 10:
                return mask
            print(f"  [WARN] LP window mask empty "
                  f"(wc_start={wc_start_deg:.3f}, wc_end={wc_end_deg:.3f}, "
                  f"phi range {phi.min():.3f}-{phi.max():.3f}). "
                  f"Falling back to threshold mask.")
        return open_mask_threshold(y_phys, frac=frac)
    m = open_mask_threshold(y_phys, frac=frac)
    if np.count_nonzero(m) < 10:
        return m
    idx = np.where(m)[0]
    m2 = np.zeros_like(m, dtype=bool)
    m2[idx[0]:idx[-1] + 1] = True
    return m2


def per_sample_metrics(phi_deg, y_true_phys, y_pred_phys, window_mask):
    yt = np.asarray(y_true_phys, float)
    yp = np.asarray(y_pred_phys, float)
    m = np.asarray(window_mask, bool)
    rmse_all = float(np.sqrt(np.mean((yp - yt) ** 2)))
    mae_all = float(np.mean(np.abs(yp - yt)))
    if np.count_nonzero(m) >= 10:
        err = yp[m] - yt[m]
        rmse_win = float(np.sqrt(np.mean(err ** 2)))
        mae_win = float(np.mean(np.abs(err)))
        max_win = float(np.max(np.abs(err)))
        peak_true = float(np.max(yt[m])) + 1e-12
        max_win_pct = float(100.0 * max_win / peak_true)
        idx_w = np.where(m)[0]
        i_true = int(idx_w[np.argmax(yt[idx_w])])
        i_pred = int(np.argmax(yp))
        peak_phi_err = float(phi_deg[i_pred] - phi_deg[i_true])
        peak_err_pct = float(100.0 * (yp[i_pred] - yt[i_true]) / (yt[i_true] + 1e-12))
        auc_true = auc_trapz(phi_deg[m], yt[m])
        auc_pred = auc_trapz(phi_deg[m], yp[m])
        auc_err_pct = float(100.0 * (auc_pred - auc_true) / (auc_true + 1e-12))
    else:
        rmse_win = mae_win = max_win = max_win_pct = np.nan
        peak_phi_err = peak_err_pct = auc_err_pct = np.nan
    return {
        "RMSE_all": rmse_all,
        "MAE_all": mae_all,
        "RMSE_window": rmse_win,
        "MAE_window": mae_win,
        "MaxErr_window": max_win,
        "MaxErrPct_window": max_win_pct,
        "PeakErrPct_window": peak_err_pct,
        "PeakPhiErr_deg_window": peak_phi_err,
        "AUC_err_pct_window": auc_err_pct,
    }


def summarise_metrics(rows):
    dfm = pd.DataFrame(rows)
    out = {}
    for c in dfm.columns:
        out[c + "_mean"] = float(dfm[c].mean(skipna=True))
        out[c + "_std"] = float(dfm[c].std(skipna=True))
    return out


# ─────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────
print(f"\nLoading {CSV_NAME} ...")
df = pd.read_csv(CSV_NAME)
assert df.shape[1] >= P + 4 * S, f"CSV has {df.shape[1]} cols, expected >= {P + 4 * S}"

phi_lp_cols, lp_cols, phi_hp_cols, hp_cols = get_blocks(P, S)
X = df.iloc[:, 0:P].to_numpy(float)

wc_start_col = "wc_start" if "wc_start" in df.columns else None
wc_end_col = "wc_end" if "wc_end" in df.columns else None
wc_area_col = "wc_area_max" if "wc_area_max" in df.columns else None
wc_start = df[wc_start_col].to_numpy(float) if wc_start_col else X[:, 6]
wc_end = df[wc_end_col].to_numpy(float) if wc_end_col else X[:, 7]
wc_area_max = df[wc_area_col].to_numpy(float) if wc_area_col else X[:, 8]
wc_start_deg = to_deg_safe(wc_start)
wc_end_deg = to_deg_safe(wc_end)

if TARGET.upper() == "LP":
    Y_phys = df.iloc[:, lp_cols].to_numpy(float)
    phi = df.iloc[0, phi_lp_cols].to_numpy(float)
    phi_deg = to_degrees_if_radians_array(phi)
else:
    Y_phys = df.iloc[:, hp_cols].to_numpy(float)
    phi_lp_deg = to_degrees_if_radians_array(df.iloc[0, phi_lp_cols].to_numpy(float))
    phi_hp_deg = to_degrees_if_radians_array(df.iloc[0, phi_hp_cols].to_numpy(float))
    phi_deg = shift_hp_for_plot(phi_lp_deg, phi_hp_deg)
    wc_start_deg = None
    wc_end_deg = None

Y_phys, cap = cap_outliers(Y_phys, CAP_QUANTILE)
if cap is not None:
    print(f"[Data] Outlier cap (q={CAP_QUANTILE}): {cap:.6g}")
phi_deg, Y_phys, sort_idx = sort_by_phi(phi_deg, Y_phys)

# ── Diagnostics ──────────────────────────
print("\n=== DIAGNOSTIC: angle & window check ===")
print(f"  phi_deg range : {phi_deg.min():.4f} to {phi_deg.max():.4f} deg")
if wc_start_deg is not None:
    print(f"  wc_start_deg  : min={wc_start_deg.min():.4f} max={wc_start_deg.max():.4f}")
    print(f"  wc_end_deg    : min={wc_end_deg.min():.4f} max={wc_end_deg.max():.4f}")
    for _i in range(min(3, X.shape[0])):
        _m = (phi_deg >= wc_start_deg[_i]) & (phi_deg <= wc_end_deg[_i])
        print(f"  Sample {_i}: wc_start={wc_start_deg[_i]:.4f} "
              f"wc_end={wc_end_deg[_i]:.4f} mask hits={np.count_nonzero(_m)}")
print("=" * 45 + "\n")

# Normalise each curve by its maximum working chamber area
wc_area_max = np.clip(wc_area_max, 1e-12, None)
Y_nd = Y_phys / wc_area_max[:, None]
print(f"[Data] X={X.shape} Y_phys={Y_phys.shape} Y_nd={Y_nd.shape}")

# ─────────────────────────────────────────
# TRAIN / TEST SPLIT
# ─────────────────────────────────────────
idx_all = np.arange(X.shape[0])
idx_train, idx_test = train_test_split(
    idx_all, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True
)
X_train, X_test = X[idx_train], X[idx_test]
Y_train_nd, Y_test_nd = Y_nd[idx_train], Y_nd[idx_test]
Y_test_phys = Y_phys[idx_test]
wc_area_test = wc_area_max[idx_test]
if TARGET.upper() == "LP" and wc_start_deg is not None:
    wc_start_test = wc_start_deg[idx_test]
    wc_end_test = wc_end_deg[idx_test]
else:
    wc_start_test = None
    wc_end_test = None

# Scalers are fitted on the training set only (no data leakage)
x_scaler = StandardScaler()
X_train_s = x_scaler.fit_transform(X_train)
X_test_s = x_scaler.transform(X_test)
y_scaler = StandardScaler()
Y_train_s = y_scaler.fit_transform(Y_train_nd)
Y_test_s = y_scaler.transform(Y_test_nd)
print("\n[Note] Training on non-dimensional curves (A / wc_area_max).")
print("[Note] Metrics and plots in PHYSICAL units after back-scaling.\n")

# ─────────────────────────────────────────
# MODEL A: Pointwise MLP
# ─────────────────────────────────────────
print("[Train] Pointwise MLP ...")
pw = MLPRegressor(
    hidden_layer_sizes=PW_HIDDEN,
    activation="relu",
    solver="adam",
    alpha=1e-4,
    learning_rate_init=5e-4,
    max_iter=PW_MAX_ITER,
    random_state=RANDOM_STATE,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=25,
    verbose=False,
)
t0 = time.perf_counter()
pw.fit(X_train_s, Y_train_s)
t_pw_train = (time.perf_counter() - t0) * 1000.0
print(f"  Done. ({t_pw_train:.0f} ms)")

Y_pred_pw_s = pw.predict(X_test_s)
Y_pred_pw_nd = y_scaler.inverse_transform(Y_pred_pw_s)
Y_pred_pw_phys = Y_pred_pw_nd * wc_area_test[:, None]
Y_pred_pw_smooth = np.array([
    smooth_savgol(y, SAVGOL_WINDOW, SAVGOL_POLY) for y in Y_pred_pw_phys
])

# ─────────────────────────────────────────
# PCA
# ─────────────────────────────────────────
print("\n[PCA] Fitting ...")
n_pca = min(N_PCA, Y_train_nd.shape[0], Y_train_nd.shape[1])
pca = PCA(n_components=n_pca, random_state=RANDOM_STATE)
t0 = time.perf_counter()
Z_train = pca.fit_transform(Y_train_nd)
t_pca_fit = (time.perf_counter() - t0) * 1000.0
Z_test = pca.transform(Y_test_nd)
explained = float(np.sum(pca.explained_variance_ratio_))
print(f"  components={n_pca} cumulative variance={explained:.4f} ({t_pca_fit:.0f} ms)")

z_scaler = StandardScaler()
Z_train_s = z_scaler.fit_transform(Z_train)
Z_test_s = z_scaler.transform(Z_test)

# ─────────────────────────────────────────
# MODEL B: PCA -> Ridge
# ─────────────────────────────────────────
print("\n[Train] PCA -> Ridge (GridSearchCV) ...")
ridge_cv = GridSearchCV(
    Ridge(random_state=RANDOM_STATE),
    {"alpha": np.logspace(-6, 2, 9)},
    cv=3,
    n_jobs=1,  # n_jobs=1 avoids a Windows joblib ValueError
)
t0 = time.perf_counter()
ridge_cv.fit(X_train_s, Z_train_s)
t_ridge_train = (time.perf_counter() - t0) * 1000.0
print(f"  Done. Best alpha={ridge_cv.best_params_['alpha']:.2e} ({t_ridge_train:.0f} ms)")

Z_pred_ridge_s = ridge_cv.predict(X_test_s)
Z_pred_ridge = z_scaler.inverse_transform(Z_pred_ridge_s)
Y_pred_ridge_nd = pca.inverse_transform(Z_pred_ridge)
Y_pred_ridge_phys = Y_pred_ridge_nd * wc_area_test[:, None]

# ─────────────────────────────────────────
# MODEL C: PCA -> MLP
# ─────────────────────────────────────────
print("\n[Train] PCA -> MLP ...")
pca_mlp = MLPRegressor(
    hidden_layer_sizes=PCA_MLP_HIDDEN,
    activation="relu",
    solver="adam",
    alpha=1e-4,
    learning_rate_init=5e-4,
    max_iter=PCA_MLP_MAX_ITER,
    random_state=RANDOM_STATE,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=30,
    verbose=False,
)
t0 = time.perf_counter()
pca_mlp.fit(X_train_s, Z_train_s)
t_pca_mlp_train = (time.perf_counter() - t0) * 1000.0
print(f"  Done. ({t_pca_mlp_train:.0f} ms)")

Z_pred_mlp_s = pca_mlp.predict(X_test_s)
Z_pred_mlp = z_scaler.inverse_transform(Z_pred_mlp_s)
Y_pred_pca_mlp_nd = pca.inverse_transform(Z_pred_mlp)
Y_pred_pca_mlp_phys = Y_pred_pca_mlp_nd * wc_area_test[:, None]

# ─────────────────────────────────────────
# SPEED METRICS
# Each model is timed on one call over the whole test batch.
# The PCA inverse transform is timed on a single curve.
# ─────────────────────────────────────────
print("\n[Speed] Benchmarking inference ...")
n_test = X_test_s.shape[0]
t_pw_pred = time_ms(lambda: pw.predict(X_test_s), n_runs=50)
t_ridge_pred = time_ms(lambda: ridge_cv.predict(X_test_s), n_runs=200)
t_pcamlp_pred = time_ms(lambda: pca_mlp.predict(X_test_s), n_runs=200)
t_pca_inv = time_ms(lambda: pca.inverse_transform(Z_test[:1]), n_runs=2000)

# ─────────────────────────────────────────
# ACCURACY METRICS
# ─────────────────────────────────────────
models_phys = {
    "Pointwise MLP (raw)": Y_pred_pw_phys,
    "Pointwise MLP + SavGol": Y_pred_pw_smooth,
    f"PCA{n_pca} -> Ridge": Y_pred_ridge_phys,
    f"PCA{n_pca} -> MLP": Y_pred_pca_mlp_phys,
}
speed_lookup = {
    "Pointwise MLP (raw)": t_pw_pred,
    "Pointwise MLP + SavGol": t_pw_pred,
    f"PCA{n_pca} -> Ridge": t_ridge_pred + t_pca_inv,
    f"PCA{n_pca} -> MLP": t_pcamlp_pred + t_pca_inv,
}

summary_rows = []
for name, Yp_phys in models_phys.items():
    rows = []
    for i in range(Y_test_phys.shape[0]):
        if TARGET.upper() == "LP":
            m = get_window_mask(
                phi_deg, Y_test_phys[i], "LP",
                wc_start_test[i] if wc_start_test is not None else None,
                wc_end_test[i] if wc_end_test is not None else None,
                frac=OPEN_FRAC,
            )
        else:
            m = get_window_mask(phi_deg, Y_test_phys[i], "HP", None, None, frac=OPEN_FRAC)
        rows.append(per_sample_metrics(phi_deg, Y_test_phys[i], Yp_phys[i], m))
    summ = summarise_metrics(rows)
    summ["Model"] = name
    summ["Total_ms_per_call"] = speed_lookup[name]
    summ["PCA_explained_var_sum"] = explained
    summary_rows.append(summ)

results_df = pd.DataFrame(summary_rows)
results_df.to_csv(RESULTS_CSV, index=False)

# ─────────────────────────────────────────
# CLEAN SUMMARY TABLE
# ─────────────────────────────────────────
SEP = "=" * 96
sep2 = "-" * 96
lines = []
lines.append(SEP)
lines.append(f"  RESULTS SUMMARY | Target: {TARGET} | PCA components: {n_pca}")
lines.append(f"  Dataset: {CSV_NAME} | Test split: {int(TEST_SIZE * 100)}% "
             f"({n_test} configurations) | PCA variance explained: {explained:.4f}")
lines.append(SEP)

lines.append("\n  TRAINING TIMES")
lines.append(sep2)
lines.append(f"  {'Model':<35} {'Train time':>15}")
lines.append(sep2)
lines.append(f"  {'Pointwise MLP':<35} {t_pw_train:>13.1f} ms")
lines.append(f"  {'PCA fit':<35} {t_pca_fit:>13.1f} ms")
lines.append(f"  {'PCA -> Ridge (CV)':<35} {t_ridge_train:>13.1f} ms")
lines.append(f"  {'PCA -> MLP':<35} {t_pca_mlp_train:>13.1f} ms")

lines.append(f"\n  INFERENCE SPEEDS (one call = whole test batch of {n_test} configurations)")
lines.append(sep2)
lines.append(f"  {'Model':<35} {'Pred (ms/call)':>16} {'Total (ms/call)':>18} {'Per config (ms)':>18}")
lines.append(sep2)
lines.append(f"  {'Pointwise MLP':<35} {t_pw_pred:>16.3f} {t_pw_pred:>18.3f} "
             f"{t_pw_pred / n_test:>18.5f}")
lines.append(f"  {'PCA -> Ridge':<35} {t_ridge_pred:>16.3f} {t_ridge_pred + t_pca_inv:>18.4f} "
             f"{t_ridge_pred / n_test + t_pca_inv:>18.5f}")
lines.append(f"  {'PCA -> MLP':<35} {t_pcamlp_pred:>16.3f} {t_pcamlp_pred + t_pca_inv:>18.3f} "
             f"{t_pcamlp_pred / n_test + t_pca_inv:>18.5f}")
speed_ratio = t_pw_pred / (t_ridge_pred + t_pca_inv)
lines.append(f"\n  PCA->Ridge is {speed_ratio:.0f}x faster than Pointwise MLP at inference")

lines.append("\n  ACCURACY METRICS (physical scale, window-aware)")
lines.append(sep2)
lines.append(f"  {'Model':<35} {'RMSE_win':>11} {'MAE_win':>11} "
             f"{'MaxErr%':>9} {'PeakPhi':>9} {'AUC%':>8} {'ms/call':>10}")
lines.append(sep2)
for s in summary_rows:
    lines.append(
        f"  {s['Model']:<35} "
        f"{s['RMSE_window_mean']:>11.3e} "
        f"{s['MAE_window_mean']:>11.3e} "
        f"{s['MaxErrPct_window_mean']:>8.2f}% "
        f"{s['PeakPhiErr_deg_window_mean']:>8.3f}deg "
        f"{s['AUC_err_pct_window_mean']:>7.2f}% "
        f"{s['Total_ms_per_call']:>10.3f}"
    )
    lines.append(
        f"  {'  (std)':<35} "
        f"{s['RMSE_window_std']:>11.3e} "
        f"{s['MAE_window_std']:>11.3e} "
        f"{s['MaxErrPct_window_std']:>8.2f}% "
        f"{s['PeakPhiErr_deg_window_std']:>8.3f}deg "
        f"{s['AUC_err_pct_window_std']:>7.2f}%"
    )
lines.append("")
lines.append(sep2)
lines.append(f"  CSV saved : {RESULTS_CSV}")
lines.append(f"  TXT saved : {RESULTS_TXT}")
lines.append(SEP)

output_text = "\n".join(lines)
print("\n" + output_text)
with open(RESULTS_TXT, "w", encoding="utf-8") as f:
    f.write(output_text)
print(f"\n  Summary saved to: {RESULTS_TXT}")

# ─────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────
model_keys = list(models_phys.keys())
line_styles = [
    ("--", 1.8, "tab:blue"),
    ("-", 2.1, "tab:green"),
    ("--", 1.8, "tab:red"),
    ("-.", 1.9, "tab:orange"),
]
print(f"\n[Plots] Generating {min(N_PLOTS, Y_test_phys.shape[0])} plots ...")
if not args.no_show:
    print("  Close each graph window to see the next one.\n")

for k in range(min(N_PLOTS, Y_test_phys.shape[0])):
    y_true = Y_test_phys[k]
    if TARGET.upper() == "LP":
        mask = get_window_mask(
            phi_deg, y_true, "LP",
            wc_start_test[k] if wc_start_test is not None else None,
            wc_end_test[k] if wc_end_test is not None else None,
            frac=OPEN_FRAC,
        )
    else:
        mask = get_window_mask(phi_deg, y_true, "HP", None, None, frac=OPEN_FRAC)

    if np.count_nonzero(mask) > 10:
        x0 = float(np.min(phi_deg[mask]))
        x1 = float(np.max(phi_deg[mask]))
        pad = 0.05 * (x1 - x0)
        x0 -= pad
        x1 += pad
        ymax = 1.2 * float(np.max(y_true[mask]))
    else:
        x0 = float(np.min(phi_deg))
        x1 = float(np.max(phi_deg))
        ymax = 1.2 * float(np.max(y_true)) if float(np.max(y_true)) > 0 else 1.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True,
    )

    # Top panel: predicted curves against ground truth
    ax1.plot(phi_deg, y_true, color="black", linewidth=2.5, label="Ground truth", zorder=5)
    for name, (ls, lw, col) in zip(model_keys, line_styles):
        ax1.plot(phi_deg, models_phys[name][k], ls, linewidth=lw, color=col, label=name)
    if np.count_nonzero(mask) > 10:
        ax1.axvspan(float(np.min(phi_deg[mask])), float(np.max(phi_deg[mask])),
                    alpha=0.07, color="grey", label="Eval window")
    ax1.set_ylabel("Port area (m^2)", fontsize=11)
    ax1.set_title(f"{TARGET} port -- test sample {k} | "
                  f"wc_area_max normalised, back-scaled to physical", fontsize=11)
    ax1.set_xlim(x0, x1)
    ax1.set_ylim(0, ymax)
    ax1.legend(fontsize=9, loc="upper left", framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    # Bottom panel: residuals
    for name, (ls, lw, col) in zip(model_keys, line_styles):
        ax2.plot(phi_deg, models_phys[name][k] - y_true, ls, linewidth=1.5, color=col, label=name)
    ax2.axhline(0, color="black", linewidth=1.0, linestyle=":")
    ax2.set_ylabel("Residual (m^2)", fontsize=10)
    ax2.set_xlabel("Rotor angle phi (deg)", fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_name = os.path.join(OUT_DIR, f"compare_{TARGET.lower()}_sample_{k}.png")
    plt.savefig(out_name, dpi=300, bbox_inches="tight")
    print(f"  Saved: {os.path.abspath(out_name)}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show(block=True)  # keeps the window open until you close it

print("\nAll done.")
