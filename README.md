# Machine learning surrogate models for screw machine port flow areas

**Replacing a slow geometry calculation with ML models that predict 2,000 designs in under 3 ms, at about 2% error.**
BEng Aerospace Engineering dissertation, City St George's, University of London (2025-26). Grade: 89% (First).

![LP port predictions versus ground truth](reports/figures/lp_port_test_sample_0.png)

## The problem

Simulating internally geared screw machines (IGSMs), a type of compressor, needs the *port flow area*: how much of the inlet and outlet ports is open at each rotor angle. The existing polygon-based geometry model takes about **2 seconds per design**, and this one step accounts for nearly **95% of total simulation time**. That makes large design optimisation studies impractically slow: 10,000 designs take about 5.6 hours.

The question: **can a machine learning surrogate predict the full port area curve accurately enough to replace the geometry calculation?**

## Data

- **10,000 IGSM designs** generated with a geometry model developed by Lacevic (2025) at City St George's.
- **Inputs:** 9 design parameters (rotor lobe count, two pin-generation profile parameters, wrap angle, built-in volume index and others).
- **Outputs:** two curves per design, the low-pressure (LP) and high-pressure (HP) port areas, each sampled at **1,600 rotor angles**.
- Each row has 6,409 columns. Split: 8,000 for training, 2,000 held out for testing (fixed random seed 42).

The original dataset is not public. To run the code, use the synthetic dataset generator in `scripts/` (see "How to run").

## Approach

1. **Physics-based normalisation:** each curve is divided by the design's maximum working chamber area, so the models learn curve *shape*, not size. Outliers are capped at the 99.9th percentile.
2. **Leak-free scaling:** inputs are standardised using training-set statistics only.
3. **Three surrogate models compared:**
   - **Pointwise MLP:** a neural network (256-256-128) that predicts all 1,600 curve points directly.
   - **PCA + Ridge:** PCA compresses each curve to 80 components (100% of variance kept), then Ridge regression predicts them. The regularisation strength was chosen by 3-fold cross-validation.
   - **PCA + MLP:** the same compression, with a neural network (256-256) predicting the components.
4. **Savitzky-Golay smoothing:** the pointwise MLP's output is noisy because each point is predicted separately. Port area curves are physically smooth, so a smoothing filter (window 31, cubic) is applied after prediction at no extra cost.
5. **Engineering-relevant evaluation**, inside each port's active opening window: RMSE, MAE, maximum error (%), timing error of the peak opening, and area-under-curve error (which drives mass flow rate).

![PCA scree plot](reports/figures/pca_scree_lp.png)

PCA showed the curves are very low-dimensional: **2 components explain 95% of variance**, and 5 to 6 explain 99.9%.

## Results

Mean over the 2,000 held-out test designs:

| Model | LP max error | HP max error | LP area-under-curve error | Time per call, batch of 2,000 designs |
| --- | --- | --- | --- | --- |
| Pointwise MLP (raw) | 2.94% | 2.72% | 0.11% | 2.643 ms |
| **Pointwise MLP + Savitzky-Golay** | **1.91%** | **2.00%** | 0.11% | 2.643 ms |
| PCA + Ridge | 7.87% | 8.07% | -0.19% | **0.094 ms** |
| **PCA + MLP** | 1.98% | 3.23% | **-0.02%** | 0.738 ms |

![Accuracy versus speed](reports/figures/accuracy_vs_speed_lp.png)

**Key findings**

- **Most accurate:** Pointwise MLP + smoothing, with under 2% mean maximum error on the LP port. The smoothing step alone **cut maximum error by 35%** (2.94% to 1.91%) at zero extra compute.
- **Best trade-off:** PCA + MLP. It is almost as accurate, **3.6x faster** than the pointwise MLP, and preserves total flow area best (-0.02% error). PCA acts as a regulariser: predicting in the compressed space avoids the high-frequency noise.
- **Fastest:** PCA + Ridge, but its ~8% error and systematic peak-timing bias (-1.09 degrees on the LP port) show the input-output relationship is nonlinear. It is suited only to quick screening of obviously poor designs.
- **Speed:** every surrogate predicts a full batch of 2,000 designs in under 3 ms, against about 2 seconds *per design* for the original geometry model. A 10,000-design study drops from about 5.6 hours to well under a second.

![HP port predictions versus ground truth](reports/figures/hp_port_test_sample_0.png)

## How to run

Requires Python 3.10+ (NumPy 2.0+ for `np.trapezoid`).

```bash
pip install -r requirements.txt
python scripts/make_synthetic_data.py --n 1000              # creates data/synthetic_igsm_sample.csv
python src/surrogate_models.py --csv data/synthetic_igsm_sample.csv --target LP --no-show
```

Results tables and plots are saved to `outputs/`. Use `--target HP` for the high-pressure port. Results on the synthetic data will **not** match the table above, which comes from the real dataset.

## Repository structure

```
src/surrogate_models.py        full pipeline: load, normalise, train 3 models, evaluate, benchmark, plot
scripts/make_synthetic_data.py synthetic data with the same layout as the real dataset
data/                          put the dataset CSV here (not committed)
reports/figures/               figures used in this README
```

## Limitations and next steps

- **Speed measurement:** inference was timed per call on the full 2,000-design test batch and compared with the geometry model's time per design. This understates the surrogates' speed advantage. A cleaner benchmark would time single-design predictions.
- **Uncertainty:** the models give no confidence estimate. An ensemble or probabilistic model would show engineers when not to trust a prediction.
- **Generalisation:** tested only within the design ranges of the training data.
- **Next:** wrap the best model in an API and plug it into a design optimisation loop.

## Tools

Python, NumPy, pandas, scikit-learn (MLPRegressor, PCA, Ridge, GridSearchCV), SciPy (Savitzky-Golay filter), Matplotlib.

## Acknowledgements

Supervised by Professor Ahmed Kovacevic and Halil Lacevic. Dataset generated with the IGSM geometry model of Lacevic (2025).

## Author

**Vigneswaran Vimal Kumar**, aerospace engineering graduate working in data analytics and machine learning.
[LinkedIn](https://www.linkedin.com/in/vigneswaran-vimal-kumar/)
