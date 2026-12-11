# Methodology and interpretation of the frozen run

## Forecast definition

The source uses one-second observations, builds 10-second bars and emits origins every 10 seconds. `H = [1,3,6,12,18,30,60,180,360]` means horizons of 10, 30, 60, 120, 180, 300, 600, 1800 and 3600 seconds. The feature-family label `1s` identifies the Fourier input resolution, not a one-second forecasting horizon.

Four targets are stored:
- `r2_spot`: squared-return variation in the terminal 10-second bar.
- `r2_acumulada`: cumulative squared-return variation through the horizon.
- `log_vol_wlt_spot`: half the log of terminal wavelet-detail energy.
- `log_vol_wlt_acumulada`: half the log of cumulative wavelet-detail energy.

The implementation floors energy at `EPS=1e-18`. At 10 seconds, spot and cumulative targets coincide. `r2` in a target name is not the R² evaluation statistic.

Wavelet features use causal Daubechies db4 filters and three-bar rolling detail energies. At the shortest horizon, this target contains substantial historical overlap. That is part of the target definition, not by itself future leakage; it limits extrapolation of high R² to latent instantaneous volatility, price direction or trading performance.

## Protocol recorded in code

- 30 days in the training span, two days for validation and one day per evaluation window, with the last maximum-horizon origins excluded.
- Twenty planned rolling windows. Current archived evidence contains only `wf01` of feature family `1s`.
- Eight explicit seeds from `results/run/maestro.json`.
- XGBoost: depth 6, up to 2,000 trees, learning rate 0.05, row/column subsampling 0.9, early stopping 50 rounds, histogram trees, training sample cap 12,000.
- Preprocessing is fitted by `Channels` using the designated training indices. XGBoost early stopping uses validation.
- The OOF ensembles used by stacked models are distinct from the standalone XGBoost benchmark. Their saved audit has five blocks. Index tests establish `fit_last + 360 < early_first` and `early_last + 360 < prediction_first`.
- The frozen prose mentions 26 seeds, but the actual configuration slices the bank to eight. The snapshot preserves this mismatch; the recorded configuration and per-seed files govern the report.

## Metrics

`NSE_R2 = 1 - mean((y-p)^2) / var_pop(y)`. RMSE and MAE for log targets are in their transformed scale.

QLIKE is computed after mapping log targets back to positive energy: `v=exp(2*y)`, `f=max(EPS,exp(2*p))`, then `mean(log(f)+v/f)`. This convention may produce negative values; smaller is better. Do not reinterpret the R² ranking as a QLIKE ranking.

Durbin–Watson uses residual differences only for consecutive origins. A value near two is descriptive, not a certificate of independence or leakage-free evaluation.

The full report averages seeds separately within each model/target/horizon. It does not pool horizons or treat seeds as independent temporal replications. No confidence interval across market regimes or universal model superiority is claimed.

## Coverage and limitations

- 110 completed model-seed evaluations x 36 target/horizon combinations = 3,960 metric rows.
- Standalone XGBoost, persistence and GARCH each use 8,280 origins per evaluation in this window.
- Stacked variants use 7,753 origins due to eligibility filters. Equal sample counts alone do not verify equal timestamps; use prediction Parquets for paired comparisons.
- `3D` has four completed seeds and an additional parameter-only directory. `rica_cruzada` was skipped for insufficient coverage.
- No completed HAR or random-baseline evaluations are in this run, even though the code contains other baseline functions.
- Prediction Parquets are inventoried by source URL but not copied into Git. The offline report verifies archived CSV summaries, not their derivation from predictions.
- No re-training or comprehensive end-to-end leakage audit was performed in preparing this snapshot.
- Dataset path/name match the historical configuration; a contemporaneous input hash was not saved. The current source candidate is hashed in the data manifest.
