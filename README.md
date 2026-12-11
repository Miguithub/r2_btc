# High-frequency cryptoasset volatility forecasting

**Reference result: XGBoost achieved R² > 0.95 in all eight recorded seeds for wavelet-based log volatility at a 10-second horizon, on the archived `1s / wf01` evaluation window.**

This repository now centers on **Wlt+Lstm_2325_v1**: a walk-forward research notebook comparing XGBoost, econometric references and LSTM variants with wavelet/Fourier features and historical information. This is a volatility-proxy forecasting result, not price-direction accuracy, trading profitability or a claim of performance across all market regimes.

## Start here

- [Frozen original notebook, with saved outputs](notebooks/frozen/Wlt_Lstm_2325_v1.ipynb)
- [Offline results notebook](notebooks/Wlt_Lstm_results.ipynb)
- [Full results report](reports/wf01_results.md) · [all 3,960 metric rows](reports/wf01_all_metrics.csv)
- [Reproduction instructions](docs/wlt/REPRODUCIBILITY.md) · [methodology and limits](docs/wlt/METHODOLOGY.md)
- [Original Colab source](https://colab.research.google.com/drive/1SfE6Uo6hwj4_SJupUOdiVVjPfzbOyi5b)
- [Original results folder](https://drive.google.com/drive/folders/1MikM_AzOmUQj12rxfn6pYoWh0fBZbyCq)

## Reference results

Target: `log_vol_wlt_acumulada`; horizon: **10 seconds**; family: `1s`; window: `wf01`; **8,280 forecast origins per seed**. XGBoost values below are means across its eight seeds on the same window. Deterministic references were run once.

| Model | Seeds | R² | RMSE | MAE | Durbin–Watson | QLIKE |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **8** | **0.952324** | **0.184537** | **0.124836** | 1.903386 | -16.648909 |
| Persistence | 1 | 0.897193 | 0.270987 | 0.190673 | 1.389331 | -16.717839 |
| GARCH | 1 | 0.853492 | 0.323495 | 0.203152 | 0.900861 | **-17.838251** |

XGBoost R² ranges from **0.951797 to 0.952691**. Each recorded seed has better R², RMSE and MAE than the persistence and GARCH reference tables. **GARCH has lower (better) QLIKE than every XGBoost seed**; persistence also has lower QLIKE than the XGBoost seed mean. There is no universal winner across losses. RMSE and MAE are measured in the log-target scale, not currency units. DW is a residual diagnostic, not an accuracy score.

[Per-seed values](reports/wf01_log_vol_10s_by_seed.csv) · [model summary](reports/wf01_log_vol_10s_summary.csv). Other architectures are retained in the full report; some have 7,753 eligible origins and must be compared on matched predictions before making superiority claims.

## What is frozen

The original notebook is preserved **byte for byte**, including stored outputs:

```text
SHA-256: 89501734a48698cf084864c02b9e6e949b83013e161e0229ab6850004309a2a0
```

The archive includes **110 completed walk-forward metric tables, 111 parameter files**, the saved run configuration, execution status, manifest and OOF audit. The fifth parameter file for `3D` is not a completed evaluation: only four `3D` seeds have metrics. `rica_cruzada` reports insufficient coverage; no completed `4A/4B` evaluations are present.

The notebook plans 20 folds and two feature families. **This snapshot substantiates only family `1s`, fold `wf01`**. Eight seeds measure optimization stability on this window, not eight independent datasets or 20 completed folds.

## Reproduce the published report

Python 3.10+ and its standard library are sufficient; no Colab, GPU or private market data are needed:

```bash
python scripts/reproduce_report.py
python scripts/reproduce_report.py --check
python -m unittest discover -s tests -v
```

These commands verify archived hashes and regenerate the report from the committed CSVs. They do **not** retrain the models or independently recompute metrics from prediction Parquets.

For training, use [the replay adapter and data manifest](docs/wlt/REPRODUCIBILITY.md). Full training reproduction is **not yet certified**: the historical package lockfile was not saved and the input dataset is access-restricted. The later 2023–2026 dataset supplied by the author is recorded separately and must not be silently substituted for the historical 2023–2025 input.

## Research integrity

The implementation includes chronological splits, purged OOF boundaries and training-fitted transformations. The archived OOF boundary checks pass, but this is not proof of absolute absence of leakage. The target is a smoothed wavelet-derived proxy with historical overlap; high R² does not establish equivalent predictability of latent volatility or returns. See [methodology](docs/wlt/METHODOLOGY.md).

## Earlier research

The earlier [LSTM multihorizon notebook](notebooks/LSTM_10seg_2325_v1.ipynb) and [5-second variant](notebooks/BTC_LSTM_r2_5s_v1.ipynb) remain available. Their objectives, horizons and results must not be mixed with this frozen wavelet experiment. The `LSTM_agg` branch retains its historical version.

**Final reference for this snapshot:** stable R² above 95% across eight XGBoost seeds for the 10-second wavelet log-volatility target in `wf01`, with metric-specific trade-offs and explicitly limited evaluation coverage.
