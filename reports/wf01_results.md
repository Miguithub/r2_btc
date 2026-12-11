# Archived wf01 results

Family: 1s. Target: log_vol_wlt_acumulada. Horizon: 10 seconds.
Means below are across recorded seeds on ONE evaluation window, not across folds.
n is the number of forecast origins per seed. Equal n alone does not prove identical origins.

| Model | Seeds | n | R² mean | RMSE mean | MAE mean | DW mean | QLIKE mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1A | 8 | 7753 | 0.451160 | 0.639112 | 0.446278 | 0.175843 | -17.188998 |
| 1B | 8 | 7753 | 0.332671 | 0.704693 | 0.499656 | 0.145559 | -17.213979 |
| 1C | 8 | 7753 | 0.356404 | 0.692335 | 0.485303 | 0.150541 | -17.192951 |
| 2A | 8 | 7753 | 0.495029 | 0.613130 | 0.436099 | 0.189771 | -17.313497 |
| 2B | 8 | 7753 | 0.474852 | 0.625330 | 0.444222 | 0.183583 | -17.271040 |
| 2C | 8 | 7753 | 0.476133 | 0.624575 | 0.443389 | 0.185852 | -17.223781 |
| 3A | 8 | 7753 | 0.500709 | 0.609532 | 0.431597 | 0.188308 | -17.316920 |
| 3B | 8 | 7753 | 0.478738 | 0.622533 | 0.439484 | 0.181106 | -17.364223 |
| 3C | 8 | 7753 | 0.504883 | 0.606912 | 0.427923 | 0.190298 | -17.336576 |
| 3D | 4 | 7753 | 0.481470 | 0.621186 | 0.436236 | 0.182891 | -17.334925 |
| garch | 1 | 8280 | 0.853492 | 0.323495 | 0.203152 | 0.900861 | -17.838251 |
| mem_cruzada | 8 | 8280 | 0.862949 | 0.312702 | 0.192309 | 0.632833 | -17.866398 |
| multiescala | 8 | 8280 | 0.834208 | 0.342327 | 0.206367 | 0.528239 | -17.843676 |
| persistencia | 1 | 8280 | 0.897193 | 0.270987 | 0.190673 | 1.389331 | -16.717839 |
| puro | 8 | 7753 | 0.504928 | 0.606825 | 0.429154 | 0.190366 | -17.285842 |
| xgboost | 8 | 8280 | 0.952324 | 0.184537 | 0.124836 | 1.903386 | -16.648909 |

Lower RMSE, MAE and QLIKE are better. DW is a residual diagnostic, not a ranking metric.
The 7,753-origin stack models cannot be ranked fairly against 8,280-origin models without paired predictions.
3D has four completed seeds; its fifth parameter file is not evidence of a completed evaluation.
GARCH has better QLIKE than every XGBoost seed. XGBoost does not win on every metric.
No HAR or random-baseline results are present in this archived run.

## XGBoost by seed

| Seed | n | R² | RMSE | MAE | DW | QLIKE |
|---|---:|---:|---:|---:|---:|---:|
| 11696512 | 8280 | 0.952154 | 0.184867 | 0.124571 | 1.900724 | -16.130761 |
| 160034707 | 8280 | 0.952463 | 0.184270 | 0.125314 | 1.908360 | -16.892478 |
| 332232024 | 8280 | 0.952345 | 0.184497 | 0.124516 | 1.904112 | -16.659003 |
| 493554503 | 8280 | 0.952164 | 0.184848 | 0.124629 | 1.890146 | -16.427760 |
| 940666072 | 8280 | 0.952436 | 0.184321 | 0.124963 | 1.897116 | -16.958008 |
| 949748922 | 8280 | 0.951797 | 0.185555 | 0.125178 | 1.893657 | -16.402488 |
| 983379025 | 8280 | 0.952691 | 0.183826 | 0.124745 | 1.923191 | -16.857538 |
| 1019895962 | 8280 | 0.952544 | 0.184111 | 0.124774 | 1.909778 | -16.863239 |

## Verification

- Verified 229 archived file hashes.
- Read 3960 metric rows from 110 completed evaluations.
- Checked temporal purge inequalities in 5 saved OOF audit rows.
- Original predictions and training were not recomputed by this report.
