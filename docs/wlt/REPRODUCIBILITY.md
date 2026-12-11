# Reproduction guide

## 1. Rebuild the report without external data

Clone a fixed Git commit of this repository and run from the checkout root:

```bash
python scripts/reproduce_report.py
python scripts/reproduce_report.py --check
python -m unittest discover -s tests -v
```

Only Python 3.10+ standard library is required. The commands validate 229 archived file hashes, validate seed/target coverage and OOF index boundaries, and regenerate all report tables. The results notebook performs the same local report regeneration.

This is reproducibility of the **published report from frozen metric tables**. Independently recalculating metrics requires the original prediction Parquets listed in [the source inventory](source_inventory.json). Reproducing training requires the market input and a compatible ML environment.

## 2. Frozen notebook

[Wlt_Lstm_2325_v1.ipynb](../../notebooks/frozen/Wlt_Lstm_2325_v1.ipynb) is the unmodified original with its saved outputs. Its SHA-256 matches Drive metadata. Do not edit it; use a separate working copy or the adapter.

It installs unpinned packages, mounts the author's Drive, and starts an expensive full run in its final cell. Saved outputs do not show completion of all planned folds. The original source is retained for provenance; the adapter makes path/device/scope controls explicit.

## 3. Input data

The run's `maestro.json` points to:

```text
/content/drive/MyDrive/Neural/BTC/LSTM+/BTC_1s_2023_2025.parquet
```

The current matching Drive file is [BTC_1s_2023_2025.parquet](https://drive.google.com/file/d/1wTNpf89uUomVz29wvzAebnc7kPgGYA-K/view), 4,370,269,819 bytes, SHA-256:

```text
4e1036916447db53b669d10547ff247e5256a04ad8168ad2511a3ef42de676c9
```

Its recorded modification predates the experiment. However, the experiment itself did not save an input-content checksum, so byte identity at the historical execution time cannot be independently certified.

The author subsequently supplied [BTCUSDT-1s-merged-2023-04-to-2026-10.parquet](https://drive.google.com/file/d/1Dmijj01bQB-tbCduJvAveTajIt9MG-na/view): 5,490,398,195 bytes, with a different SHA-256. It is an **alternative for a new experiment**, not a reproducible replacement for the saved result. Changing data length changes the fold calendar; column names may also differ.

Both files currently require owner permission. This publication does not change sharing or redistribute the raw market dataset. An arbitrary observer cannot retrain until they obtain access. Exact metadata are in [data_manifest.json](data_manifest.json).

## 4. Re-run selected models

Use an isolated environment. The saved output suggests Python 3.13 and the notebook metadata specifies a T4 GPU; exact package, CUDA and driver versions were not recorded. [requirements-wlt.txt](../../requirements-wlt.txt) lists dependencies, **not a historical lockfile**. Do not claim bitwise-identical training reproduction from this snapshot.

```bash
python -m venv .venv
# Activate .venv using the command for your operating system.
python -m pip install -r requirements-wlt.txt
python -m pip freeze > environment.lock.txt

# Check input checksum and source syntax without training:
python scripts/replay_frozen.py --data /path/BTC_1s_2023_2025.parquet --output /path/new-run

# Build cache and train the central benchmark, all eight recorded seeds:
python scripts/replay_frozen.py --data /path/BTC_1s_2023_2025.parquet --output /path/new-run --device cuda --execute
```

The default scope is family `1s`, `wf01`, models persistence/GARCH/XGBoost. It preserves the original **20-fold calendar** and filters execution to the first window; it does not recompute the first window as if only one fold had been planned.

The adapter removes only notebook installation/mount commands and the automatic final invocation, overrides file paths and requested execution scope, and executes the remaining frozen source. It checks the rebuilt first window against the recorded index ranges. It records package versions and execution arguments in a new output folder. It does not reuse or overwrite historical results.

For numeric timestamps, pass `--time-unit s|ms|us|ns` explicitly. The default schema expects `timestamp`, `close`, `volume`; optional spread/bid/ask fields support richer variants. The raw input schema was not downloaded/verified during this publication.

Use `--models` for other registered variants, `--fold all` for all 20 windows and `--families 1s 10s` for both families. Full neural/OOF runs can be expensive; no runtime or RAM guarantee is implied by the 8 GB DuckDB budget. CPU fallback may differ numerically from historical GPU results. The adapter disables automated pairwise comparisons by default; historical metric files remain the reference.

## 5. What was actually verified

- Original notebook bytes against the Drive SHA-256.
- All committed CSV/configuration hashes.
- Compilation of every code cell after removing notebook-only setup.
- Eight recorded XGBoost seeds and their 36 target/horizon rows.
- Preserved calendar and saved OOF purge inequalities.
- Deterministic report rebuilding and headline comparisons.

No full training job was run. The exact historical software environment is unavailable. These limitations are part of the research record, not evidence that the model achieved different results.
