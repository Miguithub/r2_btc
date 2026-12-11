"""Rebuild publication tables from archived CSVs. Python standard library only."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("NSE_R2", "RMSE", "MAE", "Durbin_Watson", "QLIKE")
TARGET = "log_vol_wlt_acumulada"

def verify(root=ROOT):
    entries = json.loads((root / "docs/wlt/checksums.json").read_text(encoding="utf-8"))
    for name, expected in entries.items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    return len(entries)

def rows(root=ROOT):
    output = []
    for path in sorted((root / "results/wf01").glob("*/*/walkforward_metricas.csv")):
        model, seed = path.parts[-3], int(path.parts[-2].removeprefix("seed_"))
        records = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
        if len(records) != 36:
            raise ValueError(f"Expected 4 targets x 9 horizons: {path}")
        keys = [(r["target"], int(r["h_s"])) for r in records]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate target/horizon: {path}")
        for r in records:
            output.append(dict(model=model, seed=seed, target=r["target"],
                h_s=int(r["h_s"]), n=int(r["n"]),
                **{key: float(r[key]) for key in METRICS}))
    return output

def headline(root=ROOT):
    return [r for r in rows(root) if r["target"] == TARGET and r["h_s"] == 10]

def csv_text(records):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()

def build(root=ROOT):
    verified = verify(root)
    records = rows(root)
    selected = headline(root)
    groups = defaultdict(list)
    for r in selected:
        groups[r["model"]].append(r)
    summary = []
    for model, group in sorted(groups.items()):
        row = dict(model=model, seeds=len(group), n=";".join(map(str,sorted({r["n"] for r in group}))))
        for key in METRICS:
            values = [r[key] for r in group]
            row.update({key+"_mean":statistics.mean(values),
                        key+"_min":min(values), key+"_max":max(values),
                        key+"_sd":statistics.stdev(values) if len(values)>1 else 0.0})
        summary.append(row)
    xgb = groups["xgboost"]
    run = json.loads((root/"results/run/maestro.json").read_text(encoding="utf-8"))
    if {r["seed"] for r in xgb} != set(run["master"]["seeds"]):
        raise ValueError("XGBoost seeds differ from archived run configuration")
    if len(xgb)!=8 or any(r["n"]!=8280 for r in xgb):
        raise ValueError("Unexpected XGBoost coverage")
    audit = list(csv.DictReader(io.StringIO((root/"results/run/auditoria_oof.csv").read_text(encoding="utf-8"))))
    # Applies to saved OOF split indices only, not an end-to-end leakage certificate.
    for r in audit:
        if not (int(r["fit_last"])+360 < int(r["early_first"])
                and int(r["early_last"])+360 < int(r["prediction_first"])):
            raise ValueError("OOF temporal purge failed")
    lines = ["# Archived wf01 results", "",
        "Family: 1s. Target: log_vol_wlt_acumulada. Horizon: 10 seconds.",
        "Means below are across recorded seeds on ONE evaluation window, not across folds.",
        "n is the number of forecast origins per seed. Equal n alone does not prove identical origins.",
        "", "| Model | Seeds | n | R² mean | RMSE mean | MAE mean | DW mean | QLIKE mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['model']} | {r['seeds']} | {r['n']} | " +
            " | ".join(f"{r[k+'_mean']:.6f}" for k in METRICS) + " |")
    lines += ["", "Lower RMSE, MAE and QLIKE are better. DW is a residual diagnostic, not a ranking metric.",
        "The 7,753-origin stack models cannot be ranked fairly against 8,280-origin models without paired predictions.",
        "3D has four completed seeds; its fifth parameter file is not evidence of a completed evaluation.",
        "GARCH has better QLIKE than every XGBoost seed. XGBoost does not win on every metric.",
        "No HAR or random-baseline results are present in this archived run.",
        "", "## XGBoost by seed", "",
        "| Seed | n | R² | RMSE | MAE | DW | QLIKE |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(xgb,key=lambda r:r["seed"]):
        lines.append(f"| {r['seed']} | {r['n']} | " +
            " | ".join(f"{r[k]:.6f}" for k in METRICS) + " |")
    lines += ["", "## Verification", "",
        f"- Verified {verified} archived file hashes.",
        f"- Read {len(records)} metric rows from {len(records)//36} completed evaluations.",
        f"- Checked temporal purge inequalities in {len(audit)} saved OOF audit rows.",
        "- Original predictions and training were not recomputed by this report.", ""]
    return {
        "reports/wf01_all_metrics.csv":csv_text(records),
        "reports/wf01_log_vol_10s_by_seed.csv":csv_text(selected),
        "reports/wf01_log_vol_10s_summary.csv":csv_text(summary),
        "reports/wf01_results.md":"\n".join(lines)
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true",help="Check committed report files without rewriting.")
    args=parser.parse_args()
    generated=build()
    for name,text in generated.items():
        path=ROOT/name
        if args.check:
            if not path.exists() or path.read_bytes()!=text.encode("utf-8"):
                raise SystemExit(f"Report differs: {name}")
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
    print("PASS: archived hashes, coverage, OOF boundaries and deterministic report "+
          ("comparison" if args.check else "generation"))

if __name__=="__main__":
    main()
