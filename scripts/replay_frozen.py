"""Run selected experiments from the unchanged frozen source, after data verification.
This adapter changes paths, device and execution scope; it does not change model/target code.
Historical package versions were not recorded. This is not a bitwise-reproduction guarantee.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=ROOT/"notebooks/frozen/Wlt_Lstm_2325_v1.ipynb"
DEPENDENCIES=["numpy","pandas","scipy","scikit-learn","duckdb","pyarrow","PyWavelets",
              "arch","xgboost","torch","matplotlib","shap"]

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def source_cells():
    notebook=json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells=[]
    for i,c in enumerate(notebook["cells"]):
        if c["cell_type"]!="code":
            continue
        code="".join(c["source"])
        if i==2:
            code="\n".join(line for line in code.splitlines()
                if not line.startswith("%pip ") and line not in (
                    "from google.colab import drive","drive.mount('/content/drive')",
                    "WORK.mkdir(parents=True, exist_ok=True)"))
        if i==61:
            if code.count("WalkForwardEngine().run()")!=1:
                raise ValueError("Unexpected final source cell")
            code=code.replace("WalkForwardEngine().run()","")
        compile(code,f"frozen_cell_{i}","exec")
        cells.append((i,code))
    return cells

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True,help="NEW directory outside archived results.")
    p.add_argument("--models",nargs="+",default=["persistencia","garch","xgboost"])
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--fold",default="wf01",choices=["all"]+[f"wf{i:02}" for i in range(1,21)])
    p.add_argument("--families",nargs="+",choices=["1s","10s"],default=["1s"])
    p.add_argument("--time-unit",choices=["s","ms","us","ns"])
    p.add_argument("--execute",action="store_true",help="Actually build cache and train; potentially expensive.")
    args=p.parse_args()
    meta=json.loads((ROOT/"docs/wlt/data_manifest.json").read_text(encoding="utf-8"))
    snapshot=json.loads((ROOT/"docs/wlt/snapshot.json").read_text(encoding="utf-8"))
    if digest(NOTEBOOK)!=snapshot["notebook"]["sha256"]:
        raise SystemExit("Frozen notebook integrity failed")
    if not args.data.is_file() or args.data.stat().st_size!=meta["bytes"]:
        raise SystemExit("Dataset missing or size differs from frozen input")
    if digest(args.data)!=meta["sha256"]:
        raise SystemExit("Dataset SHA-256 differs from frozen input")
    cells=source_cells()
    if not args.execute:
        print("PASS: exact input checksum and source syntax. Add --execute to train.")
        return
    output=args.output.resolve()
    if output.exists():
        raise SystemExit("Choose a NEW output directory; never overwrite archived results.")
    output.mkdir(parents=True)
    environment={"python":sys.version,"platform":platform.platform(),
        "packages":{name:importlib.metadata.version(name) for name in DEPENDENCIES},
        "device_requested":args.device,"data_sha256":meta["sha256"],
        "notebook_sha256":snapshot["notebook"]["sha256"],
        "arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}}
    (output/"environment.json").write_text(json.dumps(environment,indent=2))
    ns={"__name__":"__frozen_replay__"}
    for i,code in cells:
        exec(compile(code,f"frozen_cell_{i}","exec"),ns)
        if i==2:
            ns["SOURCE"]=args.data.resolve()
            ns["OUT"]=output/"runs"
            ns["WORK"]=output/"cache"
            ns["WORK"].mkdir()
            ns["TIME_UNIT"]=args.time_unit
            ns["MASTER"].update(gpu=args.device=="cuda",families=args.families,compare=False)
            torch=ns["torch"]
            if args.device=="cuda" and not torch.cuda.is_available():
                raise SystemExit("CUDA requested but unavailable")
            ns["DEVICE"]=torch.device(args.device)
            ns["MASTER"]["seeds"]=json.loads((ROOT/"results/run/maestro.json").read_text(encoding="utf-8"))["master"]["seeds"]
    unknown=set(args.models)-set(ns["REGISTRY"])
    if unknown:
        raise SystemExit(f"Unknown models: {sorted(unknown)}")
    ns["SWITCH"]={k:k in args.models for k in ns["SWITCH"]}
    original_plan=ns["fold_plan"]
    expected=json.loads(next((ROOT/"results/wf01/xgboost").glob("*/parametros.json")).read_text(encoding="utf-8"))["ranges"]
    def selected_plan(size):
        for name,ranges in original_plan(size):
            if name=="wf01" and {k:list(v) for k,v in ranges.items()}!=expected:
                raise ValueError("Rebuilt calendar differs from recorded wf01 ranges")
            if args.fold=="all" or name==args.fold:
                yield name,ranges
    ns["fold_plan"]=selected_plan
    ns["WalkForwardEngine"]().run()
    print(f"New run saved under {output}; compare its metrics to the archived reference.")

if __name__=="__main__":
    main()
