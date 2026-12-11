import ast
import contextlib
import io
import os
import importlib.util
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

class SnapshotTests(unittest.TestCase):
    def test_results_notebook_executes_offline(self):
        notebook=json.loads((ROOT/"notebooks/Wlt_Lstm_results.ipynb").read_text(encoding="utf-8"))
        previous=Path.cwd()
        captured=io.StringIO()
        try:
            os.chdir(ROOT)
            ns={}
            with contextlib.redirect_stdout(captured):
                for cell in notebook["cells"]:
                    if cell["cell_type"]=="code":
                        exec(compile("".join(cell["source"]),"<results notebook>","exec"),ns)
        finally:
            os.chdir(previous)
        self.assertIn("XGBoost by seed",captured.getvalue())
        self.assertIn("3,960",captured.getvalue().replace("3960","3,960"))

    def test_original_hash_and_report(self):
        report=load("report","scripts/reproduce_report.py")
        self.assertGreater(report.verify(),200)
        for path,text in report.build().items():
            self.assertEqual((ROOT/path).read_bytes(),text.encode("utf-8"))

    def test_frozen_code_compiles_without_running(self):
        replay=load("replay","scripts/replay_frozen.py")
        cells=replay.source_cells()
        self.assertGreater(len(cells),20)
        self.assertNotIn("WalkForwardEngine().run()",cells[-1][1])
        self.assertNotIn("drive.mount",cells[0][1])

    def test_headline_comparisons_and_coverage(self):
        report=load("report","scripts/reproduce_report.py")
        data=report.headline()
        xgb=[r for r in data if r["model"]=="xgboost"]
        garch=next(r for r in data if r["model"]=="garch")
        persist=next(r for r in data if r["model"]=="persistencia")
        self.assertEqual(len(xgb),8)
        for r in xgb:
            self.assertGreater(r["NSE_R2"],.95)
            for baseline in (garch,persist):
                self.assertEqual(r["n"],baseline["n"])
                self.assertLess(r["RMSE"],baseline["RMSE"])
                self.assertLess(r["MAE"],baseline["MAE"])
            self.assertGreater(r["QLIKE"],garch["QLIKE"])
        self.assertEqual({r["n"] for r in data if r["model"]=="puro"},{7753})

    def test_temporal_plan_keeps_recorded_first_window(self):
        # Execute only the pure calendar function, not the notebook.
        nb=json.loads((ROOT/"notebooks/frozen/Wlt_Lstm_2325_v1.ipynb").read_text(encoding="utf-8"))
        tree=ast.parse("".join(nb["cells"][7]["source"]))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="fold_plan")
        cfg=json.loads((ROOT/"results/run/maestro.json").read_text(encoding="utf-8"))
        ns={"MASTER":cfg["master"],"TRAIN_T":cfg["t"],"VAL_T":cfg["val"],"EVAL_T":cfg["evaluation"]}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),"<calendar>","exec"),ns)
        expected=json.loads(next((ROOT/"results/wf01/xgboost").glob("*/parametros.json")).read_text(encoding="utf-8"))["ranges"]
        size=expected["walkforward"][0]+20*cfg["evaluation"]
        folds=list(ns["fold_plan"](size))
        self.assertEqual(len(folds),20)
        self.assertEqual(folds[0][0],"wf01")
        self.assertEqual({k:list(v) for k,v in folds[0][1].items()},expected)
        for _,r in folds:
            self.assertEqual(r["train"][1],r["val"][0])
            self.assertEqual(r["val"][1],r["walkforward"][0])

if __name__=="__main__":
    unittest.main()
