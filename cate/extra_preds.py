"""Two extra forecasts for the CATE score, to see where the flattening comes from (not honest: diagnosis only).

    real track    the headline model given the storm's real path instead of 200 simulated forecast paths
                  (model_fixes/common.py xfold(truetrack=True)); what is left is the model's own smoothing
    single track  the headline model on NHC's single forecast track (no averaging over 200 tracks)

    .venv/bin/python cate/extra_preds.py [L12_pc]   -> cate/data/pred_truetrack_<table>.parquet, pred_single_<table>.parquet
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model_fixes"))
from common import features, load, loso_splits, run_split  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "L12_pc"
d, tracks = load(name, table_dir=ROOT / "model_fixes/data")
Z = features("_pc" in name)
sp = loso_splits(d.storm_id.unique())
(HERE / "data").mkdir(exist_ok=True)
run_split(d, Z, tracks, sp, truetrack=True).to_parquet(HERE / f"data/pred_truetrack_{name}.parquet", index=False)
run_split(d, Z, tracks, sp, single=True).to_parquet(HERE / f"data/pred_single_{name}.parquet", index=False)
print("wrote", name)
