#!/bin/zsh
# All storm-transformer variants, leave-one-storm-out, then the comparison with XGBoost.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
O=data/processed/cnn/transformer
until [ -f data/processed/cnn/emb_vit_mae.npz ]; do sleep 30; done
for v in attn noattn attn+map; do
  $PY -u cnn/storm_transformer.py --stage train --variant $v > $O/train_$v.log 2>&1
done
for m in vit_dino vit_mae; do
  $PY -u cnn/storm_transformer.py --stage train --variant attn+vit --vit $m > $O/train_vit_$m.log 2>&1
done
$PY -u cnn/storm_transformer.py --stage score > $O/score.log 2>&1
echo done > $O/all.done
