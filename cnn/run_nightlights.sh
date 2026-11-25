#!/bin/zsh
# Step 4 after the night-light labels: cell table, cell XGBoost, cell CNN, county tests.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
L=data/processed/cnn/nightlights
until grep -q "mean within-storm\|Traceback" data/processed/cnn/nightlights.log; do sleep 60; done
$PY -u cnn/nightlight_model.py --stage table > $L/step_table.log 2>&1 || exit 1
$PY -u cnn/nightlight_model.py --stage xgb > $L/step_xgb.log 2>&1
$PY -u cnn/nightlight_cnn.py --epochs 12 > $L/step_cnn.log 2>&1 && \
  $PY -u cnn/nightlight_model.py --stage county > $L/step_county.log 2>&1
echo done > $L/step_all.done
