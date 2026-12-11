#!/bin/bash
# Queue: when the satellite pictures and boundary frames are in, give the line to the county tiles, then label the
# tiles, then retrain the county U-Net from scratch (joint_training/retrain_county.py = cnn/train_pretext.py in halves).
cd "$(dirname "$0")/.."
L=joint_training/logs
until grep -q "sat_now round 4" $L/sat_now.log && grep -q "boundary_frames done" $L/boundary_frames.log; do sleep 60; done
echo "sat + boundary downloads done $(date)" >> $L/queue.log
joint_training/fetch_all.sh s2 >> $L/fetch_s2.log 2>&1
echo "tiles done $(date): $(ls data/processed/cnn/tiles | wc -l) files" >> $L/queue.log
for r in 1 2 3; do caffeinate -i -s .venv/bin/python cnn/pretext_labels.py --workers 16 >> $L/labels.log 2>&1; done
echo "labels done $(date): $(ls data/processed/cnn/labels | wc -l) files" >> $L/queue.log
cp data/processed/cnn/pretext/history.csv joint_training/logs/pretext_history_anthony.csv 2>/dev/null
caffeinate -i -s env PYTHONPATH=$PWD/joint_training/.torch .venv/bin/python joint_training/retrain_county.py >> $L/pretext_train.log 2>&1
echo "county U-Net retrained $(date)" >> $L/queue.log
