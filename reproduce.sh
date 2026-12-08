#!/bin/sh
# Main protocol: refit every number in the paper from the run rows (a few seconds, no training):
# best loss per depth and unique-token level, best depth, the fixed-parameter comparison, the five
# rule scores and both figures. runs/index_rows.jsonl holds the 322 reused rows (collected from
# earlier studies by analysis/collect.py); runs/new.jsonl holds the new width-32 rows.
# With TRAIN=1 also rerun grid.jsonl: 5 width-32 runs of 6-10 s on
# the server (128 steps); 1 layer beats 2 and 4 layers at 1 and 16 epochs.
set -e
cd "$(dirname "$0")"
python3 analysis/depth_analysis.py
if [ "${TRAIN:-0}" = "1" ]; then
  [ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
  rm -f runs/repro.jsonl
  python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
  python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
fi
