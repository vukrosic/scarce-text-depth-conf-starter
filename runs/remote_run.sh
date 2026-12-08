#!/bin/bash
# Runs the cells of a grid file on a rented CPU server in 2 lanes; a run starts only when the 1-min load is under 3
# (the lane stops after 10 min of waiting; it never starts a run at load 3 or more).
# usage: remote_run.sh grid.jsonl out.jsonl lane nlanes
cd /root/scarce-text-depth-starter
GRID=$1; OUT=$2; LANE=$3; NL=$4
i=0
while IFS= read -r line; do
  if [ $((i % NL)) -eq $LANE ]; then
    tag=$(echo "$line" | /opt/venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["tag"])')
    if ! grep -q "\"$tag\"" "$OUT" 2>/dev/null; then
      args=$(echo "$line" | /opt/venv/bin/python -c 'import json,sys; a=json.load(sys.stdin)["args"]; print(" ".join(f"--{k} {v}" for k,v in a.items()))')
      ok=0
      for t in $(seq 1 120); do
        l=$(cut -d" " -f1 /proc/loadavg)
        if awk "BEGIN{exit !($l < 3.0)}"; then ok=1; break; fi
        sleep 5
      done
      if [ $ok -eq 0 ]; then echo "lane $LANE gives up: load stayed >= 3 for 10 min"; exit 0; fi
      echo "lane $LANE start $tag load $(cut -d' ' -f1 /proc/loadavg) $(date +%T)"
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 /opt/venv/bin/python testbed/train.py --data data/fineweb_v1024 $args --tag $tag --out $OUT --device cpu --threads 1 > /dev/null
      tail -1 $OUT | /opt/venv/bin/python -c 'import json,sys; r=json.load(sys.stdin); print("  done", r["tag"], r["val_loss"], r["seconds"])'
    fi
  fi
  i=$((i+1))
done < "$GRID"
