#!/usr/bin/env bash
# Re-run for the paper review: SmolLM2-135M with two-stage training (projector first, LM frozen).
# Kaggle: GPU T4, Internet on, input dataset raddar/chest-xrays-indiana-university.
set -euo pipefail
pip install -q -r requirements.txt
DATA=$(dirname "$(find /kaggle/input -name indiana_reports.csv | head -1)")
echo "data: $DATA"
python -m tinycxr.features --data-root "$DATA" --encoder microsoft/rad-dino --out features/rad-dino.pt
for seed in 0 1 2; do
  python -m tinycxr.train --variant pretrained --data-root "$DATA" --features features/rad-dino.pt \
    --seed $seed --stage1-epochs 3 --epochs 18 --out runs/pretrained2stage_rad-dino_seed$seed
done
mkdir -p /kaggle/working/cxr && cp -r runs/pretrained2stage_rad-dino_seed* /kaggle/working/cxr/
rm -f /kaggle/working/cxr/*/best.pt
echo CXR_DONE
