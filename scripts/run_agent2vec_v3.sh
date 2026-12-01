#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/work/YamadaU/asarkar/Agent2Vec"
OUTPUT_DIR="/work/YamadaU/asarkar/agent2vec_outputs/kinetics_future_v3"

accelerate launch --multi_gpu --num_processes 4 --mixed_precision bf16 \
    "$PROJECT_DIR/training/train_vla_decoder_v3.py" \
    --csv-path /bucket/YamadaU/Datasets/k400/annotations/train.csv \
    --video-dir /bucket/YamadaU/Datasets/k400/train/ \
    --output-dir "$OUTPUT_DIR" \
    --batch-size 4 \
    --gradient-accumulation-steps 4 \
    --mixed-precision bf16 \
    --frame-interval 0.25 \
    --num-metaqueries 16 \
    --spatial-grid 4 \
    --caption-dropout 0.2 \
    --mse-weight 1.0 \
    --spatial-weight 1.0 \
    --no-train-vision \
    --learning-rate 1e-4 \
    --vision-learning-rate 1e-5 \
    --max-steps 10000 \
    --eval-every 1000 \
    --val-max-samples 256 \
    --save-every 1000 \
    "$@"
