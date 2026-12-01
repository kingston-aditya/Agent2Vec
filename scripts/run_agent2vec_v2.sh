#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/work/YamadaU/asarkar/Agent2Vec"
OUTPUT_DIR="/work/YamadaU/asarkar/agent2vec_outputs/kinetics_future_v2"

accelerate launch --multi_gpu --num_processes 4 --mixed_precision bf16 \
    "$PROJECT_DIR/training/train_vla_decoder_v2.py" \
    --csv-path /bucket/YamadaU/Datasets/k400/annotations/train.csv \
    --video-dir /bucket/YamadaU/Datasets/k400/train/ \
    --output-dir "$OUTPUT_DIR" \
    --batch-size 4 \
    --gradient-accumulation-steps 8 \
    --mixed-precision bf16 \
    --frame-interval 0.25 \
    --num-metaqueries 16 \
    --spatial-grid 2 \
    --caption-dropout 0.2 \
    --mse-weight 1.0 \
    --spatial-weight 1.0 \
    --train-vision \
    --learning-rate 1e-4 \
    --vision-learning-rate 1e-5 \
    --max-steps 10000 \
    --eval-every 1000 \
    --val-max-samples 256 \
    --save-every 1000 \
    "$@"
