accelerate launch training/train_action_adapter.py \
  --dataset domino \
  --domino-root /bucket/YamadaU/asarkar/DOMINO/dataset/ \
  --domino-source zip \
  --encoder-checkpoint /path/to/v2_or_v3/checkpoint-5000 \
  --output-dir /bucket/YamadaU/asarkar/agent2vec_outputs/action_adapter_domino \
  --action-dim 14 \
  --action-horizon 8 \
  --batch-size 2 \
  --epochs 20