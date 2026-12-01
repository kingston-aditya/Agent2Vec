accelerate launch --multi_gpu --num_processes 4 \
  /work/YamadaU/asarkar/Agent2Vec/training/train_vla_decoder.py \
  --dataset domino \
  --domino-root /bucket/YamadaU/asarkar/DOMINO \
  --caption-pool seen \
  --output-dir /work/YamadaU/asarkar/agent2vec_outputs/domino_future \
  --batch-size 4 \
  --gradient-accumulation-steps 4 \
  --mixed-precision bf16 \
  --resume /work/YamadaU/asarkar/agent2vec_outputs/kinetics_future/checkpoint-10000 \
  --additional-steps 10000
