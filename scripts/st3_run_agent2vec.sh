export OUTPUT_DIR="/work/YamadaU/asarkar/agent2vec_outputs/"
export CACHE_DIR="/work/YamadaU/asarkar/agent2vec_outputs/weights"

accelerate launch /work/YamadaU/asarkar/Agent2Vec/training/train_agent_sft_stage3.py \
    --output_dir=$OUTPUT_DIR \
    --train_batch_size=16 \
    --gradient_accumulation_steps=1 \
    --learning_rate=10e-5 \
    --max_grad_norm=1.0 \
    --mixed_precision="bf16" \
    --lr_scheduler="cosine" \
    --lr_warmup_steps=5000 \
    --max_train_steps=35000 \
    --checkpointing_steps=1000 \
    --resume_from_checkpoint=$OUTPUT_DIR \
    --cache_dir=$CACHE_DIR
