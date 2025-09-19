# source activate /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/conda_environment/lzc_nlp
export NCCL_IB_DISABLE=1                  # 禁用InfiniBand
export NCCL_SOCKET_IFNAME=lo              # 强制使用本地回环
export NCCL_DEBUG=INFO                    # 显示详细日志
export NCCL_P2P_DISABLE=1                 # 关闭点对点通信
export TORCH_DISTRIBUTED_DEBUG=DETAIL     # 启用PyTorch分布式调试
task="story_generation"
lrs=(2e-4)   # base的batch size和lr分别用(64, 2e-4), large的bath size和lr分别用(64, 5e-5) 
batch=(16)   # 这里要设置成64的
seeds=(42)   # 42, 5, 9998, 20016, 2025
model="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/bart-base"
model_name="bart-base"
event_num=0
alpha=2.5
beta=0.1
gamma=0.7
iteration=5
mode="original"  # here, you can only choose original, current, new to represent the different datasets
limited="True"
hybrid="True"
toe_flag="True"
eval_batch_size=32s
num_gpu=8
master_port=29500
num_train_epochs=10
limited_ratio=0.1    # 多少比例的limited ratio
warmup_proportion=0.05
root="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/output/"
logs="logs"

load_model="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/selective_ckpts/bsz_10_lb_4e-3_rz_3e-4_lr_1e-5_epoch_15.pt"
#load_model="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/selective_ckpts/bsz_10_lb_4e-3_rz_3e-4_lr_5e-6_epoch_15.pt"

# 经过大量的上述实验，准备对load_balance_loss, router-z-loss以及mixture of experts的形式进行变换(base模型/large模型)
# suffix="gen_with_rel_output_pipeline_story_input_limited_0.1_hybrid_ewotrl_3_without_sharp_warmup_0.05_moe_1_epoch_10_balance_4e-3_router_3e-4_wp"

# 经过预训练的实验，开始pretrained的进行训练 (base模型/large模型)
suffix="gen_with_rel_output_pipeline_story_input_limited_0.1_hybrid_ewotrl_3_without_sharp_warmup_0.05_moe_1_epoch_10_balance_4e-3_router_3e-4_pretraining_1e-5_wp"
# suffix="gen_with_rel_output_pipeline_story_input_limited_0.1_hybrid_ewotrl_3_without_sharp_warmup_0.05_moe_1_epoch_10_balance_4e-3_router_3e-4_pretraining_5e-6_wp"

for l in "${lrs[@]}"
do
  for s in "${batch[@]}"
  do
	    for seed in "${seeds[@]}"
	    do
          python -m torch.distributed.launch \
          --nproc_per_node ${num_gpu} \
          --master_port ${master_port} \
          /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/code/run_story_generation_pipeline_toe_wp.py \
          --load_model ${load_model} \
          --data_dir "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/data/update_processed_data/" \
          --model ${model} \
          --gradient_accumulation_steps 1 \
          --save_model \
          --limited ${limited} \
          --limited_ratio ${limited_ratio} \
          --warmup_proportion ${warmup_proportion} \
          --hybrid ${hybrid} \
          --toe_flag ${toe_flag} \
          --task_name  ${task} \
          --gen_storyline_len 512 \
          --file_suffix "{}_story_generation_wp_max500.json" \
          --train_batch_size ${s} \
          --eval_batch_size ${s} \
          --num_train_epochs 10 \
          --do_train \
          --do_eval \
          --alpha ${alpha} \
          --beta ${beta} \
          --gamma ${gamma} \
          --iteration ${iteration} \
          --input_event_num ${event_num} \
          --learning_rate ${l} \
          --seed ${seed} \
          --output_dir "${root}/${task}/${model_name}_batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix}" \
          > /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/${logs}/${task}/${model_name}_batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix} 2>&1
      done
    done
done