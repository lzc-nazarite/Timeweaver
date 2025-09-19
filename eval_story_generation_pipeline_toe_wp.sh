# source activate /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/conda_environment/lzc_nlp
export NCCL_IB_DISABLE=1                  # 禁用InfiniBand
export NCCL_SOCKET_IFNAME=lo              # 强制使用本地回环
export NCCL_DEBUG=INFO                    # 显示详细日志
export NCCL_P2P_DISABLE=1                 # 关闭点对点通信
export TORCH_DISTRIBUTED_DEBUG=DETAIL     # 启用PyTorch分布式调试
task="story_generation"
lrs=(2e-4) # 1e-5, 1.5e-5, 2e-5, 2.5e-5, 3e-5
batch=(16)    # 稳定是32
seed=42       # 默认用42就可以
event_num=0
model="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/bart-base/"  # 这里是base模型和large模型都要跑
model_name="bart-base"
mode="original"  # 用于切换不同的测试数据集
num_gpu=4
master_port=29500

if [ "$mode" = "original" ]; then
  data_dir="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/data/original_processed_data/"
  # data_dir="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/data/update_processed_data/"
  file_suffix="{}_story_generation_wp_baseline_final.json"
  root="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/output/"
elif [ "$mode" = "current" ]; then
  data_dir="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/data/processed_data/"
  file_suffix="fix_new_{}_story_generation_all_complete.json"
  root="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/output/"
fi

# 这两个模型都要进行评测
suffix="gen_with_rel_output_pipeline_story_input_limited_0.1_hybrid_ewotrl_3_without_sharp_warmup_0.05_moe_1_epoch_10_balance_4e-3_router_3e-4_wp"

# 经过预训练的实验，开始pretrained的进行训练
# suffix="gen_with_rel_output_pipeline_story_input_limited_0.1_hybrid_ewotrl_3_without_sharp_warmup_0.05_moe_1_epoch_10_balance_4e-3_router_3e-4_pretraining_1e-5_wp"

for l in "${lrs[@]}"
do
  for s in "${batch[@]}"
  do
      python -m torch.distributed.launch \
      --nproc_per_node ${num_gpu} \
      --master_port ${master_port} \
      /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/code/eval_story_generation_pipeline_toe.py \
      --data_dir ${data_dir} \
      --model ${model} \
      --topk_sample \
      --task_name  ${task} \
      --gen_storyline_len 512 \
      --toe_flag "True" \
      --file_suffix ${file_suffix} \
      --eval_batch_size 2 \
      --num_train_epochs 10 \
      --learning_rate ${l} \
      --input_event_num ${event_num} \
      --seed ${seed} \
      --model_dir "${root}/${task}/${model_name}_batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix}/"
  done
done