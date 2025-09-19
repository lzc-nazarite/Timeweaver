# source activate /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/conda_environment/lzc_nlp
export NCCL_IB_DISABLE=1                  # 禁用InfiniBand
export NCCL_SOCKET_IFNAME=lo              # 强制使用本地回环
export NCCL_DEBUG=INFO                    # 显示详细日志
export NCCL_P2P_DISABLE=1                 # 关闭点对点通信
export TORCH_DISTRIBUTED_DEBUG=DETAIL     # 启用PyTorch分布式调试
task="story_generation"
lrs=(3e-5)   
batch=(32)  
seed=42     # 42, 5, 9998, 20016, 2025
event_num=0 
model="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/bart-large/"  # "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/bart-base/"
model_name="bart-large"
mode="original"  # 用于切换不同的测试数据集
num_gpu=4
master_port=29500

if [ "$mode" = "original" ]; then
  data_dir="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/data/update_processed_data/"
  file_suffix="{}_new_full_stop_story_generation_all_complete.json"
  root="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/output/"
elif [ "$mode" = "current" ]; then
  data_dir="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/data/processed_data/"
  file_suffix="fix_new_{}_story_generation_all_complete.json"
  root="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/output/"
fi

# 经过大量的上述实验，准备对load_balance_loss, router-z-loss以及mixture of experts的形式进行变换，同时要评测一下large模型的结果
suffix="gen_with_rel_output_pipeline_story_input_limited_0.1_hybrid_ewotrl_3_without_sharp_warmup_0.05_moe_1_epoch_10_balance_4e-3_router_3e-4"
# suffix="gen_with_rel_output_pipeline_story_input_limited_0.1_hybrid_ewotrl_3_without_sharp_warmup_0.05_moe_1_epoch_10_balance_5e-3_router_3e-4" 

# 加载预训练模型之后再进行一次测试
# suffix="gen_with_rel_output_pipeline_story_input_limited_0.1_hybrid_ewotrl_3_without_sharp_warmup_0.05_moe_1_epoch_10_balance_4e-3_router_3e-4_pretraining_1e-5"
# suffix="gen_with_rel_output_pipeline_story_input_limited_0.1_hybrid_ewotrl_3_without_sharp_warmup_0.05_moe_1_epoch_10_balance_4e-3_router_3e-4_pretraining_5e-6"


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
      --task_name  ${task} \
      --toe_flag "True" \
      --file_suffix ${file_suffix} \
      --eval_batch_size 24 \
      --num_train_epochs 10 \
      --learning_rate ${l} \
      --input_event_num ${event_num} \
      --seed ${seed} \
      --model_dir "${root}/${task}/${model_name}_batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix}/"
  done
done