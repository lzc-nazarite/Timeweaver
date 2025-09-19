task="story_generation"
lrs=(5e-5)
batch=(32)
seed=13
device="1"
event_num=0
model="/home/hadoop-aipnlp/luzhicong/bart-base"
model_name="bart-base"
mode="current"  # 用于切换不同的测试数据集

if [ "$mode" = "original" ]; then
  data_dir="/home/hadoop-aipnlp/luzhicong/flashback/flashback_gen-main/data/original_processed_data/"
  file_suffix="{}_new_full_stop_story_generation_all_complete.json"
  root="/home/hadoop-aipnlp/luzhicong/flashback/flashback_gen-main/original_output/"
  logs="original_logs"
elif [ "$mode" = "current" ]; then
  data_dir="/home/hadoop-aipnlp/luzhicong/flashback/flashback_gen-main/data/processed_data/"
  file_suffix="fix_new_{}_story_generation_all_complete.json"
  root="/home/hadoop-aipnlp/luzhicong/flashback/flashback_gen-main/output/"
  logs="logs"
fi

# 它们可以在不同的数据集情况下进行测试
# suffix="gen_with_rel_output_pipeline_story_input_bp"
suffix='gen_with_rel_output_pipeline_story_input_otrl'
# suffix="gen_with_rel_output_pipeline_story_input_limited_otrl"
# suffix="gen_with_rel_output_pipeline_story_input_limited_otrl_dynamic"
# suffix="gen_with_rel_output_pipeline_story_input_limited_otrl_dynamic_hybrid"

for l in "${lrs[@]}"
do
  for s in "${batch[@]}"
  do
      python eval_story_generation_pipeline_bp.py \
      --data_dir ${data_dir} \
      --model ${model} \
      --task_name  ${task} \
      --file_suffix ${file_suffix} \
      --device_num ${device} \
      --eval_batch_size 32 \
      --num_train_epochs 10 \
      --learning_rate ${l} \
      --input_event_num ${event_num} \
      --seed ${seed} \
      --model_dir "${root}/${task}/${model_name}_batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix}/"
  done
done