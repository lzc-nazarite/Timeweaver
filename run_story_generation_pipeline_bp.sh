source activate /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/conda_environment/lzc_nlp
task="story_generation"
lrs=(5e-5)  # 这里就尝试2e-5和5e-5即可
batch=(32)  # 分别要尝试(8, 16, 32)
seeds=(5)  # 随机种子尝试5，9998.20016即可
model="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/bart-large"
model_name="bart-large"
event_num=0
mode="original"  # here, you can only choose original, current, new to represent the different datasets

# 这里记录一系列的suffix
suffix="gen_with_rel_output_pipeline_story_input_bart_planning_event_final_storyline_warmup_cosine_epsion_1e-7_weight_decay_1e-3_multi_run_5"
#suffix="gen_with_rel_output_pipeline_story_input_bart_planning_event_final_storyline_warmup_cosine_epsion_1e-7_weight_decay_1e-3_multi_run_9998"
#suffix="gen_with_rel_output_pipeline_story_input_bart_planning_event_final_storyline_warmup_cosine_epsion_1e-7_weight_decay_1e-3_multi_run_20016"

if [[ "$mode" = "original" ]]; then
  data_dir="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/data/original_processed_data/"
  file_suffix="{}_new_full_stop_story_generation_all_complete.json"
  root="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/output_toe_try/"
  logs="logs_toe_try"

elif [[ "$mode" = "current" ]]; then
  data_dir="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/data/processed_data/"
  file_suffix="fix_new_{}_story_generation_all_complete.json"
  root="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/output/"
  logs="logs"
fi


for l in "${lrs[@]}"
do
  for s in "${batch[@]}"
  do
	    for seed in "${seeds[@]}"
	    do
          python3 /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/code/run_story_generation_pipeline_bp.py \
          --data_dir ${data_dir} \
          --model ${model} \
          --save_model \
          --task_name  ${task} \
          --file_suffix ${file_suffix} \
          --train_batch_size ${s} \
          --eval_batch_size ${s} \
          --num_train_epochs 10 \
          --max_seq_length 72 \
          --do_train \
          --do_eval \
          --input_event_num ${event_num} \
          --learning_rate ${l} \
          --seed ${seed} \
          --output_dir "${root}${task}/${model_name}_batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix}" \
          > /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/${logs}/${task}/${model_name}/batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix} 2>&1
      done
    done
done