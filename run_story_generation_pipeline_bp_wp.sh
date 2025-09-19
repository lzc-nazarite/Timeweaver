source activate /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/conda_environment/lzc_nlp
task="story_generation"
lrs=(5e-5) 
batch=(64)
seeds=(5)
model="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/bart-large"
model_name="bart-large"
event_num=0
root="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/output_toe_try/"
logs="logs_toe_try"
file_suffix="{}_story_generation_wp_max500.json"
data_dir="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/data/original_processed_data/"
suffix="gen_with_rel_output_pipeline_story_input_bart_planning_event_final_storyline_warmup_cosine_epsion_1e-7_weight_decay_1e-3_wp"

for l in "${lrs[@]}"
do
  for s in "${batch[@]}"
  do
	    for seed in "${seeds[@]}"
	    do
          python3 /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/code/run_story_generation_pipeline_bp.py \
          --data_dir ${data_dir} \
          --model ${model} \
          --gradient_accumulation_steps 8 \
          --save_model \
          --task_name  ${task} \
          --gen_storyline_len 512 \
          --file_suffix ${file_suffix} \
          --train_batch_size ${s} \
          --eval_batch_size ${s} \
          --num_train_epochs 10 \
          --do_train \
          --do_eval \
          --input_event_num ${event_num} \
          --learning_rate ${l} \
          --seed ${seed} \
          --output_dir "${root}/${task}/${model_name}_batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix}" \
          > /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/luzhicong_queue/flashback/flashback_gen-main/${logs}/${task}/${model_name}/batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix} 2>&1
      done
    done
done