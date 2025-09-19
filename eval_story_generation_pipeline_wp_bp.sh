task="story_generation"
lrs=(2e-4)
batch=(48)
seed=66666
device="7"
event_num=0
model="/workspace/huggingface/hub/models--facebook--bart-base/snapshots/84358834e73de6a82c22cec1d90eb45ef4f6eba5"
model_name="facebook/bart-base"

# suffix="gen_with_rel_output_pipeline_story_input_bp_wp_max500"
suffix="gen_with_rel_output_pipeline_pretrain_story_input_bp_wp_max500"

root="../output/${task}/"   # 测试的普通版本就放这里

for l in "${lrs[@]}"
do
  for s in "${batch[@]}"
  do
      python eval_story_generation_pipeline_bp.py \
      --data_dir "../data/" \
      --model ${model} \
      --topk_sample \
      --task_name  ${task} \
      --gen_storyline_len 512 \
      --file_suffix "_story_generation_wp_baseline_final.json" \
      --device_num ${device} \
      --eval_batch_size 2 \
      --num_train_epochs 10 \
      --learning_rate ${l} \
      --input_event_num ${event_num} \
      --seed ${seed} \
      --model_dir "${root}/${model_name}_batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix}/"
  done
done
