task="story_generation"
lrs=(1e-4)
batch=(48)
seeds=(5)
device="2"
model="/workspace/huggingface/hub/models--facebook--bart-base/snapshots/84358834e73de6a82c22cec1d90eb45ef4f6eba5"
model_name="facebook/bart-base"
event_num=0
root="../output/"
# suffix="gen_with_rel_pipeline_story_input_wp_max500_rl"
suffix="gen_with_rel_pipeline_pretrain_story_input_wp_max500_rl"

load_model_dir="/workspace/flashback/flashback_gen-main/pretrain_ckpt/bart-base_batch_32_lr_5e-5_seed_5_event_0_pretrain_with_rel_5sents_output_1M/pytorch_model.bin"
# --load_model ${load_model_dir} \

for l in "${lrs[@]}"
do
  for s in "${batch[@]}"
  do
	    for seed in "${seeds[@]}"
	    do
          nohup python run_story_generation_pipeline_rl.py \
          --load_model ${load_model_dir} \
          --data_dir "../data/" \
          --model ${model} \
          --gradient_accumulation_steps 8 \
          --save_model \
          --task_name  ${task} \
          --gen_storyline_len 512 \
          --file_suffix "_story_generation_wp_max500.json" \
          --device_num ${device} \
          --train_batch_size ${s} \
          --eval_batch_size ${s} \
          --num_train_epochs 10 \
          --do_train \
          --do_eval \
          --input_event_num ${event_num} \
          --learning_rate ${l} \
          --seed ${seed} \
          --output_dir "${root}${task}/${model_name}_batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix}" \
          > ../logs/${task}/${model_name}_batch_${s}_lr_${l}_seed_${seed}_event_${event_num}_${suffix} 2>&1 &
      done
    done
done