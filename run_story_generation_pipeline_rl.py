# coding=utf-8
# Copyright 2018 The Google AI Language Team Authors and The HugginFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""BERT finetuning runner."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
import logging
import argparse
import json
import random
from tqdm import tqdm, trange
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from torch.nn import CrossEntropyLoss
from transformers import AutoTokenizer, T5ForConditionalGeneration, BartForConditionalGeneration
from utils import *
from optimization import *
from pathlib import Path
import re
from collections import Counter

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

PYTORCH_PRETRAINED_ROBERTA_CACHE = Path(os.getenv('PYTORCH_PRETRAINED_ROBERTA_CACHE',
                                                  Path.home() / '.pytorch_pretrained_roberta'))


def shift_tokens_right(input_ids, pad_token_id):     # 这里其实不是很理解为什么要这么做，这个本质上就是bart模型进行的操作，作者这里要手动求它的loss，是为了给storyline模型一个reward,好好看一下bart模型
    """ Shift input ids one token to the right, and wrap the last non pad token (usually <eos>).
        This is taken directly from modeling_bart.py
        输入的input_ids是一个二维的tensor
    """
    # torch中的深度复制
    prev_output_tokens = input_ids.clone()
    # 计算每一个input_ids中pad_token_id的个数,本质上是要获得每一个样本中第一个非pad的token的索引位置，扩展一个维度是为了配合gather函数
    # 本质上对应的是2，也就是</s>对应的位置，但是现在在开头也包含了索引
    index_of_eos = (input_ids.ne(pad_token_id).sum(dim=1) - 1).unsqueeze(-1)
    # 取出每一个样本对应非padding词汇的最后一个位置作为它的第一个位置，本质上也就是</s>
    prev_output_tokens[:, 0] = input_ids.gather(1, index_of_eos).squeeze()
    # 相当于对非padding的位置整体向右移动一位
    prev_output_tokens[:, 1:] = input_ids[:, :-1]
    prev_output_tokens.masked_fill_(prev_output_tokens == -100, pad_token_id)
    return prev_output_tokens


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cnt(loss):
    # 本质上就是计算每一个样本中loss的非零值
    cnter = torch.Tensor([torch.count_nonzero(l) for l in loss])
    cnter.require_grad = False
    return cnter.to(device)


def main():
    parser = argparse.ArgumentParser()
    ## Required parameters，输入的参数和非强化学习模块几乎是差不多的
    parser.add_argument("--data_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The input data dir. Should contain the .json files (or other data files) for the task.")
    parser.add_argument("--model", default=None, type=str, required=True,
                        help="pre-trained model selected in the list: "
                             "allenai/unifiedqa-t5-{small, base, large ...} ")
    parser.add_argument("--task_name",
                        default=None,
                        type=str,
                        required=True,
                        help="The name of the task to train.")
    parser.add_argument("--output_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--file_suffix",
                        default=None,
                        type=str,
                        required=True,
                        help="unique identifier for data file")
    ## Other parameters
    parser.add_argument("--max_seq_length",
                        default=32, # 8 * 8 * 5
                        type=int,
                        help="The maximum total input sequence length after WordPiece tokenization. \n"
                             "Sequences longer than this will be truncated, and sequences shorter \n"
                             "than this will be padded.")
    parser.add_argument("--gen_storyline_len",
                        default=128,  # 8 * 8 * 5
                        type=int,
                        help="The maximum length for generated storyline.")
    parser.add_argument("--sub_sample",
                        default=0, # 8 * 8 * 5
                        type=int,
                        help="0 means full data; otherwise, use K random sample for training")
    parser.add_argument("--do_train",
                        action='store_true',
                        help="Whether to run training.")
    parser.add_argument("--finetune",
                        action='store_true',
                        help="Whether to finetune LM.")
    parser.add_argument("--do_eval",
                        action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument('--pos_weight',
                        type=int,
                        default=1,
                        help="positive weight on label 1")
    parser.add_argument("--load_model",
                        type=str,
                        help="pretrained model dir",
                        default="")
    parser.add_argument("--do_lower_case",
                        action='store_true',
                        help="Set this flag if you are using an uncased model.")
    parser.add_argument("--train_batch_size",
                        default=64,
                        type=int,
                        help="Total batch size for training.")
    parser.add_argument("--eval_batch_size",
                        default=32,
                        type=int,
                        help="Total batch size for eval.")
    parser.add_argument("--mlp_hid_size",
                        default=64,
                        type=int,
                        help="hid dimension for MLP layer.")
    parser.add_argument("--learning_rate",
                        default=5e-5,
                        type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--num_train_epochs",
                        default=3.0,
                        type=float,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--warmup_proportion",
                        default=0.1,
                        type=float,
                        help="Proportion of training to perform linear learning rate warmup for. "
                             "E.g., 0.1 = 10%% of training.")
    parser.add_argument("--no_cuda",
                        action='store_true',
                        help="Whether not to use CUDA when available")
    parser.add_argument("--local_rank",
                        type=int,
                        default=-1,
                        help="local_rank for distributed training on gpus")
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help="random seed for initialization")
    parser.add_argument('--gradient_accumulation_steps',
                        type=int,
                        default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument('--fp16',
                        action='store_true',
                        help="Whether to use 16-bit float precision instead of 32-bit")
    parser.add_argument('--loss_scale',
                        type=float, default=0,
                        help="Loss scaling to improve fp16 numeric stability. Only used when fp16 set to True.\n"
                             "0 (default value): dynamic loss scaling.\n"
                             "Positive power of 2: static loss scaling value.\n")
    parser.add_argument('--cuda',
                        type=str,
                        default="",
                        help="cuda index")
    parser.add_argument('--save_model',
                        action='store_true',
                        help="save best or not")
    parser.add_argument('--device_num',
                        type=str,
                        default="0",
                        help="cuda device number")
    parser.add_argument('--input_event_num',
                        type=int,
                        default=1,
                        help="input event number")
    parser.add_argument('--mu',
                        type=int,
                        default=0,
                        help="exponential decay factor")
    parser.add_argument('--num_beams',
                        type=int,
                        default=4,
                        help="number of beams; default 4 (bart)")
    args = parser.parse_args()

    # 按数学顺序设置当前GPU的序号
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # 设置当前使用的GPU
    torch.cuda.set_device(torch.device('cuda:%s' % args.device_num))

    # 调整是否使用GPU，以及使用GPU的情况下，是否使用分布式训练
    if args.local_rank == -1 or args.no_cuda:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        logger.info(torch.cuda.current_device())
        n_gpu = len(args.device_num.split(','))
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        n_gpu = 1
        # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
        torch.distributed.init_process_group(backend='nccl')

    logger.info("device: {} n_gpu: {}, distributed training: {}, 16-bits training: {}".format(
        device, n_gpu, bool(args.local_rank != -1), args.fp16))

    if args.gradient_accumulation_steps < 1:
        raise ValueError("Invalid gradient_accumulation_steps parameter: {}, should be >= 1".format(
            args.gradient_accumulation_steps))
    # 真实的可以用于更新网络梯度大小的batch的个数
    args.train_batch_size = int(args.train_batch_size / args.gradient_accumulation_steps)
    # fix all random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    use_relation = True if "with_rel" in args.output_dir else False
    no_struct = True if "no_struct" in args.output_dir else False
    use_story_input = True if "story_input" in args.output_dir else False

    if not use_relation:
        logger.info('not using temporal prompt!')
    if no_struct:
        logger.info('not using structured storyline!')
    if not use_story_input:
        logger.info('not using story input!')

    if n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

    if not args.do_train and not args.do_eval:
        raise ValueError("At least one of `do_train` or `do_eval` must be True.")

    if os.path.exists(args.output_dir) and os.listdir(args.output_dir) and args.do_train and not args.load_model:
        raise ValueError("Output directory ({}) already exists and is not empty.".format(args.output_dir))

    os.makedirs(args.output_dir, exist_ok=True)

    task_name = args.task_name.lower()
    logger.info("current task is " + str(task_name))

    # construct model
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if no_struct:
        num_added_toks = tokenizer.add_tokens(['<eoe>'])
    else:
        num_added_toks = tokenizer.add_tokens(['<eoe>', '<before>', '<after>', '<vague>'])

    logger.info('We have added %s tokens' % num_added_toks)

    if "t5" in args.model:
        model = T5ForConditionalGeneration.from_pretrained(args.model)
        story_model = T5ForConditionalGeneration.from_pretrained(args.model)
    if "bart" in args.model:
        # 用的是facebook/bart-base模型
        model = BartForConditionalGeneration.from_pretrained(args.model)
        story_model = BartForConditionalGeneration.from_pretrained(args.model)

    # 调整加入的token对应的embedding，不过只在embedding matrix的最后加入即可，storyline模型和story模型用的分词是一样的，词汇表的大小也是一样的
    model.resize_token_embeddings(len(tokenizer))
    story_model.resize_token_embeddings(len(tokenizer))

    if args.load_model:
        # 载入生成故事线的预训练模型
        logger.info(args.load_model)
        model_state_dict = torch.load(args.load_model, map_location=device)
        model.load_state_dict(model_state_dict)
    else:
        logger.info('not using the pretrained storyline model!')

    model.to(device)
    story_model.to(device)
    if args.do_train:
        with open("%s%s%s" % (args.data_dir, "train", args.file_suffix)) as infile:
            train_data = json.load(infile)

        if args.sub_sample > 0:
            random.Random(args.seed).shuffle(train_data)
            train_data = train_data[:args.sub_sample]

        if 'wp' in args.file_suffix:
            train_features = convert_to_wp_features(train_data, input_event_num=args.input_event_num,
                                                    use_relation=use_relation, no_struct=no_struct, is_eval=True,
                                                    use_story_input=use_story_input)
        else:
            # 构建训练集的特征，返回的是一个list(dict)对象,dict中的每一项对应的都是一个sample的若干必备属性
            train_features = convert_graph_to_features(train_data, input_event_num=args.input_event_num,
                                                              use_relation=use_relation, no_struct=no_struct,
                                                              is_eval=True,
                                                              use_story_input=use_story_input)

        num_train_steps = int(
            len(train_features) / args.train_batch_size / args.gradient_accumulation_steps * args.num_train_epochs)
        # 抽取其中的每一项特征，返回的是一个list(),list中的每一项都代表一项内容的字符串
        all_inputs = select_field(train_features, 'inputs')
        # 对其中的内容用encoder进行编码，tokenize会为每一个字符串加一个<s>的token，id为0，并且不够长度的地方用<pad>，对应token_id为1，还会在tokenize结束的时候加一个</s>的标签，对应的id是2
        encoded_inputs = tokenizer(all_inputs, padding=True, truncation=True, return_tensors="pt")

        # 抽取出其中的部分，返回的都是一个list(list)的对象，后面的依此类推，注意这里的attention mask遮挡的是pad的位置
        all_input_ids = encoded_inputs['input_ids']
        all_input_mask = encoded_inputs['attention_mask']

        all_labels = select_field(train_features, 'labels')
        encoded_outputs = tokenizer(all_labels, padding=True, truncation=True, return_tensors="pt")

        all_output_ids = encoded_outputs['input_ids']
        all_output_mask = encoded_outputs['attention_mask']

        all_stories = select_field(train_features, 'story')
        encoded_outputs_stories = tokenizer(all_stories, padding=True, truncation=True, return_tensors="pt")

        all_output_ids_stories = encoded_outputs_stories['input_ids']
        all_output_mask_stories = encoded_outputs_stories['attention_mask']

        if use_story_input:
            all_story_inputs = select_field(train_features, 'story_input')

        # 用于标记组成当前batch的是哪些样本的标号
        all_key_indices = torch.tensor(list(range(len(all_labels))), dtype=torch.long)

        logger.info("id_size: {}, mask_size: {}, instance_key_size: {}, label_size: {}, story_size: {}".format(
            all_input_ids.size(), all_input_mask.size(), all_key_indices.size(), all_output_ids.size(),
            all_output_ids_stories.size()))

        # 构成训练集
        train_data = TensorDataset(all_input_ids, all_input_mask, all_key_indices,
                                   all_output_ids, all_output_mask, all_output_ids_stories, all_output_mask_stories)
        # 加载验证集的数据
        if 'wp' in args.file_suffix:
            dev_file_suffix = args.file_suffix
        else:
            dev_file_suffix = args.file_suffix.split('_new_full_stop')[1]
        with open("%s%s%s" % (args.data_dir, "dev", dev_file_suffix)) as infile:
            eval_data = json.load(infile)

        if 'wp' in args.file_suffix:
            eval_features = convert_to_wp_features(eval_data, input_event_num=args.input_event_num,
                                                    use_relation=use_relation, no_struct=no_struct, is_eval=True,
                                                    use_story_input=use_story_input)
        else:
            eval_features = convert_graph_to_features(eval_data, input_event_num=0, is_eval=True,
                                                      use_relation=use_relation, no_struct=no_struct,
                                                      use_story_input=use_story_input)

        # free memory
        del train_features

        # 训练过程如果不采用分布式则采用随机抽样即可
        if args.local_rank == -1:
            train_sampler = RandomSampler(train_data)
        else:
            train_sampler = DistributedSampler(train_data)

        train_dataloader = DataLoader(train_data, sampler=train_sampler, batch_size=args.train_batch_size)
        model.train()
        story_model.train()

        # 根据是否分布式采用的模型保存策略
        model_to_save = model.module if hasattr(model, 'module') else model  # Only save the model it-self
        output_model_file = os.path.join(args.output_dir, "pytorch_model.bin")
        model_to_save_s = model.module if hasattr(story_model, 'module') else story_model
        output_model_file_s = os.path.join(args.output_dir, "pytorch_model_s.bin")
        output_perf_file = os.path.join(args.output_dir, "dev_perf.txt")

        # 将两个模型的数据拼在一起
        param_optimizer = list(model.named_parameters()) + list(story_model.named_parameters())
        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
            {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]
        # 采用优化器每一步实际更新的步数
        t_total = num_train_steps

        if args.fp16:
            try:
                from apex.optimizers import FusedAdam
                from apex import amp
            except ImportError:
                raise ImportError(
                    "Please install apex from https://www.github.com/nvidia/apex to use distributed and fp16 training.")
            optimizer = FusedAdam(optimizer_grouped_parameters,
                                  lr=args.learning_rate,
                                  bias_correction=False)
            model, optimizer = amp.initialize(model, optimizer, opt_level="O1")
        else:
            # 采用BERT中专用的BERTAdam优化器
            optimizer = BertAdam(optimizer_grouped_parameters,
                                 lr=args.learning_rate,
                                 warmup=args.warmup_proportion,
                                 t_total=t_total)

        # 分布式训练要采用的操作
        if n_gpu > 1:
            model = torch.nn.DataParallel(model)

        # 记录的是真正执行梯度更新的step
        global_step = 0
        best_eval_perplexity = float('inf')
        for epoch in trange(int(args.num_train_epochs), desc="Epoch"):
            # 每一个batch中训练的loss
            tr_loss, tr_acc_start, tr_acc_end = 0.0, 0.0, 0.0
            # 当前已经迭代了多少样本，以及迭代了多少个batch，这个是真实记录的，和accumulation step无关
            nb_tr_examples, nb_tr_steps = 0, 0
            # storyline_loss_record = []
            # story_loss_record = []
            for step, batch in enumerate(tqdm(train_dataloader, desc="Iteration")):
                batch = tuple(t.to(device) for t in batch)
                # 取出一个batch的内容
                input_ids, input_masks, instance_indices, output_ids, output_masks, output_ids_s, output_masks_s = batch
                if 't5' in args.model:
                    loss, _, _, _ = model(input_ids, attention_mask=input_masks,
                                      labels=output_ids, decoder_attention_mask=output_masks)
                    loss_s = 0.0
                else:
                    # 对BART模型而言，当decoder不进行输出的时候，模型默认将encoder端的输入向右移动一个位置作为decoder的输入，并且在开头加上</s>的标签
                    decoder_output_ids = shift_tokens_right(output_ids, tokenizer.pad_token_id)
                    # 在编码端输入带mask的不完整的故事线，在解码器采用auto-gressive的方式逐步生成真实的故事线模型，本质上还是为了符合BART模型的去噪预训练
                    output = model(input_ids, attention_mask=input_masks,
                                   decoder_input_ids=decoder_output_ids)
                    lm_logits = output[0]
                    # 定义交叉熵损失函数
                    ce_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id, reduction='none')
                    # 输出对应的交叉熵损失函数，当ground truth的id为pad时候，这一项的loss是不计算的
                    loss = ce_loss_fct(lm_logits.view(-1, lm_logits.shape[-1]), output_ids.view(-1))
                    loss = loss.view(output_ids.size(0), -1)

                    # 做一个生成故事线的工作，得到模型预测的故事线，特别要注意的是整个模型生成的效果与这个长度的控制参数非常重要，这里的max_length
                    storylines = model.generate(input_ids, attention_mask=input_masks,
                                                max_length=args.gen_storyline_len, num_beams=args.num_beams)
                    # 判断有多大的比例采用ground truth的storyline,或者是直接就使用生成的storyline
                    p = args.mu / (args.mu + np.exp(global_step / args.mu)) if args.mu != 0 else 0.0

                    if use_story_input:  # 结合groundtruth构成新的storyline
                        storylines = make_new_story_input(storylines[:, 2:], output_ids, tokenizer, all_story_inputs,
                                                          instance_indices, thresh=p)
                    else:
                        # 由于要作为encoder的输入，把最开头的</s>消去了
                        storylines = storylines[:, 1:]

                    storyline_masks = torch.where(storylines == 1, 0, 1)


                    decoder_output_ids_s = shift_tokens_right(output_ids_s, tokenizer.pad_token_id)

                    output = story_model(storylines, attention_mask=storyline_masks,
                                        decoder_input_ids=decoder_output_ids_s)
                    # 获得真实输出的逻辑值
                    lm_logits_s = output[0]
                    # 计算真实输出与GROUND TRUTH的交叉熵函数
                    loss_s = ce_loss_fct(lm_logits_s.view(-1, lm_logits_s.shape[-1]), output_ids_s.view(-1))
                    loss_s = loss_s.view(output_ids_s.size(0), -1)

                    # 原来版本的loss计算方式
                    # 将其作为强化学习的reward
                    reward = loss_s.clone()
                    # 对整体取一个loss,这个肯定是不对的,这样pad的loss虽然没有算，但是平均的时候却被算进去了
                    loss_s = loss_s.mean()
                    # reinforcement learning: storyline-->story loss by scaling
                    reward = reward.view(output_ids.size(0), -1)
                    # 计算每一项loss中的非零值，pad token的loss是忽略不算设置为0的
                    cnter = cnt(reward)
                    # 计算每个batch中的loss总和
                    reward = reward.sum(dim=-1)
                    # 将reward平均到每一个产生loss的token上
                    reward = reward/cnter
                    # 获得一个batch中各个batch之间loss的调节比例
                    reward = reward/reward.sum()
                    reward.require_grad = False
                    # 本质上就是要把它算的这个reward给叠加到前面的模块
                    # factors = torch.FloatTensor(factors).to(reward.device),
                    # 帮助前面的模块能够一体化的进行学习
                    # 根据比例对第一项的loss进行调整
                    loss = loss*reward.unsqueeze(-1)
                    loss = loss.mean(-1).sum()

                if n_gpu > 1:
                    loss = loss.mean()  # mean() to average on multi-gpu.
                    loss_s = loss_s.mean()
                    # 在进行梯度累积的时候需要用它们的平均loss,相当于是扩大了batch_size
                if args.gradient_accumulation_steps > 1:
                    loss = loss / args.gradient_accumulation_steps
                    loss_s = loss_s / args.gradient_accumulation_steps

                # 算出一个整体的loss
                # storyline_loss_record.append(loss.item())
                # story_loss_record.append(loss_s.item())
                loss += loss_s

                if args.fp16:
                    with amp.scale_loss(loss, optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    loss.backward()
                # 记录训练的loss
                tr_loss += loss.item()
                # 计算已经训练了几个样本
                nb_tr_examples += output_ids.size(0)
                # 计算已经过了几个batch
                nb_tr_steps += 1

                # 达到了梯度累积的比例，要进行梯度更新
                if (step + 1) % args.gradient_accumulation_steps == 0:
                    # modify learning rate with special warm up BERT uses，计算当前step的线性增长learning rate
                    lr_this_step = args.learning_rate * warmup_linear(global_step / t_total,
                                                                      args.warmup_proportion)
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr_this_step
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1

                # 这里的step指的是当前所处的step的个数
                if step > 0 and step % 1000 == 0:
                    logger.info("current train loss is %s" % (tr_loss / float(nb_tr_steps)))
                    # 打印当前全局更新的step的轮数，以及对应的p值
                    logger.info("global_step: {}, mu: {}".format(global_step, p))

                    # with open(os.path.join(args.output_dir, 'loss_record.json'), 'w') as loss_record_file:
                    #     json.dump({"storyline_loss": storyline_loss_record,
                    #                "story_loss": story_loss_record}, loss_record_file)
                    # exit(0)

            if args.do_eval:
                # eval_input_ids = torch.tensor(select_field(eval_features, 'input_ids'), dtype=torch.long)
                # eval_input_mask = torch.tensor(select_field(eval_features, 'attention_mask'), dtype=torch.long)

                # 返回一个list，其中的每一项都是一个字符串
                eval_inputs = select_field(eval_features, 'inputs')
                eval_encoded_inputs = tokenizer(eval_inputs, padding=True, truncation=True, return_tensors="pt")

                eval_input_ids = eval_encoded_inputs['input_ids']
                eval_input_mask = eval_encoded_inputs['attention_mask']

                eval_labels = select_field(eval_features, 'labels')
                eval_encoded_outputs = tokenizer(eval_labels, padding=True, truncation=True, return_tensors="pt")
                eval_output_ids = eval_encoded_outputs['input_ids']
                eval_output_mask = eval_encoded_outputs['attention_mask']

                eval_stories = select_field(eval_features, 'story')
                eval_outputs_stories = tokenizer(eval_stories, padding=True, truncation=True, return_tensors="pt")

                eval_output_ids_stories = eval_outputs_stories['input_ids']
                # 这里对padding进行掩盖，避免在后续用BART进行MLM的任务时，会计算不必要的loss，计算loss都是用MLM计算的
                eval_output_ids_stories[eval_output_ids_stories == tokenizer.pad_token_id] = -100
                eval_output_mask_stories = eval_outputs_stories['attention_mask']

                if use_story_input:
                    # 是否需要采用额外的故事输入，这里没有做shift_token感觉有点怪
                    eval_story_inputs = select_field(eval_features, 'story_input')
                # 用来标记batch中的每一个样本属于原始样本的哪一个样本
                eval_key_indices = torch.tensor(list(range(len(eval_labels))), dtype=torch.long)

                eval_data = TensorDataset(eval_input_ids, eval_input_mask, eval_key_indices, eval_output_ids,
                                          eval_output_mask, eval_output_ids_stories, eval_output_mask_stories)

                # 测试的时候统一对所有的样本进行测试
                eval_sampler = SequentialSampler(eval_data)
                eval_dataloader = DataLoader(eval_data, sampler=eval_sampler, batch_size=args.eval_batch_size)

                model.eval()
                story_model.eval()

                # 记录其中的perplexity,指的是验证集上的。
                perplexity = []
                for batch in tqdm(eval_dataloader, desc="Evaluating"):
                    # 取出其中的一个batch
                    batch = tuple(t.to(device) for t in batch)
                    input_ids, input_masks, instance_indices, output_ids, output_masks, output_ids_s, output_masks_s = batch

                    with torch.no_grad():
                        # eval_loss = model(input_ids, attention_mask=input_masks, labels=output_ids,
                        #                   decoder_attention_mask=output_masks)[0]
                        # 直接生成相应的故事线
                        storylines = model.generate(input_ids, attention_mask=input_masks,
                                                    max_length=args.gen_storyline_len, num_beams=args.num_beams)
                        if use_story_input:
                            # 加上story_input构成新的故事线
                            storylines = make_new_story_input(storylines[:, 2:], output_ids, tokenizer,
                                                              eval_story_inputs, instance_indices)
                        else:
                            # 如果不用story_input就直接排除第一位的</s>
                            storylines = storylines[:, 1:]
                        # 对相应故事线的padding进行对应的masking
                        storyline_masks = torch.where(storylines == 1, 0, 1)
                        # 这里没有对output_ids_s移动，这里在算loss的时候用的又是MLM模型的方法去算的。相当于在训练的时候用生成的方式训
                        # 测试的时候又用自然语言理解的方式进行测试，并且也没有mask掉第一个做language model的句子,返回的是最终的loss
                        # change here，算的loss仍然是算包含全局的loss
                        eval_loss_s = story_model(storylines, attention_mask=storyline_masks,
                                                  labels=output_ids_s, decoder_attention_mask=output_masks_s)[0]
                        # 困惑度的本质就是loss取一个对数值即可
                        perplexity.append(torch.exp(eval_loss_s).item())

                # assert len(preds) == len(golds)
                # 整个验证集上平均每一个batch的困惑程度
                logger.info("Sequence Perplexity %.4f" % np.mean(perplexity))
                # 计算当前的bleu值
                #logger.info("BLEU Score is %.4f" % np.mean(calculate_bleu(golds, preds)))

                if np.mean(perplexity) < best_eval_perplexity:
                    best_eval_perplexity = np.mean(perplexity)
                    # 以困惑度为基准模型进行存储
                    logger.info("Save at Epoch %s" % epoch)
                    with open(output_perf_file, 'w') as outfile:
                        # 向文件夹中写入best的困惑值
                        outfile.write("%.4f" % best_eval_perplexity)
                    if args.save_model:
                        # 存入当前的最优模型
                        torch.save(model_to_save.state_dict(), output_model_file)
                        torch.save(model_to_save_s.state_dict(), output_model_file_s)
                # if 'pretrain_with_' in args.output_dir:
                #     pretrain_model_file = os.path.join(args.output_dir, "pytorch_model%s.bin" % epoch)
                #     torch.save(model_to_save.state_dict(), pretrain_model_file)
                # 模型切换回训练的模式
                model.train()
                story_model.train()

if __name__ == "__main__":
    main()
