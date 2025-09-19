# coding=utf-8
# coding=utf-8
# Copyright 2018 The Google AI Language Team Authors and The HugginFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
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
import pickle
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer, BartForConditionalGeneration
from utils import *
from optimization import *
from pathlib import Path

# 设置定义在root上的logger的输出格式，包括了信息的字符串输出格式，默认采用的是streamhandler
# 分别显示的信息包括了显示的时间、处理的层级、模块的名称和打印的信息
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
# 注册logger模块，获得一个实例化的对象
logger = logging.getLogger(__name__)

# ROBERTA的缓存地址，没搞懂是干嘛的
PYTORCH_PRETRAINED_ROBERTA_CACHE = Path(os.getenv('PYTORCH_PRETRAINED_ROBERTA_CACHE',
                                                  Path.home() / '.pytorch_pretrained_roberta'))

def shift_tokens_right(input_ids, pad_token_id):     # 这里其实不是很理解为什么要这么做，这个本质上就是bart模型进行的操作，作者这里要手动求它的loss，是为了给storyline模型一个reward,好好看一下bart模型
    """ Shift input ids one token to the right, and wrap the last non pad token (usually <eos>).
        This is taken directly from modeling_bart.py
        输入的input_ids是一个二维的tensor
    """
    # torch中的深度复制
    prev_output_tokens = input_ids.new_zeros(input_ids.shape)
    # 计算每一个input_ids中pad_token_id的个数,本质上是要获得每一个样本中第一个非pad的token的索引位置，扩展一个维度是为了配合gather函数
    # 本质上对应的是2，也就是</s>对应的位置，但是现在在开头也包含了索引
    index_of_eos = (input_ids.ne(pad_token_id).sum(dim=1) - 1).unsqueeze(-1)
    # 取出每一个样本对应非padding词汇的最后一个位置作为它的第一个位置，本质上也就是</s>
    prev_output_tokens[:, 0] = input_ids.gather(1, index_of_eos).squeeze()
    # 相当于对非padding的位置整体向右移动一位
    prev_output_tokens[:, 1:] = input_ids[:, :-1]
    # 这一块是原来的bart里就有的，具体要不要后面再说
    prev_output_tokens.masked_fill_(prev_output_tokens == -100, pad_token_id)
    return prev_output_tokens

def main():
    parser = argparse.ArgumentParser()
    ## Required parameters
    parser.add_argument("--data_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The input data dir. Should contain the .json files (or other data files) for the task.")
    # 预训练模型pretrained加载的位置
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
    # 独立的文件后缀，提醒采用什么样的数据测试进行测试
    parser.add_argument("--file_suffix",
                        default=None,
                        type=str,
                        required=True,
                        help="unique identifier for data file")
    # 这一项参数没什么用，印象中并没有用到这一项参数
    parser.add_argument("--max_seq_length",
                        default=32,  # 8 * 8 * 5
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
    # 分布式训练的时候要用到的模块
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
                        help="exponential decay factor; default 0: not using")
    parser.add_argument('--num_beams',
                        type=int,
                        default=4,
                        help="number of beams; default 4 (bart)")
    args = parser.parse_args()

    # 为使用的GPU编写数字序号
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # 设置当前使用的GPU
    torch.cuda.set_device(torch.device('cuda:%s' % args.device_num))

    # 是否分布式训练以及是否用GPU进行训练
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

    args.train_batch_size = int(args.train_batch_size / args.gradient_accumulation_steps)
    # fix all random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 判定当前使用的若干方式
    # 是否使用数据集中的relation，也就是temporal prompt
    use_relation = True
    # 是否不使用struct storyline
    no_struct = False
    # 是否用groundtruth的事件作为输入
    use_story_input = True

    if not use_relation:
        logger.info('not using the temporal relation `<before><after><vague>`!')
    if no_struct:
        logger.info('not using the structured storyline!')
    if not use_story_input:
        logger.info('not using the groundtruth story input!')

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
    # 注意这个加的顺序一定是<eoe>,<before>,<after>,<vague>
    num_added_toks = tokenizer.add_tokens(['<eoe>', '<before>', '<after>', '<vague>'])

    logger.info('We have added %s tokens' % num_added_toks)

    # 用的都是facebook/bart-base模型
    model = BartForConditionalGeneration.from_pretrained(args.model)
    story_model = BartForConditionalGeneration.from_pretrained(args.model)

    # 在model的token vocabulary中添加token以后修改vocabulary的大小
    model.resize_token_embeddings(len(tokenizer))
    story_model.resize_token_embeddings(len(tokenizer))

    # storyline model是否用bidirectional pretraining预训练的模型
    if args.load_model:
        # 载入生成故事线的预训练模型
        logger.info(args.load_model)
        # 取出ckpt
        model_state_dict = torch.load(args.load_model, map_location=device)
        model.load_state_dict(model_state_dict)

    # 加载到GPU上
    model.to(device)
    story_model.to(device)
    if args.do_train:
        train_features = None
        # 判断清楚有没有事先存储好的pickle文件内容，有的话直接取出就可以
        if os.path.isfile(os.path.join(args.data_dir, "bp/roc_train_data.pickle")) and 'wp' not in args.file_suffix:
            data_to_pickle = pickle.load(open(os.path.join(args.data_dir, "bp/roc_train_data.pickle"), "rb"))
            train_data = data_to_pickle['train_data']
            all_story_inputs = data_to_pickle['story_input']
        elif os.path.isfile(os.path.join(args.data_dir, "bp/wp_train_data.pickle")) and 'wp' in args.file_suffix:
            data_to_pickle = pickle.load(open(os.path.join(args.data_dir, "bp/wp_train_data.pickle"), "rb"))
            train_data = data_to_pickle['train_data']
            all_story_inputs = data_to_pickle['story_input']
        else:
            with open("%s%s" % (args.data_dir, args.file_suffix.format('train'))) as infile:
                # 加载进来的train_data是一个list(dict)的数据结构
                train_data = json.load(infile)

            # 对数据做子采样
            if args.sub_sample > 0:
                random.Random(args.seed).shuffle(train_data)
                train_data = train_data[:args.sub_sample]

            # 开始分别切分两个数据集
            if 'wp' in args.file_suffix:
                train_features = convert_to_wp_features_bp(train_data, input_event_num=args.input_event_num,
                                                        is_eval=True, use_story_input=use_story_input)

            else:
                # 构建训练集的特征，返回的是一个list(dict)对象,dict中的每一项对应的都是一个sample的若干必备属性
                train_features = convert_to_roc_features_bp(train_data, input_event_num=args.input_event_num,
                                                                  is_eval=True, use_story_input=use_story_input)

            # 返回一个list,里面的每一项都是一个字符串
            all_inputs = select_field(train_features, 'inputs')
            # 返回一个dict()数据结构,dict中的每一项都是list(list)
            # 这里每次都padding最长的，其实需要的时间挺久的
            encoded_inputs = tokenizer(all_inputs, padding=True, truncation=True, return_tensors="pt")

            # 都是list(list)的数据结构，后面都是依次类推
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

            # 代表一个样本的的indics，本质上是为了给样本赋予一个标号，这样可以知道batch之中究竟是由哪一些样本构成的
            all_key_indices = torch.tensor(list(range(len(all_labels))), dtype=torch.long)

            logger.info("id_size: {}, mask_size: {}, instance_key_size: {}, label_size: {}, story_size: {}".format(
                all_input_ids.size(), all_input_mask.size(), all_key_indices.size(), all_output_ids.size(),
                all_output_ids_stories.size()))

            # 可以把这个dataset直接存到pickle中
            train_data = TensorDataset(all_input_ids, all_input_mask, all_key_indices,
                                       all_output_ids, all_output_mask, all_output_ids_stories, all_output_mask_stories)

            data_to_pickle = {'train_data': train_data,
                              'story_input': all_story_inputs if use_story_input else None}

            # 如果前面没有的话，这里就把它存起来，避免后面要再来一遍
            if 'wp' not in args.file_suffix:
                with open(os.path.join(args.data_dir, 'bp/roc_train_data.pickle'), 'wb') as file:
                    pickle.dump(data_to_pickle, file)
            else:
                with open(os.path.join(args.data_dir, 'bp/wp_train_data.pickle'), 'wb') as file:
                    pickle.dump(data_to_pickle, file)

        num_train_steps = math.ceil(
            len(train_data) / args.train_batch_size / args.gradient_accumulation_steps * args.num_train_epochs)

        # free memory
        if train_features is not None:
            del train_features

        if args.local_rank == -1:
            # 不采用分布式训练则采用shuffle的随机采样形式
            train_sampler = RandomSampler(train_data)
        else:
            # 分布式要额外定义的对数据的采样器
            train_sampler = DistributedSampler(train_data)

        # 封装成一个完整的dataloader格式
        train_dataloader = DataLoader(train_data, sampler=train_sampler, batch_size=args.train_batch_size)
        # 生成故事线的模型和生成故事的模型
        model.train()
        story_model.train()

        # 设置故事线模型和故事模型的保存路径，判断是否含有module模块的本质是其是否采用了分布式的训练方法
        model_to_save = model.module if hasattr(model, 'module') else model
        output_model_file = os.path.join(args.output_dir, "pytorch_model.bin")
        model_to_save_s = model.module if hasattr(story_model, 'module') else story_model
        output_model_file_s = os.path.join(args.output_dir, "pytorch_model_s.bin")
        output_perf_file = os.path.join(args.output_dir, "dev_perf.txt")

        # Prepare optimizer
        param_optimizer = list(model.named_parameters()) + list(story_model.named_parameters())
        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        # 特别小的参数不需要进行二范数的正则化
        optimizer_grouped_parameters = [
            {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay': 1e-3},
            {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]

        # 10个样本，对应的是10个epoch
        t_total = num_train_steps

        # 采用16精度的方式训练，本方法不需要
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
            # 采用BERT中定义的adam优化器
            optimizer = BertAdam(optimizer_grouped_parameters,
                                 lr=args.learning_rate,
                                 warmup=args.warmup_proportion,
                                 schedule='warmup_cosine',
                                 e=1e-7,
                                 weight_decay=1e-3,
                                 t_total=t_total)

        if n_gpu > 1:
            # 若采用分布式的方式，直接多加这一步就可以，其他pytorch会自己进行处理
            model = torch.nn.DataParallel(model)
        # 代表的是全局进行iteration的步骤数
        global_step = 0
        best_eval_perplexity = float('inf')
        for epoch in trange(int(args.num_train_epochs), desc="Epoch"):
            # 分别代表train的loss，train的准确率的开始，train准确率的技术
            tr_loss, tr_acc_start, tr_acc_end = 0.0, 0.0, 0.0
            # 训练了多少个样本，代表已经训练了多少个batch
            nb_tr_examples, nb_tr_steps = 0, 0
            for step, batch in enumerate(tqdm(train_dataloader, desc="Iteration")):
                # 注意在使用dataloader对tensordataset进行进一层的封装取出batch之后是不同的
                # 在使用torch.utils.data.TensorDataset对其进行封装的时候，实际上封装了list(tuple)
                # 的数据结构，tuple中的每一项都是对原来输入tensorset中的每一项抽样，代表的是一个完整的样本
                # 而在使用DataLoader的sampler对其进行抽样之后，返回的也是一个list(tensor)的格式的数据，只是list中的
                # 每一项对应的是样本中的其中一部分特征，相当于TensorDataset对应的是保持样本完整，DataLoader则是要保证特征维度要完整
                batch = tuple(t.to(device) for t in batch)
                # 取出Batch中对应样本的各个维度的集合，instance_indices代表的是取得样本的标号
                input_ids, input_masks, instance_indices, output_ids, output_masks, output_ids_s, output_masks_s = batch
                if 't5' in args.model:
                    loss, _, _, _ = model(input_ids, attention_mask=input_masks,
                                          labels=output_ids, decoder_attention_mask=output_masks)
                    loss_s = 0.0
                else:
                    # 这里需要另外设置一下不能计算pad token的loss
                    output = model(input_ids, attention_mask=input_masks,
                                   labels=output_ids,  decoder_attention_mask=output_masks)

                    loss = output[0]

                    # 用模型生成的故事线，返回的是一个TENSOR
                    storylines = model.generate(input_ids, attention_mask=input_masks,
                                                max_length=args.gen_storyline_len, num_beams=args.num_beams)

                    # 这个没搞懂作用在哪里
                    p = args.mu / (args.mu + np.exp(global_step / args.mu)) if args.mu != 0 else 0.0
                    if use_story_input:
                        storylines = make_new_story_input(storylines[:, 2:], output_ids, tokenizer, all_story_inputs,
                                                          instance_indices, thresh=p)
                    else:
                        storylines = storylines[:, 1:]

                    storyline_masks = torch.where(storylines == 1, 0, 1)
                    # 制作第二个模型的输入
                    # 得到对应的output

                    loss_s = story_model(storylines, attention_mask=storyline_masks, labels=output_ids_s, decoder_attention_mask=output_masks_s)[0]

                # 多GPU的情况下，进行GPU的LOSS取平均
                if n_gpu > 1:
                    # mean() to average on multi-gpu.
                    loss = loss.mean()
                    loss_s = loss_s.mean()
                # 存在梯度累积的情况下，对LOSS再求一轮平均，等效于是扩大了batch size而已
                if args.gradient_accumulation_steps > 1:
                    loss = loss / args.gradient_accumulation_steps
                    loss_s = loss_s / args.gradient_accumulation_steps
                loss += loss_s

                if args.fp16:
                    # 16位精度的条件下，对LOSS进行缩放，确保梯度值的准确
                    with amp.scale_loss(loss, optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    # 求梯度的反向传播
                    loss.backward()

                # 得到整体的train loss
                tr_loss += loss.item()
                # 更新已经训练好的样本的数量
                nb_tr_examples += output_ids.size(0)
                # 代表已经训练了几个batch
                nb_tr_steps += 1
                # step代表的就是当前训练到第几个batch
                if (step + 1) % args.gradient_accumulation_steps == 0:
                    # modify learning rate with special warm up BERT uses
                    lr_this_step = args.learning_rate * warmup_linear(global_step / t_total,
                                                                      args.warmup_proportion)
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr_this_step
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1

                if step > 0 and step % 1000 == 0:
                    logger.info("current train loss is %s" % (tr_loss / float(nb_tr_steps)))
                    logger.info("global_step: {}, p: {}".format(global_step, p))


            if args.do_eval:

                # 在这里统一处理eval的数据集，首先判断前面是否是已经处理过的
                if os.path.isfile(os.path.join(args.data_dir, "bp/roc_dev_data.pickle")) and 'wp' not in args.file_suffix:
                    data_to_pickle = pickle.load(open(os.path.join(args.data_dir, "bp/roc_dev_data.pickle"), 'rb'))
                    eval_data = data_to_pickle['eval_data']
                    eval_story_inputs = data_to_pickle['eval_story_inputs']
                elif os.path.isfile(os.path.join(args.data_dir, "bp/wp_dev_data.pickle")) and 'wp' in args.file_suffix:
                    data_to_pickle = pickle.load(open(os.path.join(args.data_dir, "bp/wp_dev_data.pickle"), 'rb'))
                    eval_data = data_to_pickle['eval_data']
                    eval_story_inputs = data_to_pickle['eval_story_inputs']

                else:
                    # 加载用于evaluate的dataset，注意在进行evaluate dataset的时候，也会打印一个样本的样例用于显示
                    with open("%s%s" % (args.data_dir, args.file_suffix.format('dev'))) as infile:
                        eval_data = json.load(infile)

                    if 'wp' in args.file_suffix:
                        eval_features = convert_to_wp_features_bp(eval_data, input_event_num=args.input_event_num,
                                                                  is_eval=True, use_story_input=use_story_input)
                    else:
                        eval_features = convert_to_roc_features_bp(eval_data, input_event_num=0, is_eval=True,
                                                                   use_story_input=use_story_input)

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
                    # 这里变成了-100后面算loss的时候就不用带它了，和其他的是一样的
                    eval_output_ids_stories[eval_output_ids_stories == tokenizer.pad_token_id] = -100
                    eval_output_mask_stories = eval_outputs_stories['attention_mask']

                    if use_story_input:
                        eval_story_inputs = select_field(eval_features, 'story_input')

                    eval_key_indices = torch.tensor(list(range(len(eval_labels))), dtype=torch.long)

                    eval_data = TensorDataset(eval_input_ids, eval_input_mask, eval_key_indices, eval_output_ids,
                                              eval_output_mask, eval_output_ids_stories, eval_output_mask_stories)

                    data_to_pickle = {'eval_data': eval_data,
                                     'eval_story_inputs': eval_story_inputs if use_story_input else None}

                    if 'wp' in args.file_suffix:
                        # 这里和前面都要加跳过阶段，并且要尝试新的batch size
                        with open(os.path.join(args.data_dir, 'bp/wp_dev_data.pickle'), 'wb') as file:
                            pickle.dump(data_to_pickle, file)
                    else:
                        with open(os.path.join(args.data_dir, 'bp/roc_dev_data.pickle'), 'wb') as file:
                            pickle.dump(data_to_pickle, file)

                # Run prediction for full data
                eval_sampler = SequentialSampler(eval_data)
                eval_dataloader = DataLoader(eval_data, sampler=eval_sampler, batch_size=args.eval_batch_size)

                model.eval()
                story_model.eval()

                perplexity = []
                for batch in tqdm(eval_dataloader, desc="Evaluating"):
                    batch = tuple(t.to(device) for t in batch)
                    input_ids, input_masks, instance_indices, output_ids, output_masks, output_ids_s, output_masks_s = batch

                    # 这里在算loss的时候并没有和测试集保持高度的一致。
                    with torch.no_grad():
                        # 这里生成的故事线也是有一定长度限定的，一个是这里，要改成可接受的形式
                        storylines = model.generate(input_ids, attention_mask=input_masks,
                                                    max_length=args.gen_storyline_len, num_beams=args.num_beams)
                        if use_story_input:
                            storylines = make_new_story_input(storylines[:, 2:], output_ids, tokenizer,
                                                              eval_story_inputs, instance_indices)
                        else:
                            # 只去掉了第一个标记，感觉很奇怪
                            storylines = storylines[:, 1:]

                        storyline_masks = torch.where(storylines == 1, 0, 1)
                        # 这里算的loss自然不包括上面被打成-100的pad_token_id
                        eval_loss_s = story_model(storylines, attention_mask=storyline_masks,
                                                  labels=output_ids_s, decoder_attention_mask=output_masks_s)[0]
                        perplexity.append(torch.exp(eval_loss_s).item())

                logger.info("Sequence Perplexity %.4f" % np.mean(perplexity))

                if np.mean(perplexity) < best_eval_perplexity:
                    best_eval_perplexity = np.mean(perplexity)
                    logger.info("Save at Epoch %s" % epoch)
                    with open(output_perf_file, 'w') as outfile:
                        outfile.write("%.4f" % best_eval_perplexity)
                    if args.save_model:
                        torch.save(model_to_save.state_dict(), output_model_file)
                        torch.save(model_to_save_s.state_dict(), output_model_file_s)

                model.train()
                story_model.train()

if __name__ == "__main__":
    main()
