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
import copy
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "2"
import logging
import argparse
import random
from tqdm import tqdm, trange
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer, BartForConditionalGeneration, BartConfig
from moe_bart import MoE_Bart
# from moe_bart_deepseek import MoE_Bart
from moe_bart_large import MoE_Bart_large
from transformers import set_seed
from utils import *
from optimization import *
from pathlib import Path
import json
import pickle
from nlgeval import NLGEval
from torch.nn.parallel import DistributedDataParallel as DDP

# 同样是设置logging的打印格式，默认采用的是打印在控制台上的streamhandler,包括了输出控制台的打印格式
# 其中包括了打印显示的时间、处理的层级、处理模块的名称、最终要打印的信息等等。
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
# 实例化模块的名称
logger = logging.getLogger(__name__)
PYTORCH_PRETRAINED_ROBERTA_CACHE = Path(os.getenv('PYTORCH_PRETRAINED_ROBERTA_CACHE',
                                                  Path.home() / '.pytorch_pretrained_roberta'))

def shift_tokens_right(input_ids, pad_token_id):
    """ Shift input ids one token to the right, and wrap the last non pad token (usually <eos>).
        This is taken directly from modeling_bart.py
        输入的input_ids是一个二维的tensor
    """
    # torch中的深度复制
    prev_output_tokens = input_ids.new_zeros(input_ids.shape)
    # 计算每一个input_ids中pad_token_id的个数,本质上是要获得每一个样本中第一个非pad的token的索引位置，扩展一个维度是为了配合gather函数
    # 本质上对应的是2，也就是</s>对应的位置
    index_of_eos = (input_ids.ne(pad_token_id).sum(dim=1) - 1).unsqueeze(-1)
    # 取出每一个样本对应非padding词汇的最后一个位置作为它的第一个位置，本质上也就是</s>
    prev_output_tokens[:, 0] = input_ids.gather(1, index_of_eos).squeeze()
    # 相当于对非padding的位置整体向右移动一位
    prev_output_tokens[:, 1:] = input_ids[:, :-1]
    # 把-100的token变成pad token id，这一块是原来的bart模型就有了
    prev_output_tokens.masked_fill_(prev_output_tokens == -100, pad_token_id)
    return prev_output_tokens

def log_info(message):
    if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
        logger.info(message)
    elif not torch.distributed.is_initialized():
        logger.info(message)


def convert_to_toe_index(data, index, flag=None):
    """
    这里要把对应index对应位置的id给取出来，打上标记送到模型当中
    """
    if flag not in ['encoder_input_id', 'decoder_output_id']:
        print('there must be something wrong')
        exit(0)
    else:
        # idx代表样本的索引，sample_data是编码处理好后的索引，sample_index是本条样本对应的所有index
        for idx, (sample_data, sample_index) in enumerate(zip(data, index)):
            # 读取每一个样本中的index对应的索引和其中的index
            for idy, sample_each_index in enumerate(sample_index):
                if flag == 'encoder_input_id':
                    # encoder在编码的时候针对的是<s>，把第i个样本的第y个index，改成对应的位置加上它的tuple，分别找到对应的id输入进去
                    if sample_data[0][sample_each_index] >= 50265 and sample_data[0][sample_each_index] <= 50268:
                        index[idx][idy] = (index[idx][idy], sample_data[0][sample_each_index].item())
                    else:
                        print('there must be something wrong!')
                        exit(0)
                elif flag == 'decoder_output_id':
                    # 因为decoder在编码的时候就针对的是</s><s>，而上面的encoder针对的是<s>
                    if sample_data[3][sample_each_index-1] >= 50265 and sample_data[3][sample_each_index-1] <= 50268:
                        index[idx][idy] = (index[idx][idy], sample_data[3][sample_each_index-1].item())
                    else:
                        print('there must be something wrong!')
                        exit(0)
    return index

def main():
    parser = argparse.ArgumentParser()
    ## Required parameters
    # 用于测试的数据的路径
    parser.add_argument("--data_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The input data dir. Should contain the .json files (or other data files) for the task.")
    # 采用的预训练模型
    parser.add_argument("--model", default=None, type=str, required=True,
                        help="pre-trained model selected in the list: roberta-base, "
                             "roberta-large, bert-base, bert-large. ")
    # 当前执行的任务的名称
    parser.add_argument("--task_name",
                        default=None,
                        type=str,
                        required=True,
                        help="The name of the task to train.")
    # 存储的路径的位置
    parser.add_argument("--file_suffix",
                        default=None,
                        type=str,
                        required=True,
                        help="unique identifier for data file")
    ## Other parameters
    # 最大的故事长度
    parser.add_argument("--max_seq_length",
                        default=320, # 8 * 8 * 5
                        type=int,
                        help="The maximum total input sequence length after WordPiece tokenization. \n"
                             "Sequences longer than this will be truncated, and sequences shorter \n"
                             "than this will be padded.")
    # 最大的故事线的长度
    parser.add_argument("--gen_storyline_len",
                        default=128,  # 8 * 8 * 5
                        type=int,
                        help="The maximum length for generated storyline.")
    # 模型保存的位置
    parser.add_argument("--model_dir",
                        type=str,
                        help="saved model dir",
                        default="")
    # 采样前K个
    parser.add_argument("--topk_sample",
                        action='store_true')
    # 模型是否只接受小写的输入
    parser.add_argument("--do_lower_case",
                        action='store_true',
                        help="Set this flag if you are using an uncased model.")
    # 用于验证的batchsize的大小
    parser.add_argument("--eval_batch_size",
                        default=8,
                        type=int,
                        help="Total batch size for eval.")
    # 中间验证的隐藏层大小
    parser.add_argument("--mlp_hid_size",
                        default=64,
                        type=int,
                        help="hid dimension for MLP layer.")
    # 学习率的设定
    parser.add_argument("--learning_rate",
                        default=5e-5,
                        type=float,
                        help="The initial learning rate for Adam.")
    # 训练了多少个epoch
    parser.add_argument("--num_train_epochs",
                        default=3.0,
                        type=float,
                        help="Total number of training epochs to perform.")
    # 线性学习率调整的epoch比例
    parser.add_argument("--warmup_proportion",
                        default=0.1,
                        type=float,
                        help="Proportion of training to perform linear learning rate warmup for. "
                             "E.g., 0.1 = 10%% of training.")
    # 是否使用cuda的设备
    parser.add_argument("--no_cuda",
                        action='store_true',
                        help="Whether not to use CUDA when available")
    # 是否采用structured storyline model
    parser.add_argument("--no_struct",
                        action='store_true',
                        help="Whether not to use structure in the input")
    # 多GPU的情况下如何做分卡的调整
    parser.add_argument("--local_rank",
                        type=int,
                        default=-1,
                        help="local_rank for distributed training on gpus")
    # 当前设定的随机种子
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help="random seed for initialization")
    # 梯度累积步数
    parser.add_argument('--gradient_accumulation_steps',
                        type=int,
                        default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    # 是否采用混合精度的方式进行训练
    parser.add_argument('--fp16',
                        action='store_true',
                        help="Whether to use 16-bit float precision instead of 32-bit")
    # 搭配混合精度训练需要使用的
    parser.add_argument('--loss_scale',
                        type=float, default=0,
                        help="Loss scaling to improve fp16 numeric stability. Only used when fp16 set to True.\n"
                             "0 (default value): dynamic loss scaling.\n"
                             "Positive power of 2: static loss scaling value.\n")
    # 采用第几个cuda
    parser.add_argument('--cuda',
                        type=str,
                        default="",
                        help="cuda index")
    # 采用第几个设备
    parser.add_argument('--device_num',
                        type=str,
                        default="0",
                        help="cuda device number")
    # 构成的故事线要涉及几个故事
    parser.add_argument('--input_event_num',
                        type=int,
                        default=1,
                        help="input event number")
    # 这里不太懂是什么意思
    parser.add_argument('--no_label',
                        action='store_true',
                        help="predict unlabeled data")
    
    parser.add_argument('--toe_flag',
                    type=str,
                    default='False',
                    help="whether performing temporal of experts during the training process")
    
    args = parser.parse_args()

    # 调整是否使用GPU，以及使用GPU的情况下，是否使用分布式训练，后续这里要修改成使用单机多卡
    world_size = torch.cuda.device_count()
    local_rank = int(os.environ.get("LOCAL_RANK", -1))

    if local_rank == -1 or args.no_cuda:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        logger.info(torch.cuda.current_device())
        n_gpu = len(args.device_num.split(','))
    else:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        n_gpu = int(os.environ.get("WORLD_SIZE", 1))
        # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
        torch.distributed.init_process_group(backend='nccl', init_method="env://",rank=local_rank, world_size=world_size)

    log_info("device: {} n_gpu: {}, distributed inference: {}, 16-bits inference: {}".format(
        device, n_gpu, bool(local_rank != -1), args.fp16))

    # 固定所有的随机种子，这里自己的模型就设置成42即可
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    set_seed(args.seed)

    # 使用时序prompt
    use_relation = True
    # 使用结构化的输入
    no_struct = False
    # 使用input作为story解码时的输入
    use_story_input = True

    if not use_relation:
        log_info('not using the temporal relation!')
    if no_struct:
        log_info('not using the structured storyline!')
    if not use_story_input:
        log_info('not using the story input!')

    # 打印当前正在执行的任务
    task_name = args.task_name.lower()
    log_info("current task is " + str(task_name))

    # 当前所使用模型的目录加载地址
    log_info(args.model_dir)
    # 加载训练好的预训练模型
    model_state_dict = torch.load(args.model_dir + "pytorch_model.bin", map_location=device)
    model_state_dict_s = torch.load(args.model_dir + "pytorch_model_s.bin", map_location=device)

    # 加载和训练时候用的相同的分词器，这里的分词器用的就是model_state_dict有点奇怪,感觉要state_dict是没什么用的
    tokenizer = AutoTokenizer.from_pretrained(args.model, state_dict=model_state_dict)
    if no_struct:
        num_added_toks = tokenizer.add_tokens(['<eoe>'])
    else:
        # 保证顺序一致
        num_added_toks = tokenizer.add_tokens(['<eoe>', '<before>', '<after>', '<vague>'])

    log_info('We have added %s tokens' % num_added_toks)

    logger.info('We have added %s tokens' % num_added_toks)

    # mixture of experts的参数配置
    if args.toe_flag == 'True':
        args.moe_encoder = True
        args.moe_decoder = True
        args.output_moe_states = True
        args.return_moe_loss = True
        args.topk = 2   # 这里只有2和4，先尝试一下4(对照着MoE的模块我们也做相应的更改) 
        args.load_balance_loss_factor = 4e-3  # 这里筛选以后一共只剩下三组(2.5e-3, 1e-3), (5e-3, 1e-2), (7.5e-3, 1e-2)
        args.router_z_loss_factor = 3e-4
        args.region_loss_factor = 0    # 如果是without region loss的话这里一定要设置成0
        args.prompt_classification = None     # 这里不计算，直接设置为None即可
        args.pretraining = False            # 是否进行pretraining决定了moe里的处理方式
        args.reinitialization_ratio = 0.5   # 这里是用来控制不同参数初始化的部分，多少比例的参数被重新的随机初始化
        log_info("current load balance loss factor: {} | router-z loss factor: {} | region loss factor: {} ｜ toe reinitialization ratio: {}".format(
            args.load_balance_loss_factor, args.router_z_loss_factor, args.region_loss_factor, args.reinitialization_ratio))

    # 用的是facebook/bart-base模型
    if args.toe_flag == 'True':
        if 'base' in args.model:
            config = BartConfig.from_pretrained(args.model)
            # 这里要把模型改造成允许encoder或者是decoder的形式
            story_args = copy.deepcopy(args)
            story_args.moe_encoder = False 
            story_args.moe_decoder = False
            model = MoE_Bart(config, args) 
            # story model的mixture of experts是完全不使用的
            story_model = MoE_Bart(config, story_args)
        else:
            config = BartConfig.from_pretrained(args.model)
            story_args = copy.deepcopy(args)
            story_args.moe_encoder = False 
            story_args.moe_decoder = False
            # 只有storyline model用到了mixture of experts
            model = MoE_Bart_large(config, args)
            # story model的mixture of experts是完全不使用的
            story_model = MoE_Bart_large(config, story_args)
    else:
        # 否则加载的是普通的模型
        model = BartForConditionalGeneration.from_pretrained(args.model)
        story_model = BartForConditionalGeneration.from_pretrained(args.model)

    # 为新加入的两个token给出embedding
    model.resize_token_embeddings(len(tokenizer))
    story_model.resize_token_embeddings(len(tokenizer))

    # 加载模型的参数
    model.load_state_dict(model_state_dict)
    story_model.load_state_dict(model_state_dict_s)

    # 模型搬运到对应的GPU设备上
    model.to(device)
    story_model.to(device)

    # 释放内存空间
    del model_state_dict
    del model_state_dict_s

    # 进行单机多卡的推理
    if local_rank == -1 or args.no_cuda:
        pass
    else:
        ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        ddp_story_model = DDP(story_model, device_ids=[local_rank], output_device=local_rank)

    # 这里选对应的test
    for split in ['test']:
        if os.path.isfile(
                os.path.join(args.data_dir, "toe/roc_test_data.pickle")) and 'wp' not in args.file_suffix:
            data_to_pickle = pickle.load(open(os.path.join(args.data_dir, "toe/roc_test_data.pickle"), "rb"))
            test_data = data_to_pickle['test_data']
            test_story_inputs = data_to_pickle['test_story_input']
            eval_all_input_ids_index = data_to_pickle['eval_input_ids_index']
            eval_all_output_ids_index = data_to_pickle['eval_output_ids_index']
            eval_all_output_ids_s_index = data_to_pickle['eval_output_ids_s_index']
            eval_all_stories = data_to_pickle['gd_story']
            log_info("download the dataset from % s!" % os.path.join(args.data_dir, "toe/roc_dev_data.pickle"))

        elif os.path.isfile(
                os.path.join(args.data_dir, "toe/wp_test_data.pickle")) and 'wp' in args.file_suffix:
            data_to_pickle = pickle.load(open(os.path.join(args.data_dir, "toe/wp_test_data.pickle"), "rb"))
            test_data = data_to_pickle['test_data']
            test_story_inputs = data_to_pickle['test_story_input']
            eval_all_input_ids_index = data_to_pickle['eval_input_ids_index']
            eval_all_output_ids_index = data_to_pickle['eval_output_ids_index']
            eval_all_output_ids_s_index = data_to_pickle['eval_output_ids_s_index']
            log_info("download the dataset from % s!" % os.path.join(args.data_dir, "toe/wp_test_data.pickle"))

        else:
            
            log_info("create the dataset from the scratch!")
            # 如果都没有的话就要重新开始
            with open("%s%s" % (args.data_dir, args.file_suffix.format('test'))) as infile:
                eval_data = json.load(infile)

            # 这里要注意，用的都是新数据集，无论用不用Toe，它生成数据集的数据格式都是一样的
            # 这里我们统一按最复杂的数据格式处理，只不过根据不同的模型自行选择要用的数据即可
            if 'wp' in args.file_suffix:
                # 这里要写一个可以直接加载特征的，不然慢慢处理太费劲
                eval_features = convert_to_wp_features_toe_update(eval_data, input_event_num=args.input_event_num,
                                                             is_eval=True, use_story_input=use_story_input)
            else:
                # 构建训练集的特征，返回的是一个list(dict)对象,dict中的每一项对应的都是一个sample的若干必备属性
                eval_features = convert_to_roc_features_toe_update(eval_data, input_event_num=args.input_event_num,
                                                              is_eval=True, use_story_input=use_story_input)

            # input的输入
            eval_inputs = select_field(eval_features, 'inputs')
            eval_encoded_inputs, eval_all_input_ids_index = convert_mask_event_labels_to_features_index(eval_inputs, tokenizer)

            eval_input_ids = eval_encoded_inputs['input_ids']
            eval_input_mask = eval_encoded_inputs['attention_mask']

            # 对应的labels
            eval_labels = select_field(eval_features, 'labels')
            eval_encoded_outputs, eval_all_output_ids_index = convert_event_labels_to_features_index(eval_labels, tokenizer)

            eval_output_ids = eval_encoded_outputs['input_ids']
            eval_output_mask = eval_encoded_outputs['attention_mask']

            # 对应的stories
            eval_split_stories = select_field(eval_features, 'split_story')
            gt_stories = [' '.join(sample_story) for sample_story in eval_split_stories]
            eval_encoded_outputs_stories, eval_all_output_ids_s_index = encode_split_stories_to_features(eval_split_stories, tokenizer)

            eval_output_ids_stories = eval_encoded_outputs_stories['input_ids']
            # 这里不需要变成-100，保留pad就可以，后面的我们已经经过了特殊处理，这里不用变成-100即可
            eval_output_mask_stories = eval_encoded_outputs_stories['attention_mask']


            if use_story_input:
                test_story_inputs = select_field(eval_features, 'story_input')

            # 用来标记batch中的每一个样本属于原始样本的哪一个样本
            eval_key_indices = torch.tensor(list(range(len(eval_labels))), dtype=torch.long)

            test_data = TensorDataset(eval_input_ids, eval_input_mask, eval_key_indices, eval_output_ids,
                                        eval_output_mask, eval_output_ids_stories, eval_output_mask_stories)

            data_to_pickle = {'test_data': test_data,
                              'test_story_input': test_story_inputs if use_story_input else None,
                              'eval_input_ids_index': eval_all_input_ids_index,
                              'eval_output_ids_index': eval_all_output_ids_index,
                              'eval_output_ids_s_index': eval_all_output_ids_s_index,
                              'gd_story': gt_stories}

            if 'wp' not in args.file_suffix:
                with open(os.path.join(args.data_dir, 'toe/roc_test_data.pickle'), 'wb') as file:
                    pickle.dump(data_to_pickle, file)
            else:
                with open(os.path.join(args.data_dir, 'toe/wp_test_data.pickle'), 'wb') as file:
                    pickle.dump(data_to_pickle, file)

        # 这里同样要把index转换一下
        if args.toe_flag == 'True':
            # 这里是要把这一部分feature转化成moe可用的index
            test_moe_all_input_ids_index = convert_to_toe_index(test_data, copy.deepcopy(eval_all_input_ids_index),
                                                                flag='encoder_input_id')

        # 测试的时候统一对所有的样本进行测试
        if local_rank == -1:   # 是否分布式决策sampler的规则
            eval_sampler = SequentialSampler(test_data)
        else:
            
            eval_sampler = DistributedSampler(test_data)  

        # 载入对应的DataLoader
        test_dataloader = DataLoader(test_data, sampler=eval_sampler, batch_size=args.eval_batch_size)

        # preds是一个list(list)数据结构，内层的list包含的是一个batch中所有预测的故事，且每一个故事都是一个字符串存储在list中
        # golds是一个list(list)数据结构，内层的list包含的是一个batch中所有groundtruth的故事，且每一个groundtruth都是一个字符串存储在list中
        # perplexity记录的每一个batch中的perplexity的大小
        preds, golds, events, perplexity = [], [], [], []
        # pred_to_eval是一个list数据结构，list中的每一项都是一个样本真实从prediction到evaluation要进行比对的地方
        # gold_to_eval是一个list数据结构,list中的每一项都是一个样本真实从evaluation到prediction要进行比对的地方
        pred_to_eval, gold_to_eval = [], []
        ddp_model.eval()
        ddp_story_model.eval()

        wrong_structure, wrong_gold = 0, 0

        perplexity, gen_perplexity, overlaps, overlap_ts, overlap_as = [], [], [], [], []
        repeat, distinct, repeat_f, distinct_f = [[] for _ in range(4)], [[] for _ in range(4)], \
                                                 [[] for _ in range(4)], [[] for _ in range(4)]
        
        # 这里替换成自己的
        distinct_ugrams, distinct_bgrams, distinct_tgrams, distinct_fgrams = Counter(), Counter(), Counter(), Counter()

        gen_all_perp, gen_avg_perp, gen_perplexity, token_len = [], [], [], []
        pred_storylines = []
        missing_counter = 0
        # 取出相应的batch数据集

        for batch in tqdm(test_dataloader, desc="Evaluating"):
            # 转移到对应的GPU设备上
            batch = tuple(t.to(device) for t in batch)
            input_ids, input_masks, instance_indices, output_ids, output_masks, output_ids_s, output_masks_s = batch

            if args.toe_flag == 'True':
                test_moe_input_index = [test_moe_all_input_ids_index[index] for index in instance_indices]

            with torch.no_grad():
                
                if args.toe_flag == 'True':
                    # 这里同样第二项是不输入的
                    storylines = model.generate(input_ids=input_ids, prompt_index=test_moe_input_index,
                                                attention_mask=input_masks, max_length=args.gen_storyline_len,
                                                toe_flag=args.toe_flag)
                else:
                    storylines = model.generate(input_ids, attention_mask=input_masks,
                                                max_length=args.gen_storyline_len)

                pred_storylines.extend(tokenizer.batch_decode(storylines, skip_special_tokens=True))

                if use_story_input:
                    storylines = make_new_story_input_update(storylines[:, 2:], output_ids, tokenizer,
                                                    test_story_inputs, instance_indices)

                    # storylines = make_new_story_input_nullify(storylines)
                else:
                    # 如果不用story_input就直接排除第一位的</s>
                    storylines = storylines[:, 1:]

                # 同时要mask掉新的故事线中存在的padding，因为在拼接真实的，完整的故事线过程中不存在对batch的tokenizer的操作，因此不会自动做padding的补全
                storyline_masks = torch.where(storylines == 1, 0, 1)

                # 这里做一个decoder的输入，这里也是不设置为-100的，需要自己计算loss，测试一下换过来的，让decoder的输入也成为-100
                decoder_output_ids_s = shift_tokens_right(output_ids_s, tokenizer.pad_token_id)

                # 算baseline的时候需要用上这个
                if 'wp' not in args.file_suffix:
                    # shift right token以后算loss的时候把第一句话给mask掉，只算生成的perplexity的差异
                    output_ids_s = nullify_story_inputs(output_ids_s, tokenizer, test_story_inputs, instance_indices)

                # 如果是这里的话要多加一步，把所有-100的部分都变成1，这样计算loss的时候就可以把前面这一部分给忽略掉
                output_ids_s.masked_fill_(output_ids_s==-100, tokenizer.pad_token_id)

                # 手动计算后续的loss
                output = ddp_story_model(storylines, attention_mask=storyline_masks,
                                            decoder_input_ids=decoder_output_ids_s, decoder_attention_mask=output_masks_s)
                
                # 这里我们再另外单独的计算Loss
                ce_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id, reduction='none')
                lm_logits_s = output.logits
                
                # 这里照常计算loss就可以
                test_loss_s = ce_loss_fct(lm_logits_s.view(-1, lm_logits_s.shape[-1]), output_ids_s.view(-1))
                test_loss_s = test_loss_s.view(output_ids_s.size(0), -1)

                # 然后和train一样单独计算它的loss，这样得到的应该要精准很多
                cnter_test_loss_s = (output_ids_s != 1).sum(dim=1)
                test_loss_s = test_loss_s.sum() / sum(cnter_test_loss_s)

                if torch.distributed.is_initialized():
                    sync_test_loss_s = test_loss_s.detach().clone().cuda() if not test_loss_s.is_cuda else test_loss_s.detach().clone()
                    gather_test_loss_s = [torch.zeros_like(sync_test_loss_s) for _ in range(torch.distributed.get_world_size())]
                    torch.distributed.all_gather(gather_test_loss_s, sync_test_loss_s)
                    # 这里也同样，只用在一个gpu的进程上执行就可以，这里如果去调评测的batch size还可以有不同的值
                    if torch.distributed.get_rank() == 0:
                        gather_test_loss_s = [torch.exp(test_loss_s).item() for test_loss_s in gather_test_loss_s]
                        perplexity.extend(gather_test_loss_s)
                else:
                    # 困惑度的本质就是loss取一个对数值即可
                    perplexity.append(torch.exp(test_loss_s).item())

                # 是否要进行topk的采样
                if args.topk_sample:
                    res = story_model.generate(storylines, attention_mask=storyline_masks, max_length=1024,
                                               return_dict_in_generate=True, output_scores=True,
                                               do_sample=True)
                else:
                    # 这里照常生成后续的story即可
                    # 生成最终的故事，实际在做生成的时候，是没有decoder_input_ids的，在训练的时候才会有这个输入,以dict的形式返回各项值，但是依然采用的是默认的beam search这一点是尤其要注意的，bart模型采用的就是默认的beam search
                    res = story_model.generate(storylines, attention_mask=storyline_masks, max_length=1024,
                                               return_dict_in_generate=True, output_scores=True)
                # 生成的故事真实的故事
                # 是一个list，list的每一项是一个字符串组成的故事
                batch_preds = tokenizer.batch_decode(res.sequences, skip_special_tokens=True)
                # 实际输出故事的groundtruth
                batch_golds = [eval_all_stories[x] for x in instance_indices.tolist()]

                # batch_preds是一个list，list中的每一项都是这个batch中用字符串组成的故事
                preds.extend(batch_preds)
                # batch_golds是一个list，list中的每一项都是这个batch中用字符串组成的groundtruth故事
                golds.extend(batch_golds)

        # 到此为止交给某一个设备集中处理会更好一些
        if torch.distributed.is_initialized():
            # 将本地的字符串换成字节
            local_bytes_preds_storylines_list = [s.encode('utf-8') for s in pred_storylines]
            local_bytes_preds_list = [s.encode('utf-8') for s in preds]
            local_bytes_golds_list = [s.encode('utf-8') for s in golds]

            # 统计并收集本地的最大长度
            local_sizes_preds_storylines = torch.tensor([len(b) for b in local_bytes_preds_storylines_list], dtype=torch.int64, device=device)
            local_sizes_preds = torch.tensor([len(b) for b in local_bytes_preds_list], dtype=torch.int64, device=device)
            local_sizes_golds = torch.tensor([len(b) for b in local_bytes_golds_list], dtype=torch.int64, device=device)

            # 收集所有进程的长度数据进行填充
            all_sizes_preds_storylines = [torch.empty_like(local_sizes_preds_storylines) for _ in range(world_size)]
            all_sizes_preds = [torch.empty_like(local_sizes_preds) for _ in range(world_size)]
            all_sizes_golds = [torch.empty_like(local_sizes_golds) for _ in range(world_size)]

            torch.distributed.all_gather(all_sizes_preds_storylines, local_sizes_preds_storylines)
            torch.distributed.all_gather(all_sizes_preds, local_sizes_preds)
            torch.distributed.all_gather(all_sizes_golds, local_sizes_golds)

            # 计算全局的最大程度
            global_max_size_preds_storylines = max([s.max().item() for s in all_sizes_preds_storylines])  
            global_max_size_preds = max([s.max().item() for s in all_sizes_preds])  
            global_max_size_golds = max([s.max().item() for s in all_sizes_golds])

            # 使用零填充到最大的长度
            def pad_bytes(b, max_len):
                return b + bytes([0] * (max_len - len(b)))
            
            # 填充到最大长度
            padded_local_bytes_preds_storylines = [pad_bytes(b, global_max_size_preds_storylines) for b in local_bytes_preds_storylines_list]
            padded_local_bytes_preds = [pad_bytes(b, global_max_size_preds) for b in local_bytes_preds_list]
            padded_local_bytes_golds = [pad_bytes(b, global_max_size_golds) for b in local_bytes_golds_list]

            # 创建等尺寸的张量
            local_tensor_preds_storyolines = torch.ByteTensor(np.frombuffer(b''.join(padded_local_bytes_preds_storylines), dtype=np.uint8)).to(device)
            local_tensor_preds = torch.ByteTensor(np.frombuffer(b''.join(padded_local_bytes_preds), dtype=np.uint8)).to(device)
            local_tensor_golds = torch.ByteTensor(np.frombuffer(b''.join(padded_local_bytes_golds), dtype=np.uint8)).to(device)

            # 汇总所有线程的东西
            gathered_preds_storylines = [torch.empty_like(local_tensor_preds_storyolines) for _ in range(world_size)]
            gathered_preds = [torch.empty_like(local_tensor_preds) for _ in range(world_size)]
            gathered_golds = [torch.empty_like(local_tensor_golds) for _ in range(world_size)]
            
            torch.distributed.all_gather(gathered_preds_storylines, local_tensor_preds_storyolines)
            torch.distributed.all_gather(gathered_preds, local_tensor_preds)
            torch.distributed.all_gather(gathered_golds, local_tensor_golds)

            # 这里也同样，只用在一个gpu的进程上执行就可以，这里如果去调评测的batch size还可以有不同的值
            if torch.distributed.get_rank() == 0:

                # 展平记录的长度数据
                all_pred_storyline_sizes = torch.cat(all_sizes_preds_storylines).cpu().numpy()
                all_pred_sizes = torch.cat(all_sizes_preds).cpu().numpy()
                all_gold_sizes = torch.cat(all_sizes_golds).cpu().numpy()

                # 合并得到的所有字节数据
                all_preds_storyline_bytes = b''.join([t.cpu().numpy().tobytes() for t in gathered_preds_storylines])
                all_preds_bytes = b''.join([t.cpu().numpy().tobytes() for t in gathered_preds])
                all_golds_bytes = b''.join([t.cpu().numpy().tobytes() for t in gathered_golds])

                # 将合并的字节数据重构为二维数组方便后续进行解码
                all_padded_preds_storylines_bytes = np.frombuffer(all_preds_storyline_bytes, dtype=np.uint8).reshape(-1, global_max_size_preds_storylines)
                all_padded_preds_bytes = np.frombuffer(all_preds_bytes, dtype=np.uint8).reshape(-1, global_max_size_preds)
                all_padded_golds_bytes = np.frombuffer(all_golds_bytes, dtype=np.uint8).reshape(-1, global_max_size_golds)

                # 对上述的操作进行解码处理
                decode_preds_storylines, decode_preds, decode_golds = [], [], []
                for k in range(len(all_pred_storyline_sizes)):
                    valid_bytes = all_padded_preds_storylines_bytes[k, :all_pred_storyline_sizes[k]].tobytes()
                    decode_preds_storylines.append(valid_bytes.decode('utf-8', errors='replace'))

                for i in range(len(all_pred_sizes)):
                    valid_bytes = all_padded_preds_bytes[i, :all_pred_sizes[i]].tobytes()
                    decode_preds.append(valid_bytes.decode('utf-8', errors='replace'))
                
                for j in range(len(all_gold_sizes)):
                    valid_bytes = all_padded_golds_bytes[j, :all_gold_sizes[j]].tobytes()
                    decode_golds.append(valid_bytes.decode('utf-8', errors='replace'))

                preds_storylines = decode_preds_storylines
                preds = decode_preds
                golds = decode_golds

                # 在这里汇聚到一台设备上集中处理
                for i, (pred, gold) in enumerate(zip(preds, golds)):
                    # 每一个生成的故事的token的长度
                    token_len.append(len(pred.split(' ')))
                    # 对预测的句子做句子的切分，返回的是一个list
                    sents = sep_output_sents(pred)
                    # 对真实的groundtruth的句子进行句子的切分，返回的是一个list
                    gold = sep_output_sents(gold)

                    if len(sents) == 1 or len(gold) == 1:
                        missing_counter += 1
                        continue

                    if 'wp' in args.file_suffix:
                        # 这里不考虑第一个句子，因为在storyline制备的时候已经加上去了
                        pred_to_eval.append(pred)
                        start = 0
                    else:
                        # 实际的从eval到groundtruth要考量的句子
                        pred_to_eval.append(' '.join(sents[1:]))
                        start = 1
                    # 实际从groundtruth到eval要考量的句子
                    gold_to_eval.append(' '.join(gold[start:]))

                    """
                    # 处理成自己的，保持和standard_compute_metric一致
                    # 遍历1~4就可以得到当前句子的所有1grams,2grams,3grams,4grams
                    for j in range(4):
                        ngrams = collect_all_ngrams_flatten(sents[start:], n=j+1)
                        if len(ngrams) == 0:
                            # missing_counter += 1
                            continue
                        # 记录当前对应sentences的ngrams是否有重复项
                        repeat_f[j].append(contains_repeat(ngrams))
                        # 记录当前对应sentences的ngrams的重复率有多高
                        distinct_f[j].append(cal_distinct(ngrams))
                    """

                    for j in range(4):
                        ngrams = collect_all_ngrams_flatten(sents[start:], n=j+1)
                        if len(ngrams) == 0:
                            continue
                        repeat_f[j].append(contains_repeat(ngrams))
                    
                    sentences = nltk.sent_tokenize(pred)
                    tokenized_sentences = [nltk.word_tokenize(sentence) for sentence in sentences]
                    tokenized_sentences = [[word.lower() for word in tokens] for tokens in tokenized_sentences]

                    for tokens in tokenized_sentences:
                        distinct_ugrams.update(list(nltk.ngrams(tokens, 1)))
                        distinct_bgrams.update(list(nltk.ngrams(tokens, 2)))
                        distinct_tgrams.update(list(nltk.ngrams(tokens, 3)))
                        distinct_fgrams.update(list(nltk.ngrams(tokens, 4)))

                # 文件名称，把最后的/去掉了，直接取要的model_name即可，里面已经包含了seed，这里的seed就不再设定了
                filename = args.model_dir.split('story_generation/')[-1][:-1]
                out_dir = 'generation_wp' if 'wp' in args.file_suffix else 'generation'

                if args.topk_sample:
                    filename += "_topk_sample"
                with open("/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/%s/storylines_from_%s.json" % (out_dir, filename), 'w') as outfile:
                    # 存进预测的故事线
                    json.dump(preds_storylines, outfile)
                with open("/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/%s/stories_from%s.json" % (out_dir, filename), 'w') as outfile:
                    # 存进写好的故事
                    json.dump(preds, outfile)

                log_info("Total %d wrong structures" % wrong_structure)

                # 生成的故事线的平均perplexity
                log_info("Gold Sequence Perplexity %.4f" % np.mean(perplexity))
                # 平均的token_len
                log_info("Average Token Length %.4f" % np.mean(token_len))
                log_info("==========")
                # 从1gram到4grams的repeat和distincttion的信息
                for k in range(4):
                    log_info("Flatten Repeat-%s %.4f" % (k+1, np.mean(repeat_f[k])))
                    if k == 0:
                        grams = distinct_ugrams
                    elif k == 1:
                        grams = distinct_bgrams
                    elif k == 2:
                        grams = distinct_tgrams
                    elif k == 3:
                        grams = distinct_fgrams
                    log_info('Total {} Grams: {}, Distinct {} Grams Ratio: {}'.format(k+1, len(grams), k+1, (len(grams) / sum(grams.values())) * 100))
                    log_info("==========")
                log_info("Missing Ratio %.4f" % (missing_counter / float(len(golds))))

                # evaluating
                print('Start evaluating ...')
                nlgeval = NLGEval(no_skipthoughts=True, no_glove=True)
                # 显示最终的评测指标计算结果
                metrics_dict = nlgeval.compute_metrics([gold_to_eval], pred_to_eval)
                print(metrics_dict)

        else:
            # 在这里汇聚到一台设备上集中处理
            for i, (pred, gold) in enumerate(zip(preds, golds)):
                # 每一个生成的故事的token的长度
                token_len.append(len(pred.split(' ')))
                # 对预测的句子做句子的切分，返回的是一个list
                sents = sep_output_sents(pred)
                # 对真实的groundtruth的句子进行句子的切分，返回的是一个list
                gold = sep_output_sents(gold)

                if len(sents) == 1 or len(gold) == 1:
                    missing_counter += 1
                    continue

                if 'wp' in args.file_suffix:
                    # 这里不考虑第一个句子，因为在storyline制备的时候已经加上去了
                    pred_to_eval.append(pred)
                    start = 0
                else:
                    # 实际的从eval到groundtruth要考量的句子
                    pred_to_eval.append(' '.join(sents[1:]))
                    start = 1
                # 实际从groundtruth到eval要考量的句子
                gold_to_eval.append(' '.join(gold[start:]))

                """
                # 处理成自己的，保持和standard_compute_metric一致
                # 遍历1~4就可以得到当前句子的所有1grams,2grams,3grams,4grams
                for j in range(4):
                    ngrams = collect_all_ngrams_flatten(sents[start:], n=j+1)
                    if len(ngrams) == 0:
                        # missing_counter += 1
                        continue
                    # 记录当前对应sentences的ngrams是否有重复项
                    repeat_f[j].append(contains_repeat(ngrams))
                    # 记录当前对应sentences的ngrams的重复率有多高
                    distinct_f[j].append(cal_distinct(ngrams))
                """

                sentences = nltk.sent_tokenize(pred)
                tokenized_sentences = [nltk.word_tokenize(sentence) for sentence in sentences]
                tokenized_sentences = [[word.lower() for word in tokens] for tokens in tokenized_sentences]
                for j in range(4):
                    ngrams = []
                    for tokens in tokenized_sentences[start:]:
                        ngrams.extend(list(nltk.ngrams(tokens, j+1)))
                    repeat_f[j].append(contains_repeat(ngrams))

                for tokens in tokenized_sentences:
                    distinct_ugrams.update(list(nltk.ngrams(tokens, 1)))
                    distinct_bgrams.update(list(nltk.ngrams(tokens, 2)))
                    distinct_tgrams.update(list(nltk.ngrams(tokens, 3)))
                    distinct_fgrams.update(list(nltk.ngrams(tokens, 4)))

            # 文件名称，把最后的/去掉了，直接取要的model_name即可，里面已经包含了seed，这里的seed就不再设定了
            filename = args.model_dir.split('story_generation/')[-1]
            out_dir = 'generation_wp' if 'wp' in args.file_suffix else 'generation'

            if args.topk_sample:
                filename += "_topk_sample"
            with open("../%s/storylines_from%s_%s.json" % (out_dir, filename), 'w') as outfile:
                # 存进预测的故事线
                json.dump(pred_storylines, outfile)
            with open("../%s/stories_from%s_%s.json" % (out_dir, filename), 'w') as outfile:
                # 存进写好的故事
                json.dump(preds, outfile)

            log_info("Total %d wrong structures" % wrong_structure)

            # assert len(repeat_f[0]) == len(distinct_f[0]) == len(golds) - missing_counter

            # 生成的故事线的平均perplexity
            log_info("Gold Sequence Perplexity %.4f" % np.mean(perplexity))
            # 平均的token_len
            log_info("Average Token Length %.4f" % np.mean(token_len))
            log_info("==========")
            # 从1gram到4grams的repeat和distincttion的信息
            for k in range(4):
                log_info("Flatten Repeat-%s %.4f" % (k+1, np.mean(repeat_f[k])))
                if k == 0:
                    grams = distinct_ugrams
                elif k == 1:
                    grams = distinct_bgrams
                elif k == 2:
                    grams = distinct_tgrams
                elif k == 3:
                    grams = distinct_fgrams
                log_info('Total {} Grams: {}, Distinct {} Grams Ratio: {}'.format(k+1, k+1, len(grams), (len(grams) / sum(grams.values())) * 100))
                log_info("==========")
            log_info("Missing Ratio %.4f" % (missing_counter / float(len(golds))))

            # evaluating
            print('Start evaluating ...')
            nlgeval = NLGEval(no_skipthoughts=True, no_glove=True)
            # 显示最终的评测指标计算结果
            metrics_dict = nlgeval.compute_metrics([gold_to_eval], pred_to_eval)
            print(metrics_dict)

if __name__ == "__main__":
    main()
