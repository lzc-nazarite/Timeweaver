# coding=utf-8
# Copyright 2018 The Google AI Language Team Authors and The HugginFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.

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
import copy
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["OMP_NUM_THREADS"] = "2"
import logging
import argparse
import json
import random
from tqdm import tqdm, trange
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import CrossEntropyLoss
from transformers import AutoTokenizer, T5ForConditionalGeneration, BartForConditionalGeneration, BartConfig
from transformers import set_seed
from moe_bart import MoE_Bart 
# from moe_bart_deepseek import MoE_Bart
from moe_bart_large import MoE_Bart_large
from utils import *
from optimization import *
from pathlib import Path
import re
import math
from collections import Counter
import h5py
import pickle

"""
这个文件应该涵盖了Temporal-of-Expert以及普通模型的的所有情况类型，包括了
- 普通的plan and write
- event-level的otrl
- event-level和batch-level共同平替的otrl
并且都要随着配置文件的变化能够自由切换，最核心的部分还是处理event和sentence index的时候很多地方要发生相应的变化
"""

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

PYTORCH_PRETRAINED_ROBERTA_CACHE = Path(os.getenv('PYTORCH_PRETRAINED_ROBERTA_CACHE',
                                                  Path.home() / '.pytorch_pretrained_roberta'))

"""
这里在标注index，确定event和sentence的位置，以及找对应的loss的时候要注意下列几点
对storyline模型来说，假定我们有一条数据"I am very happy<before>and you<after>"
对输入storyline decoder的输入来说，数据是"</s><s>I am very happy<before>and you<after>"
对storyline decoder的输出来说，数据是"<s>I am very happy<before>and you<after>"

对story模型来说，假定我们有一条数据"I am very happy.<before>and you!"
对输入story decoder的输入来说，数据是"</s><s>I am very happy.<before>and you!"
对storyline decoder的输出来说，数据是"<s>I am very happy<before>and you<after>", 这里要特别注意，它的decoder也是带标签的

但是要注意对encoder来说，它的输入只有<s>的开头，不需要decoder_start_token</s>作为输入

首先先说tokenizer中的标注，不论是event还是sentence都是以</s><s>为头的标注
比如"</s><s>I am very happy<before>"中的<before>标注就是6，"</s><s>I am very happy."中的句号标注就是6

然后是event和sentence的表示获取
对storyline decoder来说，event representation的获取就是，要排除一开始的</s>和<s>，所以第一件事件的从2开始，由于不能包含<before>，右侧直接选取对应索引即可
对后续的事件左侧不能包含上一件事情的<before>，所以从上一件的索引+1，而右侧同样是不能包含<after>，直接取右侧的索引即可

对story decoder来说，sentence representation，要排除一开始的</s>和<s>，所以第一件事从2开始，由于要包含最后的句号，右侧要包含.，所以要取索引 +1作为右侧
对后续的句子来说左侧不能包含上一件事情的<before>，所以从上一件的索引+1，而右侧同样要包含句子的结果，所以要取右侧的索引加+1

然后是OT的Loss计算来说(注意Loss的计算和表示的获取是错位的，这是因为</s>的输入，预测是<s>的loss，相互之间错开了一位)
对storyline decoder来说，event loss的获取是，只需要排除一开始的</s>，因为<s>已经在预测事件的第一个词了，所以从1开始，由于不能包含对<before>的loss预测，右侧直接取对应的索引-1
对后续的事件来说，左侧不能包含上一件事情的<before>，但是下一件事的loss计算应该是上一件事末尾的词预测的，所以左侧就是上一件的索引，右侧是本事件的索引-1

对story decoder来说，sentence loss的获取是，同样要排除一开始的</s>，因为<s>已经在预测事件的死一个词了，所以从1开始，但是要包含对句子末尾的loss预测，右侧在-1的基础上要+1，相当于不变
对后续句子来说，左侧不能包含上一件事情的末尾，但是下一件事的loss计算应该是上一件事末尾的词预测的，所以左侧就是上一件的索引，右侧则是本事件的索引-1+1
"""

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def cnt(loss):
    # 本质上就是计算每一个样本中loss的非零值
    cnter = torch.Tensor([torch.count_nonzero(l) for l in loss])
    cnter.require_grad = False
    return cnter.to(device)

    # 判断序列中任意两个数之间是否是挨在一起的
def judge_num_adjacent(num_list):
    if len(num_list) == 1:
        return False
    for i in range(len(num_list) - 1):
        if abs(num_list[i] - num_list[i+1]) != 1:
            pass
        else:
            return True
    return False

def get_event_representation_from_generated_storyline(storylines, output_index, encoder_output_hidden_states):
    """
    要从storyline当中解析出生成storyline的事件表达。
    storylines是生成的storyline，这里特别注意的是storylines对应的是encoder的输入，它的开头是[0]，而不是decoder中start_token[2]
    output_index是groundtruth的结果，用来判断生成的storyline的事件个数是否合理
    encoder和decoder的hidden states则是用来抽取相应的事件表达的
    end_flag完备的情况下说明没有插入<eoe>token，这个时候是具备意义的
    """
    event_optimal_transport, word_optimal_transport = False, False
    batch_size = storylines.size(0)
    batch_gold_index_count = [len(sample_output_index) for sample_output_index in output_index]
    special_token_id = [50265, 50266, 50267, 50268]    # 分别表示<eoe>,<before>,<after>,<vague>的token id
    pad_token_id = 1
    # 把这四个特殊的token对应的位置全部都找出来
    prompt_one_matrix = (storylines == special_token_id[0]) + (storylines == special_token_id[1]) + \
                        (storylines == special_token_id[2]) + (storylines == special_token_id[3])

    # 获取这些位置的索引，有可能是一个都没有的，这里到时候需要debug一遍看看
    prompt_index = torch.nonzero(prompt_one_matrix).tolist()

    # 空的话就直接跳过了，但是理论上是不会空的
    if len(prompt_index) != 0:

        # 把上面的prompt_index，按照相应的batch切分到不同的类别当中
        split_prompt_index = [[] for i in range(batch_size)]
        
        # 按照取出的每一个prompt_index对应的batch，加入到它对应的索引当中，这样就得到了每一个batch对应的精确位置
        for sample_prompt_index in prompt_index:
            split_prompt_index[sample_prompt_index[0]].extend(sample_prompt_index[1:])

        # 首先是完整性要求，也就是和groundtruth对应的事件个数应该是一致的
        entire_flag = all([len(sample_split_prompt_index) == batch_gold_index_count[i] for i, sample_split_prompt_index in enumerate(split_prompt_index)])

        # 然后是非连续性要求，也就是两个prompt的索引，不能相互挨着，否则中间是缺少事件表达的，这也是不合理的
        continuous_flag = any([judge_num_adjacent(sample_split_prompt_index) for sample_split_prompt_index in split_prompt_index])

        # 最后是尾缀的要求，也就是要求每一个storyline的最后一位应该是一个special_token，否则不太合理(即生成的stroyline并不完整，但是这里并没有强制最后一个一定要是<eoe>)
        suffix_token_index = [sample_split_prompt_index[-1] for sample_split_prompt_index in split_prompt_index]
        # <s>I love you<before></s><pad>，减去2是为了索引恰好包括<before>

        # 减去2是要把末尾的</s>给排除掉
        storylines_end_token_index = ((storylines != pad_token_id).sum(1) -2).tolist()
        suffix_flag = suffix_token_index == storylines_end_token_index
    
    else:
        entire_flag = False

    # 判断是否满足三者，如果满足的话说明是完整的故事线，可以抽取其中的事件表达，通过debug
    if (entire_flag and not continuous_flag and suffix_flag):

        event_optimal_transport = True
        word_optimal_transport = False
        # 直接开始计算事件的表达
        generated_event_representation = [[] for _ in range(batch_size)]
        for i in range(batch_size):

            # 取出第i个batch中的内容
            sample_event_index = split_prompt_index[i]
            # 左侧为1，是要跳过<s>的表达
            generated_event_representation[i].append(torch.mean(
                encoder_output_hidden_states[i, 1:sample_event_index[0]], dim=0))
            # 前面添加了一项，所以这里要先减去1
            for j in range(len(sample_event_index)-1):
                # 求取当前的事件表达，这里j+1是因为接着上面从1开始，而外面的+1是为了跳过temporal prompt的表达，右侧则是直接不包括即可
                generated_event_representation[i].append(torch.mean(encoder_output_hidden_states[i,
                                                                    sample_event_index[j] + 1:sample_event_index[j+1], :], dim=0))
        return generated_event_representation, event_optimal_transport, word_optimal_transport

    else:
        # 否则说明生成的故事线不能切分成完整的若干个事件，只能以token为单位进行OT的计算(这里debug完毕)
        word_optimal_transport = True
        event_optimal_transport = False
        # 直接开始计算事件的表达
        generated_event_representation = [[] for i in range(batch_size)]
        for i in range(batch_size):
            # 首先还是处理第一项，这里要从1开始是因为想要跳过一开始的<s>token
            generated_event_representation[i].append(torch.mean(
                encoder_output_hidden_states[i, 1:2, :], dim=0
            ))
            # 这里减去2是为了去除一开始的上面加的那一组，并且要除去一开始的<s>，而storyline_end_token_index记录的是2之前的这个Token的索引，但长度是要比索引大一位的，所以需要+1
            # 恰好是最后一个token的表达
            for j in range(storylines_end_token_index[i]-2 + 1):
                generated_event_representation[i].append(torch.mean(encoder_output_hidden_states[i,
                                                                    j+2:j+3, :], dim=0))
        # 返回对应的表达
        return generated_event_representation, event_optimal_transport, word_optimal_transport

def fine_grained_for_ot(args, loss_bak, event_index, independent_reward, batch_sentence_position, batch_transport_matrix):
    """
    loss_bak指的是storyline model在decoder生成的loss，event_index是对应的storyline model在decoder对应的event的index
    independent_reward指的是story model生成的loss
    sentence_index是story model在decoder输入的sentence的切分
    batch_transport_matrix 计算OT时候得到的最优传输矩阵
    """
    # 最终进行loss scaling的matrix，没有涉及的部分，都不是那么重要，直接设置为1即可
    batchsize = len(batch_sentence_position)

    # 设定一个对storyline model生成的loss进行缩放的矩阵
    loss_sclaing_matrix = torch.ones_like(loss_bak, dtype=torch.float32)

    # 所有reward loss进行排列
    batch_reward_loss = []

    # 开始根据story decoder生成的loss来计算对应的reward
    for i in range(batchsize):
        sentence_position = batch_sentence_position[i]
        reward_loss = []
        # 注意这里是计算loss的，所以第一项应该为1，后面-1也是因为减loss,+1是因为要囊括最后一个标点符号，这里我们在计算loss的时候最后一项已经不是标点符号了，所以要去掉最后的的+1
        reward_loss.append(torch.mean(independent_reward[i, 1: sentence_position[0] -1 + 1], dim=0))
        for j in range(len(sentence_position) - 1):
            # 左侧不减去1是因为正好对应下一个词的预测，右侧应该是-1，不能包含special token来当作句子的loss
            reward_loss.append(torch.mean(independent_reward[i, sentence_position[j] -1 + 1: sentence_position[j+1] -1 + 1], dim=0))
        batch_reward_loss.append(torch.stack(reward_loss, dim=0))  # 这个应该缩进到里面

    # 用上面算出来的reward准备计算optimal transport的矩阵(通过debug)，计算loss这里没有太大问题
    allocate_matrix = []
    for i in range(batchsize):
        # 确保reward的数量和sentence中得到的数量是能够对得上的
        assert batch_reward_loss[i].size(0) == len(batch_sentence_position[i])
        # 确保它们的维度是能够对齐的
        assert batch_transport_matrix[i].size(1) == batch_reward_loss[i].size(0)
        # 这里首先计算reward，但是OT的矩阵本身会进行一段的缩放，这里需要对缩放进行补偿
        allocate_matrix.append(batch_transport_matrix[i].size(0) * torch.matmul(batch_transport_matrix[i], batch_reward_loss[i]))

    # 得到了最终的系数之后就开始对最后的loss进行赋值缩放，这里主要是根据是否进行otrl来进行细致的区分，首先是OTRL的情况
    for i in range(batchsize):
        mean_sample_allocate_matrix = allocate_matrix[i] / torch.mean(allocate_matrix[i], dim=0, keepdim=True)
        sample_event_position = event_index[i]
        # 确保维度能够对齐
        assert len(sample_event_position) == mean_sample_allocate_matrix.size(0)
        # 这里对应的是story model的输出，它本身就是带标签的，所以这里不用担心，这里对应-1是要排除预测loss的影响，并且没有+1是不包括special token的loss
        loss_sclaing_matrix[i, 1:sample_event_position[0] - 1] = mean_sample_allocate_matrix[0]
        for j in range(len(sample_event_position) - 1):
            # 这里同理，左侧首先-1是排除预测loss的影响，然后+1是跳过special token，右侧减1是排除预测loss的影响，然后没有+1是为了不包括special token的loss
            loss_sclaing_matrix[i, sample_event_position[j]: sample_event_position[j+1]-1] = mean_sample_allocate_matrix[j+1]
    # 得到的loss映射矩阵不需要求导
    loss_sclaing_matrix.requires_grad = False

    # 接下来的hybrid这些依然是保持不变的
    if args.hybrid == 'True':
        # here we try a hybrid version, you can try or not try
        normalize_allocate_matrix = [torch.mean(sample_allocate_matrix) for sample_allocate_matrix in allocate_matrix]
        normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
        normalize_allocate_matrix = normalize_allocate_matrix / torch.mean(normalize_allocate_matrix, dim=0, keepdim=True)
        for i in range(batchsize):
            # 再进行一遍全局的赋值，对batch中的所有内容进行全局的赋值
            loss_sclaing_matrix[i, :] = loss_sclaing_matrix[i, :] * normalize_allocate_matrix[i]
        loss_sclaing_matrix.requires_grad = False

    return loss_sclaing_matrix

def fine_grained_for_ot2(args, loss_bak, event_index, independent_reward, batch_sentence_position, batch_transport_matrix):
    """
    loss_bak指的是storyline model在decoder生成的loss，event_index是对应的storyline model在decoder对应的event的index
    independent_reward指的是story model生成的loss
    sentence_index是story model在decoder输入的sentence的切分
    batch_transport_matrix 计算OT时候得到的最优传输矩阵
    """
    # 最终进行loss scaling的matrix，没有涉及的部分，都不是那么重要，直接设置为1即可
    batchsize = len(batch_sentence_position)

    # 设定一个对storyline model生成的loss进行缩放的矩阵
    loss_sclaing_matrix = torch.ones_like(loss_bak, dtype=torch.float32)

    # 所有reward loss进行排列
    batch_reward_loss = []

    # 开始根据story decoder生成的loss来计算对应的reward
    for i in range(batchsize):
        sentence_position = batch_sentence_position[i]
        reward_loss = []
        # 注意这里是计算loss的，所以第一项应该为1，后面-1也是因为减loss,+1是因为要囊括最后一个标点符号，这里我们在计算loss的时候最后一项已经不是标点符号了，所以要去掉最后的的+1
        reward_loss.append(torch.mean(independent_reward[i, 1: sentence_position[0] -1 + 1], dim=0))
        for j in range(len(sentence_position) - 1):
            # 左侧不减去1是因为正好对应下一个词的预测，右侧应该是-1，不能包含special token来当作句子的loss
            reward_loss.append(torch.mean(independent_reward[i, sentence_position[j] -1 + 1: sentence_position[j+1] -1 + 1], dim=0))
        batch_reward_loss.append(torch.stack(reward_loss, dim=0))  # 这个应该缩进到里面

    # 用上面算出来的reward准备计算optimal transport的矩阵(通过debug)，计算loss这里没有太大问题
    allocate_matrix = []
    for i in range(batchsize):
        # 确保reward的数量和sentence中得到的数量是能够对得上的
        assert batch_reward_loss[i].size(0) == len(batch_sentence_position[i])
        # 确保它们的维度是能够对齐的
        assert batch_transport_matrix[i].size(1) == batch_reward_loss[i].size(0)
        # 这里首先计算reward，但是OT的矩阵本身会进行一段的缩放，这里需要对缩放进行补偿
        allocate_matrix.append(batch_transport_matrix[i].size(0) * torch.matmul(batch_transport_matrix[i], batch_reward_loss[i]))

    # 得到了最终的系数之后就开始对最后的loss进行赋值缩放，这里主要是根据是否进行otrl来进行细致的区分，首先是OTRL的情况
    for i in range(batchsize):
        mean_sample_allocate_matrix = allocate_matrix[i] / torch.mean(allocate_matrix[i], dim=0, keepdim=True)
        sample_event_position = event_index[i]
        # 确保维度能够对齐
        assert len(sample_event_position) == mean_sample_allocate_matrix.size(0)
        # 这里对应的是story model的输出，它本身就是带标签的，所以这里不用担心，这里对应-1是要排除预测loss的影响，并且没有+1是不包括special token的loss
        loss_sclaing_matrix[i, 1:sample_event_position[0] - 1] = mean_sample_allocate_matrix[0]
        for j in range(len(sample_event_position) - 1):
            # 这里同理，左侧首先-1是排除预测loss的影响，然后+1是跳过special token，右侧减1是排除预测loss的影响，然后没有+1是为了不包括special token的loss
            loss_sclaing_matrix[i, sample_event_position[j]: sample_event_position[j+1]-1] = mean_sample_allocate_matrix[j+1]
    # 得到的loss映射矩阵不需要求导
    loss_sclaing_matrix.requires_grad = False

    # 接下来的hybrid这些依然是保持不变的
    if args.hybrid == 'True':
        # here we try a hybrid version, you can try or not try
        normalize_allocate_matrix = [sample_independent_reward.mean() for sample_independent_reward in independent_reward]
        normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
        normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
        for i in range(batchsize):
            # 再进行一遍全局的赋值，对batch中的所有内容进行全局的赋值
            loss_sclaing_matrix[i, :] = loss_sclaing_matrix[i, :] * normalize_allocate_matrix[i]
        loss_sclaing_matrix.requires_grad = False

    return loss_sclaing_matrix


def fine_grained_for_ewot(args, loss_bak, event_index, independent_reward, batch_sentence_position, batch_transport_matrix,
                        event_optimal_transport, word_optimal_transport):
    """
    loss_bak指的是storyline model在decoder生成的loss，event_index是对应的storyline model在decoder对应的event的index
    independent_reward指的是story model生成的loss
    sentence_index是story model在decoder输入的sentence的切分
    batch_transport_matrix 计算OT时候得到的最优传输矩阵
    event_optimal_transport 进行事件级别OT的标志
    word_optimal_transport 进行word级别OT的标志
    """
    # 它们两个应该只有一个能进行ot计算
    assert not event_optimal_transport & word_optimal_transport
    # 最终进行loss scaling的matrix，没有涉及的部分，都不是那么重要，直接设置为1即可
    batchsize = len(batch_sentence_position)

    # 设定一个对storyline model生成的loss进行缩放的矩阵
    loss_sclaing_matrix = torch.ones_like(loss_bak, dtype=torch.float32)

    # 所有reward loss进行排列
    batch_reward_loss = []

    for i in range(batchsize):
        sentence_position = batch_sentence_position[i]
        reward_loss = []
        # 注意这里是计算loss的，所以第一项应该为1，后面-1也是因为减loss,+1是因为要囊括最后一个标点符号，这里我们在计算loss的时候最后一项已经不是标点符号了，所以要去掉最后的的+1
        reward_loss.append(torch.mean(independent_reward[i, 1: sentence_position[0] -1 + 1], dim=0))
        for j in range(len(sentence_position) - 1):
            # 左侧不减去1是因为正好对应下一个词的预测，右侧应该是-1，不能包含special token来当作句子的loss
            reward_loss.append(torch.mean(independent_reward[i, sentence_position[j]: sentence_position[j+1]], dim=0))
        batch_reward_loss.append(torch.stack(reward_loss, dim=0))  # 这个应该缩进到里面

    # 用上面算出来的reward准备计算optimal transport的矩阵(通过debug)，计算loss这里没有太大问题
    allocate_matrix = []
    for i in range(batchsize):
        # 确保reward的数量和sentence中得到的数量是能够对得上的
        assert batch_reward_loss[i].size(0) == len(batch_sentence_position[i])
        # 确保它们的维度是能够对齐的
        assert batch_transport_matrix[i].size(1) == batch_reward_loss[i].size(0)
        # 这里需不需要放缩其实不是很关键
        allocate_matrix.append(torch.matmul(batch_transport_matrix[i], batch_reward_loss[i]))

    # 得到了最终的系数之后就开始对最后的loss进行赋值缩放，这里主要是根据是否进行otrl来进行细致的区分，首先是OTRL的情况
    if event_optimal_transport and not word_optimal_transport:
        for i in range(batchsize):
            mean_sample_allocate_matrix = allocate_matrix[i] / allocate_matrix[i].mean(dim=0, keepdim=True)
            sample_event_position = event_index[i]
            # 确保维度能够对齐
            assert len(sample_event_position) == mean_sample_allocate_matrix.size(0)
            # 这里对应的是story model的输出，它本身就是带标签的，所以这里不用担心，这里对应-1是要排除预测loss的影响
            loss_sclaing_matrix[i, 1:sample_event_position[0] - 1] = mean_sample_allocate_matrix[0]
            for j in range(len(sample_event_position) - 1):
                # 这里还是一样的，不能包括开头的<s>的生成，左侧 -1 + 1是为了不包括<before>等special token,右侧减1是为了loss
                loss_sclaing_matrix[i, sample_event_position[j]: sample_event_position[j+1]-1] = mean_sample_allocate_matrix[j+1]
        # 得到的loss映射矩阵不需要求导
        loss_sclaing_matrix.requires_grad = False

        # 接下来是最后的hybrid计算
        if args.hybrid == 'True':
            # here we try a hybrid version, you can try or not try
            normalize_allocate_matrix = [sample_allocate_matrix.mean() for sample_allocate_matrix in allocate_matrix]
            normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
            normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
            for i in range(batchsize):
                # 再进行一遍全局的赋值，对batch中的所有内容进行全局的赋值
                loss_sclaing_matrix[i, :] = loss_sclaing_matrix[i, :] * normalize_allocate_matrix[i]
            loss_sclaing_matrix.requires_grad = False

    else:
        # 否则它对应的是word event optimal transport(通过debug)，那么就只能在batch上进行比较做统一的放缩
        normalize_allocate_matrix = [sample_allocate_matrix.mean() for sample_allocate_matrix in allocate_matrix]
        normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
        normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
        # 最后进行统一的赋值归一化
        for i in range(batchsize):
            # 整行进行全体的赋值，这里的所有batch对应的全部都是完整赋值
            loss_sclaing_matrix[i, :] = normalize_allocate_matrix[i]
        loss_sclaing_matrix.requires_grad = False

    return loss_sclaing_matrix

def fine_grained_for_ewot2(args, loss_bak, event_index, independent_reward, batch_sentence_position, batch_transport_matrix,
                        event_optimal_transport, word_optimal_transport):
    
    # 这里再记录一个第二种算法，直接用原本的loss当作桥梁的算法
    # 它们两个应该只有一个能进行ot计算
    assert not event_optimal_transport & word_optimal_transport
    # 最终进行loss scaling的matrix，没有涉及的部分，都不是那么重要，直接设置为1即可
    batchsize = len(batch_sentence_position)

    # 设定一个对storyline model生成的loss进行缩放的矩阵
    loss_sclaing_matrix = torch.ones_like(loss_bak, dtype=torch.float32)

    # 所有reward loss进行排列
    batch_reward_loss = []

    if event_optimal_transport and not word_optimal_transport:
        for i in range(batchsize):
            sentence_position = batch_sentence_position[i]
            reward_loss = []
            # 注意这里是计算loss的，所以第一项应该为1，后面-1也是因为减loss,+1是因为要囊括最后一个标点符号，这里我们在计算loss的时候最后一项已经不是标点符号了，所以要去掉最后的的+1
            reward_loss.append(torch.mean(independent_reward[i, 1: sentence_position[0] -1 + 1], dim=0))
            for j in range(len(sentence_position) - 1):
                # 左侧不减去1是因为正好对应下一个词的预测，右侧应该是-1，不能包含special token来当作句子的loss
                reward_loss.append(torch.mean(independent_reward[i, sentence_position[j]: sentence_position[j+1]], dim=0))
            batch_reward_loss.append(torch.stack(reward_loss, dim=0))  # 这个应该缩进到里面

        # 用上面算出来的reward准备计算optimal transport的矩阵(通过debug)，计算loss这里没有太大问题
        allocate_matrix = []
        for i in range(batchsize):
            # 确保reward的数量和sentence中得到的数量是能够对得上的
            assert batch_reward_loss[i].size(0) == len(batch_sentence_position[i])
            # 确保它们的维度是能够对齐的
            assert batch_transport_matrix[i].size(1) == batch_reward_loss[i].size(0)
            # 这里需不需要放缩其实不是很关键
            allocate_matrix.append(torch.matmul(batch_transport_matrix[i], batch_reward_loss[i]))

        # 得到了最终的系数之后就开始对最后的loss进行赋值缩放，这里主要是根据是否进行otrl来进行细致的区分，首先是OTRL的情况
    
        for i in range(batchsize):
            mean_sample_allocate_matrix = allocate_matrix[i] / allocate_matrix[i].mean(dim=0, keepdim=True)
            sample_event_position = event_index[i]
            # 确保维度能够对齐
            assert len(sample_event_position) == mean_sample_allocate_matrix.size(0)
            # 这里对应的是story model的输出，它本身就是带标签的，所以这里不用担心，这里对应-1是要排除预测loss的影响
            loss_sclaing_matrix[i, 1:sample_event_position[0] - 1] = mean_sample_allocate_matrix[0]
            for j in range(len(sample_event_position) - 1):
                # 这里还是一样的，不能包括开头的<s>的生成，左侧 -1 + 1是为了不包括<before>等special token,右侧减1是为了loss
                loss_sclaing_matrix[i, sample_event_position[j]: sample_event_position[j+1]-1] = mean_sample_allocate_matrix[j+1]
        # 得到的loss映射矩阵不需要求导
        loss_sclaing_matrix.requires_grad = False

        # 接下来是最后的hybrid计算
        if args.hybrid == 'True':
            # here we try a hybrid version, you can try or not try
            normalize_allocate_matrix = [sample_independent_reward.mean() for sample_independent_reward in independent_reward]
            normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
            normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
            for i in range(batchsize):
                # 再进行一遍全局的赋值，对batch中的所有内容进行全局的赋值
                loss_sclaing_matrix[i, :] = loss_sclaing_matrix[i, :] * normalize_allocate_matrix[i]
            loss_sclaing_matrix.requires_grad = False

    else:
        # 否则它对应的是word event optimal transport(通过debug)，那么就只能在batch上进行比较做统一的放缩
        normalize_allocate_matrix = [sample_independent_reward.mean() for sample_independent_reward in independent_reward]
        normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
        normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
        for i in range(batchsize):
            # 再进行一遍全局的赋值，对batch中的所有内容进行全局的赋值
            loss_sclaing_matrix[i, :] = loss_sclaing_matrix[i, :] * normalize_allocate_matrix[i]
        loss_sclaing_matrix.requires_grad = False
    
    return loss_sclaing_matrix

def fine_grained_for_ewot3(args, loss_bak, event_index, independent_reward, batch_sentence_position, batch_transport_matrix,
                        event_optimal_transport, word_optimal_transport):
    """
    loss_bak指的是storyline model在decoder生成的loss，event_index是对应的storyline model在decoder对应的event的index
    independent_reward指的是story model生成的loss
    sentence_index是story model在decoder输入的sentence的切分
    batch_transport_matrix 计算OT时候得到的最优传输矩阵
    event_optimal_transport 进行事件级别OT的标志
    word_optimal_transport 进行word级别OT的标志
    """
    # 它们两个应该只有一个能进行ot计算
    assert not event_optimal_transport & word_optimal_transport
    # 最终进行loss scaling的matrix，没有涉及的部分，都不是那么重要，直接设置为1即可
    batchsize = len(batch_sentence_position)

    # 设定一个对storyline model生成的loss进行缩放的矩阵
    loss_sclaing_matrix = torch.ones_like(loss_bak, dtype=torch.float32)

    # 所有reward loss进行排列
    batch_reward_loss = []

    # 开始根据story decoder生成的loss来计算对应的reward
    if event_optimal_transport and not word_optimal_transport:
        for i in range(batchsize):
            sentence_position = batch_sentence_position[i]
            reward_loss = []
            # 注意这里是计算loss的，所以第一项应该为1，后面-1也是因为减loss,+1是因为要囊括最后一个标点符号，这里我们在计算loss的时候最后一项已经不是标点符号了，所以要去掉最后的的+1
            reward_loss.append(torch.mean(independent_reward[i, 1: sentence_position[0] -1 + 1], dim=0))
            for j in range(len(sentence_position) - 1):
                # 左侧不减去1是因为正好对应下一个词的预测，右侧应该是-1，不能包含special token来当作句子的loss
                reward_loss.append(torch.mean(independent_reward[i, sentence_position[j]: sentence_position[j+1]], dim=0))
            batch_reward_loss.append(torch.stack(reward_loss, dim=0))  # 这个应该缩进到里面

    elif word_optimal_transport and not event_optimal_transport:
        for i in range(batchsize):
            sentence_position = batch_sentence_position[i]
            reward_loss = []
            # 计算batch中每一个相应部分的loss，其实是有可能包括词的loss的
            for j in range(len(sentence_position)):
                # 这里的左侧也要减1，因为对应的是loss的计算，右侧就相当于往后挪一个单位，于是等效是不发生变化
                reward_loss.append(torch.mean(independent_reward[i, sentence_position[j] - 1:sentence_position[j] -1 + 1], dim=0))
            # 把它的loss拼成tensor
            batch_reward_loss.append(torch.stack(reward_loss, dim=0))

    # 用上面算出来的reward准备计算optimal transport的矩阵(通过debug)，计算loss这里没有太大问题
    allocate_matrix = []
    for i in range(batchsize):
        # 确保reward的数量和sentence中得到的数量是能够对得上的
        assert batch_reward_loss[i].size(0) == len(batch_sentence_position[i])
        # 确保它们的维度是能够对齐的
        assert batch_transport_matrix[i].size(1) == batch_reward_loss[i].size(0)
        # 这里是对这边进行了一步放缩的
        allocate_matrix.append(batch_transport_matrix[i].size(0) * torch.matmul(batch_transport_matrix[i], batch_reward_loss[i]))

    # 得到了最终的系数之后就开始对最后的loss进行赋值缩放，这里主要是根据是否进行otrl来进行细致的区分，首先是OTRL的情况
    if event_optimal_transport and not word_optimal_transport:
        for i in range(batchsize):
            mean_sample_allocate_matrix = allocate_matrix[i] / allocate_matrix[i].mean(dim=0, keepdim=True)
            sample_event_position = event_index[i]
            # 确保维度能够对齐
            assert len(sample_event_position) == mean_sample_allocate_matrix.size(0)
            # 这里对应的是story model的输出，它本身就是带标签的，所以这里不用担心，这里对应-1是要排除预测loss的影响
            loss_sclaing_matrix[i, 1:sample_event_position[0] - 1] = mean_sample_allocate_matrix[0]
            for j in range(len(sample_event_position) - 1):
                # 这里还是一样的，不能包括开头的<s>的生成，左侧 -1 + 1是为了不包括<before>等special token,右侧减1是为了loss
                loss_sclaing_matrix[i, sample_event_position[j]: sample_event_position[j+1]-1] = mean_sample_allocate_matrix[j+1]
        # 得到的loss映射矩阵不需要求导
        loss_sclaing_matrix.requires_grad = False

        # 接下来的hybrid这些依然是保持不变的
        if args.hybrid == 'True':
            # here we try a hybrid version, you can try or not try
            normalize_allocate_matrix = [sample_allocate_matrix.mean() for sample_allocate_matrix in allocate_matrix]
            normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
            normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
            for i in range(batchsize):
                # 再进行一遍全局的赋值，对batch中的所有内容进行全局的赋值
                loss_sclaing_matrix[i, :] = loss_sclaing_matrix[i, :] * normalize_allocate_matrix[i]
            loss_sclaing_matrix.requires_grad = False

    else:
        # 否则它对应的是word event optimal transport(通过debug)
        normalize_allocate_matrix = [sample_allocate_matrix.mean() for sample_allocate_matrix in allocate_matrix]
        normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
        normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
        # 最后进行统一的赋值归一化
        for i in range(batchsize):
            # 整行进行全体的赋值，这里的所有batch对应的全部都是完整赋值
            loss_sclaing_matrix[i, :] = normalize_allocate_matrix[i]
        loss_sclaing_matrix.requires_grad = False

    return loss_sclaing_matrix


def fine_grained_for_ewot4(args, loss_bak, event_index, independent_reward, batch_sentence_position, batch_transport_matrix,
                        event_optimal_transport, word_optimal_transport):
    """
    loss_bak指的是storyline model在decoder生成的loss，event_index是对应的storyline model在decoder对应的event的index
    independent_reward指的是story model生成的loss
    sentence_index是story model在decoder输入的sentence的切分
    batch_transport_matrix 计算OT时候得到的最优传输矩阵
    event_optimal_transport 进行事件级别OT的标志
    word_optimal_transport 进行word级别OT的标志
    """
    # 它们两个应该只有一个能进行ot计算
    assert not event_optimal_transport & word_optimal_transport
    # 最终进行loss scaling的matrix，没有涉及的部分，都不是那么重要，直接设置为1即可
    batchsize = len(batch_sentence_position)

    # 设定一个对storyline model生成的loss进行缩放的矩阵
    loss_sclaing_matrix = torch.ones_like(loss_bak, dtype=torch.float32)

    # 所有reward loss进行排列
    batch_reward_loss = []

    # 开始根据story decoder生成的loss来计算对应的reward
    if event_optimal_transport and not word_optimal_transport:
        for i in range(batchsize):
            sentence_position = batch_sentence_position[i]
            reward_loss = []
            # 注意这里是计算loss的，所以第一项应该为1，后面-1也是因为减loss,+1是因为要囊括最后一个标点符号，这里我们在计算loss的时候最后一项已经不是标点符号了，所以要去掉最后的的+1
            reward_loss.append(torch.mean(independent_reward[i, 1: sentence_position[0] -1 + 1], dim=0))
            for j in range(len(sentence_position) - 1):
                # 左侧不减去1是因为正好对应下一个词的预测，右侧应该是-1，不能包含special token来当作句子的loss
                reward_loss.append(torch.mean(independent_reward[i, sentence_position[j]: sentence_position[j+1]], dim=0))
            batch_reward_loss.append(torch.stack(reward_loss, dim=0))  # 这个应该缩进到里面

    elif word_optimal_transport and not event_optimal_transport:
        for i in range(batchsize):
            sentence_position = batch_sentence_position[i]
            reward_loss = []
            # 计算batch中每一个相应部分的loss，其实是有可能包括词的loss的
            for j in range(len(sentence_position)):
                # 这里的左侧也要减1，因为对应的是loss的计算，右侧就相当于往后挪一个单位，于是等效是不发生变化
                reward_loss.append(torch.mean(independent_reward[i, sentence_position[j] - 1:sentence_position[j] -1 + 1], dim=0))
            # 把它的loss拼成tensor
            batch_reward_loss.append(torch.stack(reward_loss, dim=0))

    # 用上面算出来的reward准备计算optimal transport的矩阵(通过debug)，计算loss这里没有太大问题
    allocate_matrix = []
    for i in range(batchsize):
        # 确保reward的数量和sentence中得到的数量是能够对得上的
        assert batch_reward_loss[i].size(0) == len(batch_sentence_position[i])
        # 确保它们的维度是能够对齐的
        assert batch_transport_matrix[i].size(1) == batch_reward_loss[i].size(0)
        # 这里是对这边进行了一步放缩的
        allocate_matrix.append(batch_transport_matrix[i].size(0) * torch.matmul(batch_transport_matrix[i], batch_reward_loss[i]))

    # 得到了最终的系数之后就开始对最后的loss进行赋值缩放，这里主要是根据是否进行otrl来进行细致的区分，首先是OTRL的情况
    if event_optimal_transport and not word_optimal_transport:
        for i in range(batchsize):
            mean_sample_allocate_matrix = allocate_matrix[i] / allocate_matrix[i].mean(dim=0, keepdim=True)
            sample_event_position = event_index[i]
            # 确保维度能够对齐
            assert len(sample_event_position) == mean_sample_allocate_matrix.size(0)
            # 这里对应的是story model的输出，它本身就是带标签的，所以这里不用担心，这里对应-1是要排除预测loss的影响
            loss_sclaing_matrix[i, 1:sample_event_position[0] - 1] = mean_sample_allocate_matrix[0]
            for j in range(len(sample_event_position) - 1):
                # 这里还是一样的，不能包括开头的<s>的生成，左侧 -1 + 1是为了不包括<before>等special token,右侧减1是为了loss
                loss_sclaing_matrix[i, sample_event_position[j]: sample_event_position[j+1]-1] = mean_sample_allocate_matrix[j+1]
        # 得到的loss映射矩阵不需要求导
        loss_sclaing_matrix.requires_grad = False

        # 接下来的hybrid这些依然是保持不变的
        if args.hybrid == 'True':
            # here we try a hybrid version, you can try or not try
            normalize_allocate_matrix = [sample_allocate_matrix.mean() for sample_allocate_matrix in allocate_matrix]
            normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
            normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
            for i in range(batchsize):
                # 再进行一遍全局的赋值，对batch中的所有内容进行全局的赋值
                loss_sclaing_matrix[i, :] = loss_sclaing_matrix[i, :] * normalize_allocate_matrix[i]
            loss_sclaing_matrix.requires_grad = False

    else:
        # 否则它对应的是word event optimal transport(通过debug)，那么就只能在batch上进行比较做统一的放缩
        normalize_allocate_matrix = [sample_independent_reward.mean() for sample_independent_reward in independent_reward]
        normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
        normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
        for i in range(batchsize):
            # 再进行一遍全局的赋值，对batch中的所有内容进行全局的赋值
            loss_sclaing_matrix[i, :] = loss_sclaing_matrix[i, :] * normalize_allocate_matrix[i]
        loss_sclaing_matrix.requires_grad = False

    return loss_sclaing_matrix


def fine_grained_for_ewot5(args, loss_bak, event_index, independent_reward, batch_sentence_position, batch_transport_matrix,
                        event_optimal_transport, word_optimal_transport):
    """
    loss_bak指的是storyline model在decoder生成的loss，event_index是对应的storyline model在decoder对应的event的index
    independent_reward指的是story model生成的loss
    sentence_index是story model在decoder输入的sentence的切分
    batch_transport_matrix 计算OT时候得到的最优传输矩阵
    event_optimal_transport 进行事件级别OT的标志
    word_optimal_transport 进行word级别OT的标志
    """
    # 它们两个应该只有一个能进行ot计算
    assert not event_optimal_transport & word_optimal_transport
    # 最终进行loss scaling的matrix，没有涉及的部分，都不是那么重要，直接设置为1即可
    batchsize = len(batch_sentence_position)

    # 设定一个对storyline model生成的loss进行缩放的矩阵
    loss_sclaing_matrix = torch.ones_like(loss_bak, dtype=torch.float32)

    # 所有reward loss进行排列
    batch_reward_loss = []

    # 开始根据story decoder生成的loss来计算对应的reward
    if event_optimal_transport and not word_optimal_transport:
        for i in range(batchsize):
            sentence_position = batch_sentence_position[i]
            reward_loss = []
            # 注意这里是计算loss的，所以第一项应该为1，后面-1也是因为减loss,+1是因为要囊括最后一个标点符号，这里我们在计算loss的时候最后一项已经不是标点符号了，所以要去掉最后的的+1
            reward_loss.append(torch.mean(independent_reward[i, 1: sentence_position[0] -1 + 1], dim=0))
            for j in range(len(sentence_position) - 1):
                # 左侧不减去1是因为正好对应下一个词的预测，右侧应该是-1，不能包含special token来当作句子的loss
                reward_loss.append(torch.mean(independent_reward[i, sentence_position[j]: sentence_position[j+1]], dim=0))
            batch_reward_loss.append(torch.stack(reward_loss, dim=0))  # 这个应该缩进到里面

    elif word_optimal_transport and not event_optimal_transport:
        for i in range(batchsize):
            sentence_position = batch_sentence_position[i]
            reward_loss = []
            # 计算batch中每一个相应部分的loss，其实是有可能包括词的loss的
            for j in range(len(sentence_position)):
                # 这里的左侧也要减1，因为对应的是loss的计算，右侧就相当于往后挪一个单位，于是等效是不发生变化
                reward_loss.append(torch.mean(independent_reward[i, sentence_position[j] - 1:sentence_position[j] -1 + 1], dim=0))
            # 把它的loss拼成tensor
            batch_reward_loss.append(torch.stack(reward_loss, dim=0))

    # 用上面算出来的reward准备计算optimal transport的矩阵(通过debug)，计算loss这里没有太大问题
    allocate_matrix = []
    for i in range(batchsize):
        # 确保reward的数量和sentence中得到的数量是能够对得上的
        assert batch_reward_loss[i].size(0) == len(batch_sentence_position[i])
        # 确保它们的维度是能够对齐的
        assert batch_transport_matrix[i].size(1) == batch_reward_loss[i].size(0)
        # 这里是对这边进行了一步放缩的
        allocate_matrix.append(batch_transport_matrix[i].size(0) * torch.matmul(batch_transport_matrix[i], batch_reward_loss[i]))

    # 得到了最终的系数之后就开始对最后的loss进行赋值缩放，这里主要是根据是否进行otrl来进行细致的区分，首先是OTRL的情况
    if event_optimal_transport and not word_optimal_transport:
        for i in range(batchsize):
            mean_sample_allocate_matrix = allocate_matrix[i] / allocate_matrix[i].mean(dim=0, keepdim=True)
            sample_event_position = event_index[i]
            # 确保维度能够对齐
            assert len(sample_event_position) == mean_sample_allocate_matrix.size(0)
            # 这里对应的是story model的输出，它本身就是带标签的，所以这里不用担心，这里对应-1是要排除预测loss的影响
            loss_sclaing_matrix[i, 1:sample_event_position[0] - 1] = mean_sample_allocate_matrix[0]
            for j in range(len(sample_event_position) - 1):
                # 这里还是一样的，不能包括开头的<s>的生成，左侧 -1 + 1是为了不包括<before>等special token,右侧减1是为了loss
                loss_sclaing_matrix[i, sample_event_position[j]: sample_event_position[j+1]-1] = mean_sample_allocate_matrix[j+1]
        # 得到的loss映射矩阵不需要求导
        loss_sclaing_matrix.requires_grad = False

        # 接下来的hybrid这些依然是保持不变的
        if args.hybrid == 'True':
            # 否则它对应的是word event optimal transport(通过debug)，那么就只能在batch上进行比较做统一的放缩
            normalize_allocate_matrix = [sample_independent_reward.mean() for sample_independent_reward in independent_reward]
            normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
            normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
            for i in range(batchsize):
                # 再进行一遍全局的赋值，对batch中的所有内容进行全局的赋值
                loss_sclaing_matrix[i, :] = loss_sclaing_matrix[i, :] * normalize_allocate_matrix[i]
            loss_sclaing_matrix.requires_grad = False

    else:
        # 否则它对应的是word event optimal transport(通过debug)，那么就只能在batch上进行比较做统一的放缩
        normalize_allocate_matrix = [sample_independent_reward.mean() for sample_independent_reward in independent_reward]
        normalize_allocate_matrix = torch.stack(normalize_allocate_matrix, dim=0)
        normalize_allocate_matrix = normalize_allocate_matrix / normalize_allocate_matrix.mean(dim=0, keepdim=True)
        for i in range(batchsize):
            # 再进行一遍全局的赋值，对batch中的所有内容进行全局的赋值
            loss_sclaing_matrix[i, :] = loss_sclaing_matrix[i, :] * normalize_allocate_matrix[i]
        loss_sclaing_matrix.requires_grad = False

    return loss_sclaing_matrix

def convert_event_index_to_start_end_turple(event_index):
    """对于含有完整temporal relation的故事进一步切分它的事件表达"""
    # 取当前含有几个batch size
    batch_size = len(event_index)
    # 记录这个batch里event的位置
    batch_event_position = []
    for i in range(batch_size):
        # 取出每一个样本对应的下标索引表达
        special_token_position = event_index[i]
        # 当前样本的表达
        story_events_position = []
        # 跳过<s>这个开始的表达标签
        start_position = 1
        for j in range(len(special_token_position)):
            # 这里要获取的是纯粹的事件表达，<temporal prompt>更希望是一个起到时间提示的prompt，这里不去囊括
            end_position = special_token_position[j]
            event_position = (start_position, end_position)
            # 跳过相应prompt的表达，来获取纯粹的事件交互
            start_position = end_position + 1
            story_events_position.append(event_position)
        # 输出最后转换成功的格式
        batch_event_position.append(story_events_position)
    # 也不转换成tensor，这里返回的是一个list(list(turple))的格式，最外层的list表示样本，内层的list表示一个样本里有几个
    # 事件，内层的turple表示每一个事件的起始和结束的位置
    return batch_event_position

def get_event_representation(batch_event_position, last_hidden_states):
    """convert the word representation to event or sentence representation"""
    # 这里要进行区分是因为一个是不希望包含<before>，而另一个包含的句号是需要的
    # 得到相应的batch size
    batch_size = last_hidden_states.shape[0]
    # 得到对应的事件表达，也是用一个list进行存储，具体的原因和前面一样，wp数据集中可能一个故事含有多个事件
    batch_event_representation = []

    for i in range(batch_size):
        # 获取当前样本设置好的event的标号
        sample_event_position = batch_event_position[i]
        sample_event_representation = []
        sample_event_representation.append(torch.mean(
            # 这里应该从2开始，因为前面的</s>和<s>都不能正常进行，这里跳过前两个没问题
            last_hidden_states[i, 2:sample_event_position[0]], dim=0)   # (2, 10), (11, 15), (16,20), (21, 29), (30, 34)
        )
        for j in range(len(sample_event_position)-1):
            # 这里左侧加1是为了跳过<before>这些prompt，它不能够作为事件的表达，右侧不加1是因为它不能包含这些事件的表达
            sample_event_representation.append(torch.mean(
                last_hidden_states[i, sample_event_position[j]+1: sample_event_position[j+1]], dim=0
            ))
        batch_event_representation.append(sample_event_representation)

    return batch_event_representation

def get_sentence_representation_update(batch_sentence_position, last_hidden_states, event_optimal_transport, word_optimal_transport):
    """convert the word representation to event or sentence representation"""
    # 这里要进行区分是因为一个是不希望包含<before>，而另一个包含的句号是需要的
    # 得到相应的batch size
    batch_size = last_hidden_states.shape[0]
    # 得到对应的事件表达，也是用一个list进行存储，具体的原因和前面一样，wp数据集中可能一个故事含有多个事件
    batch_sentence_representation = []

    assert not event_optimal_transport & word_optimal_transport

    # 说明是可以进行event OT的计算的,debug通过
    if event_optimal_transport and not word_optimal_transport:

        for i in range(batch_size):
            # 获取当前样本设置好的event的标号
            sample_sentence_position = batch_sentence_position[i]
            sample_sentence_representation = []
            sample_sentence_representation.append(torch.mean(   # (2, 11), (11, 20) (20, 30), (30, 41), (41, 53)
                last_hidden_states[i, 2:sample_sentence_position[0] + 1], dim=0)
            )
            # 这里减去1是因为上面已经加了一项
            for j in range(len(sample_sentence_position)-1):
                # 这里左侧加1是为了跳过上一个句子的末尾，跳过句子的末尾没问题，但是右侧不能加1，不应该包括这个special prompt
                sample_sentence_representation.append(torch.mean(
                    last_hidden_states[i, sample_sentence_position[j]+1: sample_sentence_position[j+1] + 1], dim=0))
            batch_sentence_representation.append(sample_sentence_representation)

        return batch_sentence_representation, batch_sentence_position

    # 这一块通过检验，如果是普通的则和下面是一样的，跳过开头，直到最后的special token为止
    elif word_optimal_transport and not event_optimal_transport:

        new_batch_sentence_position = [[] for _ in range(batch_size)]
        for i in range(batch_size):
            sample_sentence_representation = []
            # 同样是开始要加入第一项
            sample_sentence_representation.append(torch.mean(
                last_hidden_states[i, 2:3, :], dim=0
            ))
            # 记录了每一个token的起始位置
            new_batch_sentence_position[i].append(2)
            # 这里应该减去2是因为我本身就跳过了开头的</s>和<s>，所以总的要减去2的，前面还加载了一个，所以这里应该是-3.而这里output_ids_s对应的是最后一个句号的索引，实际的长度是要比索引长一位的，所以要+1，因此这里就变成了-1
            # 这里是涵盖了最后一个special token的
            for j in range(batch_sentence_position[i][-1]-3+1):
                sample_sentence_representation.append(torch.mean(
                    last_hidden_states[i, j+3:j+4, :], dim=0
                ))
                new_batch_sentence_position[i].append(j+3)
            batch_sentence_representation.append(sample_sentence_representation)

        return batch_sentence_representation, new_batch_sentence_position


def get_sentence_representation(batch_sentence_position, last_hidden_states):
    """convert the word representation to event or sentence representation"""
    # 这里要进行区分是因为一个是不希望包含<before>，而另一个包含的句号是需要的
    # 得到相应的batch size
    batch_size = last_hidden_states.shape[0]
    # 得到对应的事件表达，也是用一个list进行存储，具体的原因和前面一样，wp数据集中可能一个故事含有多个事件
    batch_sentence_representation = []

    for i in range(batch_size):
        # 获取当前样本设置好的event的标号
        sample_sentence_position = batch_sentence_position[i]
        sample_sentence_representation = []
        sample_sentence_representation.append(torch.mean(   # (2, 11), (11, 20) (20, 30), (30, 41), (41, 53)  # 这里是decoder同样要跳过开头，没什么问题
            last_hidden_states[i, 2:sample_sentence_position[0] + 1], dim=0)
        )
        # 这里减去1是因为上面已经加了一项
        for j in range(len(sample_sentence_position)-1):
            # 这里左侧加1是为了跳过上一个句子的末尾，跳过句子的末尾没问题，但是右侧不能加1，不应该包括这个special prompt
            sample_sentence_representation.append(torch.mean(
                last_hidden_states[i, sample_sentence_position[j]+1: sample_sentence_position[j+1] + 1], dim=0))
        batch_sentence_representation.append(sample_sentence_representation)

    return batch_sentence_representation, batch_sentence_position

def gaussian_cost_matrix_torch(x, y, gamma):
    """采用不一样的高斯核函数来计算它们之间的相似度"""
    x = torch.stack(x, dim=0)
    y = torch.stack(y, dim=0)
    norm_x = x.div(torch.norm(x, p=2, dim=1, keepdim=True) + 1e-12)
    norm_y = y.div(torch.norm(y, p=2, dim=1, keepdim=True) + 1e-12)
    norm_x_square = torch.square(norm_x).sum(dim=1, keepdim=True)
    norm_y_square = torch.square(norm_y).sum(dim=1, keepdim=True).reshape(1, -1)
    norm_xy = torch.matmul(norm_x, torch.transpose(norm_y, 0, 1))
    xy_distance = norm_x_square + norm_y_square - 2 * norm_xy
    gaussian_distance = 1 - torch.exp(-xy_distance / (2 * gamma**2))
    # 返回了一个距离的matrix，本质上是一个cost_matrix
    return gaussian_distance

def transport_matrix_torch(cost_matrix, n, m, device, beta=0.1, iteration=5):
    """根据cost matrix迭代得到transport matrix"""
    # 初始化对应的sigma矩阵
    sigma = torch.ones(int(m), 1).to(device) / float(m)
    # 初始化对应的Transport matrix矩阵
    T = torch.ones(n, m).to(device)
    # 初始化A矩阵
    A = torch.exp(-cost_matrix/beta).float().to(device)
    for t in range(iteration):
        #  通过迭代运算得到最后的T矩阵
        Q = A * T
        # 这里内层的K要迭代多少次需要自己决定
        for k in range(1):
            delta = 1 / (n * torch.matmul(Q, sigma))
            a = torch.matmul(torch.transpose(Q, 0, 1), delta)
            sigma = 1 / (float(m) * a)
        # 通过广播的机制，让左边实现对行的放缩，而右边则对应的是对列的放缩
        T = delta * Q * sigma.transpose(0, 1)    # 它的整体其实是缩放了n对的倍数分之一
    return T

def batch_trace(input_matrix, device):
    """求出batch矩阵的迹"""
    batch_size = input_matrix.shape[0]
    group_size = input_matrix.shape[1]
    mask_matrix = torch.eye(group_size).to(device).unsqueeze(0).repeat(batch_size, 1, 1)
    mask_input_matrix = mask_matrix * input_matrix
    # 返回是一个loss，维度是(batchsize, 1)
    return torch.sum(torch.sum(mask_input_matrix, -1), -1).unsqueeze(1)

def ipot_distance_loss(x, y, device, beta=0.1, gamma=1, iteration=5):
    """
    这里的x和y都是一个list(list)数据结构，这是需要注意的地方
    """
    # 要求它们的batch size大小是一致的
    assert len(x) == len(y)
    batch_size = len(x)
    batch_transport_matrix = []
    batch_ot_loss = []
    for i in range(batch_size):
        n = len(x[i])
        m = len(y[i])
        cost_matrix = gaussian_cost_matrix_torch(x[i], y[i], gamma)
        transport_matrix = transport_matrix_torch(cost_matrix, n, m, device,
                                                  beta=beta, iteration=iteration)
        temp = torch.matmul(torch.transpose(cost_matrix, 0, 1), transport_matrix)
        ot_loss = torch.trace(temp)
        batch_transport_matrix.append(transport_matrix.clone().detach())
        batch_ot_loss.append(ot_loss)
    ot_loss = torch.stack(batch_ot_loss, dim=0)  # 这里的batch_transport_matrix是在cuda上的
    return ot_loss, batch_transport_matrix

def convert_sentence_index_to_start_end_turple(sentence_index, event_optimal_transport, word_optimal_transport):
    """将encoded_all_stories中算出来的scalar index转换成tuple的形式进行存储，以方便后续的使用"""
    batch_size = len(sentence_index)
    batch_sentence_turple_index = []
    if event_optimal_transport and not word_optimal_transport:
        for i in range(batch_size):
            sentence_tuple_index = []
            sentence_tuple_start = 1  # 最开始的<s>依然不算
            for j in range(len(sentence_index[i])):
                # 尾巴+1是为了囊括索引的结束位置，也就是标点符号的对应位置
                sentence_tuple_end = sentence_index[i][j] + 1
                sentence_tuple_index.append((sentence_tuple_start, sentence_tuple_end))
                # 最后再交替一步它的位置即可
                sentence_tuple_start = sentence_tuple_end
            batch_sentence_turple_index.append(sentence_tuple_index)
        return batch_sentence_turple_index

    elif not event_optimal_transport and word_optimal_transport:
        # 如果进行的是word optimal tranport的计算，要另外注意"<s>i love you!</s>"
        for i in range(batch_size):
            sentence_tuple_index = []
            sentence_tuple_start = 1    # 同理最开始的<s>是不计入计算的
            # 按照次序一位一位的进行处理
            for j in range(sentence_index[i][-1]):   # 这里恰好选取最后一位是合理的，不包含开头的<s>和最后的</s>
                # 但是包含了所有的标点符号
                sentence_tuple_end = sentence_tuple_start + 1
                sentence_tuple_index.append((sentence_tuple_start, sentence_tuple_end))
                sentence_tuple_start = sentence_tuple_end
            batch_sentence_turple_index.append(sentence_tuple_index)
        return batch_sentence_turple_index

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
    parser.add_argument('--alpha',
                        type=float,
                        default=1,
                        help='the coefficiency for the storyline ot loss')
    parser.add_argument('--beta',
                        type=float,
                        default=0.1,
                        help='the coefficiency for the story ot loss')
    parser.add_argument('--gamma',
                        type=float,
                        default=1,
                        help='the coefficiency for the similarity')
    parser.add_argument('--iteration',
                        type=int,
                        default=5,
                        help='the count of ot iteration')
    parser.add_argument('--limited',
                        type=str,
                        default='False',
                        help="whether performing rl in a limited manner")
    parser.add_argument('--hybrid',
                        type=str,
                        default='False',
                        help="whether performing rl in a hybrid manner")
    parser.add_argument('--toe_flag',
                        type=str,
                        default='False',
                        help="whether performing temporal of experts during the training process")
    parser.add_argument('--limited_ratio',
                        type=float,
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

    log_info("device: {} n_gpu: {}, distributed training: {}, 16-bits training: {}".format(
        device, n_gpu, bool(local_rank != -1), args.fp16))

    # 是否需要optimal transport reward的reinforcement learning
    if 'otrl' in args.output_dir:
        log_info("ot configuration | alpha : {} | beta : {} | gama : {} | iteration : {}".format(
            args.alpha, args.beta, args.gamma, args.iteration))
    
    # 是否需要进行梯度累积
    if args.gradient_accumulation_steps < 1:
        raise ValueError("Invalid gradient_accumulation_steps parameter: {}, should be >= 1".format(
            args.gradient_accumulation_steps))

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

    if not args.do_train and not args.do_eval:
        raise ValueError("At least one of `do_train` or `do_eval` must be True.")

    if os.path.exists(args.output_dir) and os.listdir(args.output_dir) and args.do_train and not args.load_model:
        raise ValueError("Output directory ({}) already exists and is not empty.".format(args.output_dir))

    os.makedirs(args.output_dir, exist_ok=True)

    task_name = args.task_name.lower()
    log_info("current task is " + str(task_name))

    # 启用optimal transport reward的时候第几个epoch启动强化学习的计算
    if args.limited == 'True':
        log_info("if it is running RL, then it is in a limited situation.")

    # 启用optimal transport reward的时候是否进行event-level的和batch-level的混合
    if args.hybrid == 'True':
        log_info("if it is running RL, then it is in a hybrid situation.")

    # 构建分词器
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # 加入special token
    if no_struct:
        num_added_toks = tokenizer.add_tokens(['<eoe>'])
    else:
        # 保证顺序一致
        num_added_toks = tokenizer.add_tokens(['<eoe>', '<before>', '<after>', '<vague>'])

    log_info('We have added %s tokens' % num_added_toks)

    # mixture of experts的参数配置
    if args.toe_flag == 'True':
        args.moe_encoder = True
        args.moe_decoder = True
        args.output_moe_states = True
        args.return_moe_loss = True
        args.topk = 2   # 这里得改成对应的2
        args.load_balance_loss_factor = 4e-3   # (1e-3, 1e-3), (1e-3, 5e-4) (1e-3, 1e-4), (1e-2, 1e-3), (1e-2, 5e-4) (1e-2, 1e-4)  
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
            # story model的mixture of experts是完全不使用的，走的是下面的bart-large模型
            story_model = MoE_Bart_large(config, story_args)
    else:
        # 否则加载的是普通的模型
        model = BartForConditionalGeneration.from_pretrained(args.model)
        story_model = BartForConditionalGeneration.from_pretrained(args.model)

    # 在model的token vocabulary中添加token以后修改vocabulary的大小，这里已经继承过了，不用管
    model.resize_token_embeddings(len(tokenizer))
    story_model.resize_token_embeddings(len(tokenizer))

    # 是否使用预训练好的语言模型，用的自己那套框架训练的
    if args.load_model:
        log_info(args.load_model)
        # 取出ckpt
        model_state_dict = torch.load(args.load_model, map_location=device)
        if 'model' in model_state_dict.keys():
            model_state_dict = model_state_dict['model']
        model.load_state_dict(model_state_dict)
        log_info("the pretrained storyline model has been loaded")
        del model_state_dict

    # 模型放到GPU上
    model.to(device)
    story_model.to(device)

    # 进行单机多卡调试
    if local_rank == -1 or args.no_cuda:
        pass
    else:
        ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        ddp_story_model = DDP(story_model, device_ids=[local_rank], output_device=local_rank)

    # 这里开始分不同的情况处理不同的数据集
    if args.do_train:
        # 这里的数据集需要分两种情况，第一种是BP的，另一种就是OTRL的，BP完全不需要index，后续的OTRL以及temporal of experts是需要index的
        train_features = None

        # 数据的处理形式全部保持一致，只不过具体不同的模型可以有不同的调用方式
        if os.path.isfile(os.path.join(args.data_dir, "toe/roc_train_data.pickle")) and 'wp' not in args.file_suffix:
            data_to_pickle = pickle.load(open(os.path.join(args.data_dir, "toe/roc_train_data.pickle"), "rb"))
            train_data = data_to_pickle['train_data']
            all_story_inputs = data_to_pickle['story_input']
            all_input_ids_index = data_to_pickle['all_input_ids_index']
            all_output_ids_index = data_to_pickle['all_output_ids_index']
            all_output_ids_s_index = data_to_pickle['all_output_ids_s_index']
            log_info("download the dataset from % s!" % os.path.join(args.data_dir, "toe/roc_train_data.pickle"))

        elif os.path.isfile(os.path.join(args.data_dir, "toe/wp_train_data.pickle")) and 'wp' in args.file_suffix:
            data_to_pickle = pickle.load(open(os.path.join(args.data_dir, "toe/wp_train_data.pickle"), "rb"))
            train_data = data_to_pickle['train_data']
            all_story_inputs = data_to_pickle['story_input']
            all_input_ids_index = data_to_pickle['all_input_ids_index']
            all_output_ids_index = data_to_pickle['all_output_ids_index']
            all_output_ids_s_index = data_to_pickle['all_output_ids_s_index']
            log_info("download the dataset from %s!" % os.path.join(args.data_dir, "toe/wp_train_data.pickle"))

        else:
            log_info("create the dataset from the scratch!")
            # 如果都没有对应内容则开始自己生成对应的数据集内容，这里生成的要复杂一些，要改对应的文件内容
            with open("%s%s" % (args.data_dir, args.file_suffix.format('train'))) as infile:
                train_data = json.load(infile)

            # 为了加快调试的速度设定的
            if args.sub_sample > 0:
                random.Random(args.seed).shuffle(train_data)
                train_data = train_data[:args.sub_sample]

            # 这里要注意，用的都是新数据集，无论用不用Toe，它生成数据集的数据格式都是一样的
            # 这里我们统一按最复杂的数据格式处理，只不过根据不同的模型自行选择要用的数据即可
            if 'wp' in args.file_suffix:
                # 这里要写一个可以直接加载特征的，不然慢慢处理太费劲
                train_features = convert_to_wp_features_toe(train_data, input_event_num=args.input_event_num,
                                                             is_eval=True, use_story_input=use_story_input)
            else:
                # 构建训练集的特征，返回的是一个list(dict)对象,dict中的每一项对应的都是一个sample的若干必备属性
                train_features = convert_to_roc_features_toe_update(train_data, input_event_num=args.input_event_num,
                                                              is_eval=True, use_story_input=use_story_input)

            """stop here，这里除了storyline，要对每一项特征的index分别进行抽取再编码，后续不同的模型根据不同的任务来自行选用"""

            # 这里已经在预备每一个storyline对应的<before>, <after>等标签
            all_inputs = select_field(train_features, 'inputs')
            encoded_inputs, all_input_ids_index = convert_mask_event_labels_to_features_index(all_inputs, tokenizer)

            # 抽取出其中的部分，返回的都是一个list(list)的对象，后面的依此类推，注意这里的attention mask遮挡的是pad的位置
            all_input_ids = encoded_inputs['input_ids']
            all_input_mask = encoded_inputs['attention_mask']

            # 对应的故事线的ground truth，故事线的ground truth这里就需要一点改正，它输出的是列表，列表中的每一项都是一个groundtruth event + temporal prompt
            all_labels = select_field(train_features, 'labels')
            # 得到了相应的labels和all_output_ids_index，后者返回的数据格式都是list(list)，用list存放是因为wp数据集中每一个样本事件的
            # 个数可能是不同的
            encoded_outputs, all_output_ids_index = convert_event_labels_to_features_index(all_labels, tokenizer)
            # 取出对应的labels
            all_output_ids = encoded_outputs['input_ids']
            all_output_mask = encoded_outputs['attention_mask']

            # 对每一段故事中分开的每一个句子进行编码，同样all_output_ids_s_index返回的是一个list(list)结构，不用tensor是因为wp数据集每个样本的groundtruth的句子个数不同
            all_split_story = select_field(train_features, 'split_story')
            encoded_outputs_stories, all_output_ids_s_index = encode_split_stories_to_features(all_split_story,
                                                                                               tokenizer)
            # 也是取出input_ids和attention mask
            all_output_ids_stories = encoded_outputs_stories['input_ids']
            all_output_mask_stories = encoded_outputs_stories['attention_mask']

            # 这里其实并没有用到stories的部分
            if use_story_input:
                # 将story_input取出来
                all_story_inputs = select_field(train_features, 'story_input')

            # 用于标记组成当前batch的是哪些样本的标号
            all_key_indices = torch.tensor(list(range(len(all_labels))), dtype=torch.long)

            # all_stories_index表明了一个故事中中应该有几句话，和roc数据集基本上是一样的
            log_info("input_id_size: {}, input_mask_size: {},"
                        "instance_key_size: {}, output_id_size: {}, output_mask_size: {}, "
                        "output_id_s_size: {}, output_mask_s_size: {}".format(
                all_input_ids.size(), all_input_mask.size(), all_key_indices.size(),
                all_output_ids.size(), all_output_mask.size(),
                all_output_ids_stories.size(), all_output_mask_stories.size()))

            # 构成训练集，两个index就不包装进去了，这个tensordataset和两个index可以存储一下
            train_data = TensorDataset(all_input_ids, all_input_mask, all_key_indices,
                                       all_output_ids, all_output_mask, all_output_ids_stories,
                                       all_output_mask_stories)

            # 这里加多一项对encoder输出的处理
            data_to_pickle = {'train_data': train_data,
                              'story_input': all_story_inputs if use_story_input else None,
                              "all_input_ids_index": all_input_ids_index,
                              'all_output_ids_index': all_output_ids_index,
                              'all_output_ids_s_index': all_output_ids_s_index}

            # 这里同样存类似类似的数据集，它已经确定是otrl，所以这里存到otrl即可
            if 'wp' not in args.file_suffix:
                with open(os.path.join(args.data_dir, 'toe/roc_train_data.pickle'), 'wb') as file:
                    pickle.dump(data_to_pickle, file)
            else:
                with open(os.path.join(args.data_dir, 'toe/wp_train_data.pickle'), 'wb') as file:
                    pickle.dump(data_to_pickle, file)

        if args.toe_flag == 'True':
            """
            这里要专门做一个函数把对应的索引标记都给提取出来，这里需要专门提取出对应的loss，copy成另一份就好，不要影响其他的input_index的计算，主要是moe需要知道这里的special token好分配给对应的experts
            """
            # moe_encoder需要根据special token把每一个事件分配给对应的experts
            moe_all_input_ids_index = convert_to_toe_index(train_data, copy.deepcopy(all_input_ids_index), flag='encoder_input_id')   
            # moe_decoder需要根据special token把每一个事件分配给对应的experts
            moe_all_output_ids_index = convert_to_toe_index(train_data, copy.deepcopy(all_output_ids_index), flag='decoder_output_id')

        # 总共需要更新的步数
        if local_rank != -1:
            num_train_steps = int(len(train_data) * args.num_train_epochs / args.train_batch_size / args.gradient_accumulation_steps / torch.distributed.get_world_size())
        else:
            num_train_steps = int(
                len(train_data) * args.num_train_epochs / args.train_batch_size / args.gradient_accumulation_steps)

        # free memory
        if train_features is not None:
            del train_features

        if local_rank == -1:   # 是否分布式决策sampler的规则
            train_sampler = RandomSampler(train_data)
        else:
            train_sampler = DistributedSampler(train_data)

        train_dataloader = DataLoader(train_data, sampler=train_sampler, batch_size=args.train_batch_size)
        if local_rank == -1:
            model.train()
            story_model.train()
        else:
            ddp_model.train()
            ddp_story_model.train()

        # 根据是否分布式采用的模型保存策略
        model_to_save = model.module if hasattr(model, 'module') else model  # Only save the model it-self
        output_model_file = os.path.join(args.output_dir, "pytorch_model.bin")
        model_to_save_s = model.module if hasattr(story_model, 'module') else story_model
        output_model_file_s = os.path.join(args.output_dir, "pytorch_model_s.bin")
        output_perf_file = os.path.join(args.output_dir, "dev_perf.txt")

        # 将两个模型的数据拼在一起,这里额外的加入event model的参数用于进行模型的训练
        param_optimizer = list(model.named_parameters()) + list(story_model.named_parameters())

        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},    # 跑large模型的时候上面都设置成0.01即可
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

            # 跑large模型时回到下面这个
            optimizer = BertAdam(
                optimizer_grouped_parameters,
                lr=args.learning_rate,
                warmup=args.warmup_proportion,
                t_total=t_total
            )


        # 分布式训练要采用的操作
        # if n_gpu > 1:
        #     model = torch.nn.DataParallel(model)

        """
        # 检查DDP的数据分发是否完整
        first_batch = next(iter(train_dataloader))[0].cpu().numpy()
        batch_hash = hash(first_batch.tobytes())
        
        # 跨进程同步哈希值
        hash_tensor = torch.tensor([batch_hash], dtype=torch.int64).cuda()
        gathered_hash = [torch.zeros_like(hash_tensor) for _ in range(world_size)]
        torch.distributed.all_gather(gathered_hash, hash_tensor)
        
        if local_rank == 0:
            unique_hashes = len(set([h.item() for h in gathered_hash]))
            assert unique_hashes == world_size, "数据存在重复"
            print(f"数据分发验证通过，{world_size}个进程获得唯一数据")
        """

        # 记录的是真正执行梯度更新的step
        global_step = 0
        best_eval_perplexity = float('inf')
        for epoch in trange(int(args.num_train_epochs), desc="Epoch"):
            if local_rank != -1:
                train_sampler.set_epoch(epoch)
            # 每一个batch中训练的loss
            if args.toe_flag == 'True':
                tr_storyline_load_balance_loss, tr_storyline_router_z_loss = 0.0, 0.0

            tr_loss = 0.0
            # 当前已经迭代了多少样本，以及迭代了多少个batch，这个是真实记录的，和accumulation step无关
            nb_tr_examples, nb_tr_steps = 0, 0
            event_count = torch.tensor(0, dtype=torch.int64).to(device)  # 判断几个样本用到了otrl
            for step, batch in enumerate(tqdm(train_dataloader, desc="Iteration")):
                batch = tuple(t.to(device) for t in batch)
                # 取出一个batch的内容
                input_ids, input_masks, instance_indices, output_ids, output_masks, \
                output_ids_s, output_masks_s = batch

                # 如果有toe的话，所有的index都要抽出
                if args.toe_flag == 'True':
                    # 需要进行temporal of experts的时候就需要进行这一项，那所有的index都必须要准备的清清楚楚
                    moe_input_index = [moe_all_input_ids_index[index] for index in instance_indices]
                    moe_output_index = [moe_all_output_ids_index[index] for index in instance_indices]

                # 如果有otrl，则基本的两项index需要抽出
                if 'otrl' in args.output_dir:

                    output_index = [all_output_ids_index[index] for index in instance_indices]
                    output_ids_s_index = [all_output_ids_s_index[index] for index in instance_indices]

                if 't5' in args.model:
                    loss, _, _, _ = model(input_ids, attention_mask=input_masks,
                                      labels=output_ids, decoder_attention_mask=output_masks)
                    loss_s = 0.0
                else:
                    # 对BART模型而言，当decoder的输入不包含labels的时候，模型默认将encoder端的输入向右移动一个位置作为decoder的输入
                    decoder_output_ids = shift_tokens_right(output_ids, tokenizer.pad_token_id)
                    # 在编码端输入带mask的不完整的故事线，在解码器采用auto-regressive的方式逐步生成真实的故事线模型，本质上还是为了符合BART模型的去噪预训练

                    # 根据是否进行toe来决定输出是否要prompt index，input index和output index对应着List(List)，左侧对应的是encoder的prompt，右侧对应的是decoder的prompt
                    # 这里就是正常进行判断需要调用哪一个模型来进行生成
                    if args.toe_flag == 'True':
                        if local_rank != -1:
                            # 左侧第一步这个并不会很复杂，如果是toe的模型的话，那就需要给对应的index，这里的forward少了一项对于return loss的输入
                            output = ddp_model(input_ids=input_ids, prompt_index=[moe_input_index, moe_output_index], attention_mask=input_masks,
                                                decoder_input_ids=decoder_output_ids, output_hidden_states=True,
                                                output_moe_states=args.output_moe_states, return_moe_loss=args.return_moe_loss)
                        else:
                            # 左侧第一步这个并不会很复杂，如果是toe的模型的话，那就需要给对应的index，这里的forward少了一项对于return loss的输入
                            output = model(input_ids=input_ids, prompt_index=[moe_input_index, moe_output_index], attention_mask=input_masks,
                                                decoder_input_ids=decoder_output_ids, output_hidden_states=True,
                                                output_moe_states=args.output_moe_states, return_moe_loss=args.return_moe_loss)

                    # 不需要则一切保持正常
                    else:
                        if local_rank != -1:
                            output = ddp_model(input_ids, attention_mask=input_masks, decoder_input_ids=decoder_output_ids, output_hidden_states=True)
                        else:
                            output = model(input_ids, attention_mask=input_masks, decoder_input_ids=decoder_output_ids, output_hidden_states=True)

                    # 如果进行的是event-level的强化学习则要在这里就收集event representation
                            
                    """
                    if 'otrl' in args.output_dir:
                        event_representation = get_event_representation(output_index, output['decoder_hidden_states'][-1])
                    """
                         
                    # 算正常的loss，如果有toe的话，需要在这里额外的计算toe的loss
                    if args.toe_flag == 'True' and args.return_moe_loss:
                        # 如果有的话这里要额外的取出moe的Loss进行计算，但是要观测一下它们的系数避免掩盖了主体的MLM的Loss
                        toe_region_loss, toe_load_balance_loss, toe_router_z_loss = output.moe_loss
                        

                        # 这里的region loss指的是不同的区域，其实全部相加也是可以的，但是不想给太高的权重，取平均就可以了
                        if toe_region_loss:
                            region_loss = torch.mean(toe_region_loss)
                        # 对不同批次的数据首先进行取平均，然后对不同的moe加到一起
                        load_balance_loss = torch.sum(torch.mean(toe_load_balance_loss, dim=0))
                        # 对不同区域的数据首先进行取平均，然后对不同的Moe加到一起
                        router_z_loss = torch.sum(torch.mean(toe_router_z_loss, dim=0))
                        
                        if toe_region_loss:
                            moe_loss = args.region_loss_factor * region_loss + args.load_balance_loss_factor * load_balance_loss + \
                                args.router_z_loss_factor * router_z_loss
                        else:
                            moe_loss = args.load_balance_loss_factor * load_balance_loss + args.router_z_loss_factor * router_z_loss

                    # 取出算的logits值
                    lm_logits = output.logits
                    # 定义交叉熵损失函数，注意这里在后面就没有去计算一系列的padding loss了
                    ce_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id, reduction='none')
                    # 输出对应的交叉熵损失函数，当ground truth的id为pad时候，这一项的loss是不计算的，这一点是尤其需要注意的，它和非rl
                    # 的计算方式不同，并且根据其是否占用pad的位置算loss，其结果也不同
                    loss = ce_loss_fct(lm_logits.view(-1, lm_logits.shape[-1]), output_ids.view(-1))
                    loss = loss.view(output_ids.size(0), -1)
                    # 这里同样是根据是否toe的区分，判断是否进行toe的标记，以便于在输入Toe的标记，在解码的过程中时刻变换对应的内容来决策对应的标签，这里是版本2
                    if args.toe_flag == 'True':
                        # 关键是用它做generate的生成时要慢慢对storyline进行处理，后者由于是要生成的，就不能再用固定的index了，需要进行自主生成
                        # 这时候它已经默认的story.generate是False的，这里在生成的过程中，要看一下generate的函数，这里第二个prompt_index只能输入None

                        if local_rank != -1: 
                            ddp_model.eval()
                        else:
                            model.eval()
                        
                        storylines = model.generate(input_ids=input_ids, prompt_index=moe_input_index,
                                                    attention_mask=input_masks, max_length=args.gen_storyline_len,
                                                    num_beams=args.num_beams, toe_flag=args.toe_flag)
                        if local_rank != -1:
                            ddp_model.train()
                        else:
                            model.train()

                    else:
                        
                        if local_rank != -1: 
                            ddp_model.eval()
                        else:
                            model.eval()

                        storylines = model.generate(input_ids, attention_mask=input_masks,
                                                    max_length=args.gen_storyline_len, num_beams=args.num_beams)
                        
                        if local_rank != -1:
                            ddp_model.train()
                        else:
                            model.train()

                    # 判断有多大的比例采用ground truth的storyline,或者是直接就使用生成的storyline
                    # 设定P的频次，确保在训练过半时能够降到全部用生成的story来完成最后的故事
                    p = args.mu / (args.mu + np.exp(global_step / args.mu)) if args.mu != 0 else 0.0

                    # 采用story input，相当于是把第一个groundtruth告诉你了, make storyline这里也改写一下，直接变成把生成的第一个sentence给挖掉
                    if use_story_input:

                        # storylines = make_new_story_input(storylines[:, 2:], output_ids, tokenizer, all_story_inputs,
                        #                                     instance_indices, thresh=p)

                        storylines = make_new_story_input_update(storylines[:, 2:], output_ids, tokenizer, all_story_inputs,
                                                            instance_indices, thresh=p)
                    
                        # storylines = make_new_story_input_nullify(storylines)
                    
                    else:
                        storylines = storylines[:, 1:]  # 由于要作为encoder的输入，把最开头的</s>消去了

                    storyline_masks = torch.where(storylines == 1, 0, 1)
                    # 第二个部分右边移动一个位置，作为输出的训练目标
                    decoder_output_ids_s = shift_tokens_right(output_ids_s, tokenizer.pad_token_id)

                    # 同样经过第二个模型的时候要根据是否是toe_flag来判断是否输送对应的标签
                    if args.toe_flag == 'True' and story_model.args.moe_encoder:
                        # 这里少了一项return loss的输入，第二个是直接用完整的decode完成的
                        if args.local_rank != -1:
                            output = ddp_story_model(input_ids=storylines, prompt_index=(None, None),
                                                attention_mask=storyline_masks,
                                                decoder_input_ids=decoder_output_ids_s, output_hidden_states=True,
                                                output_moe_states=args.output_moe_states,
                                                return_moe_loss=args.return_moe_loss)
                        else:
                            output = story_model(input_ids=storylines, prompt_index=(None, None),
                                                attention_mask=storyline_masks,
                                                decoder_input_ids=decoder_output_ids_s, output_hidden_states=True,
                                                output_moe_states=args.output_moe_states,
                                                return_moe_loss=args.return_moe_loss)
                    else:
                        if args.local_rank != -1:
                            output = ddp_story_model(storylines, attention_mask=storyline_masks,
                                                decoder_input_ids=decoder_output_ids_s, output_hidden_states=True)
                        else:
                            output = story_model(storylines, attention_mask=storyline_masks,
                                                decoder_input_ids=decoder_output_ids_s, output_hidden_states=True)

                    # log_info("limited ratio: {} | limited steps:".format(args.limited_ratio * t_total))
                
                    # 是否进行optimal transport的强化学习
                    if 'otrl' in args.output_dir:
                        # 这里不论是不是dynamic，都需要找sentence的representation，只不过如果有limited的限制要先跳过
                        if args.limited == 'True' and global_step < args.limited_ratio * t_total:
                            pass
                        else:                            
                            # 如果是要在story model的encoder取出表示进行optimal transport，那么就需要在这里改变获得sentence representation的方式
                            event_representation, event_optimal_transport, word_optimal_transport = get_event_representation_from_generated_storyline(
                                                                                      storylines, 
                                                                                      output_index,
                                                                                      output['encoder_last_hidden_state']) 
                            
                            
                            # 获得对应的sentence representation，准备进行ot的计算
                            # 如果是对story model的encoder抽取动态的encoder则应该用这个
                            
                            sentence_representation, batch_sentence_position = get_sentence_representation_update(
                                output_ids_s_index,
                                output['decoder_hidden_states'][-1],
                                event_optimal_transport,
                                word_optimal_transport)
                            
                            """
                            # 如果只限定了对事件的OT方案则应该用下面这个
                            sentence_representation, batch_sentence_position = get_sentence_representation(
                                output_ids_s_index,
                                output['decoder_hidden_states'][-1])
                            """
                            
                            # 只要选择了强化学习，并且不是在limited的阶段，就要进行相应的reward反馈机制
                            cross_ot_loss, batch_transport_matrix = ipot_distance_loss(
                                event_representation, sentence_representation, device,
                                beta=args.beta, gamma=args.gamma, iteration=args.iteration)
                            cross_ot_loss = torch.mean(cross_ot_loss)
                    
                    # 获得真实输出的逻辑值
                    lm_logits_s = output.logits
                    # 计算真实输出与GROUND TRUTH的交叉熵函数
                    loss_s = ce_loss_fct(lm_logits_s.view(-1, lm_logits_s.shape[-1]), output_ids_s.view(-1))
                    loss_s = loss_s.view(output_ids_s.size(0), -1)


                    # 这里只要是otrl存在，也就是默认采用强化学习，并且不在limited和epoch的受限范围内，代表要进行强化学习
                    if 'otrl' in args.output_dir:

                        if args.limited == 'True' and global_step < args.limited_ratio * t_total:
                            cnter_loss_s = (output_ids_s != 1).sum(dim=1)
                            loss_s = loss_s.sum() / sum(cnter_loss_s)

                            cnter_loss = (output_ids != 1).sum(dim=1)
                            loss = loss.sum() / sum(cnter_loss)
                        else:
                            # 设计强化学习的reward
                            reward = loss_s.clone().detach()
                            loss_bak = loss.clone().detach()
                            # 排除每一个batch中句子长度的影响计算相应的loss

                            cnter_loss_s = (output_ids_s != 1).sum(dim=1)

                            # 计算生成的story的loss
                            loss_s = loss_s.sum() / sum(cnter_loss_s)

                            cnter_loss = (output_ids != 1).sum(dim=1)

                            
                            # 这里就需要斟酌是用word optimal transpoert还是event optial transport
                            """
                            loss_scaling_matrix = fine_grained_for_ot(args, loss_bak, output_index, reward,
                                                                      batch_sentence_position, batch_transport_matrix)
                            """
                            
                            
                            # 如果是用story model的encoder进行optimal transport，那么这里就要变化一下求ot矩阵的策略
                            loss_scaling_matrix = fine_grained_for_ewot3(args, loss_bak, output_index, reward,
                                                                      batch_sentence_position, batch_transport_matrix,
                                                                      event_optimal_transport, word_optimal_transport)
                            
                    
                            if event_optimal_transport and not word_optimal_transport:
                                event_count = event_count + len(batch_sentence_position)
                            
                            
                            # 对loss进行句子级别上的缩放，同理进行缩放
                            loss = loss * loss_scaling_matrix
                            loss = loss.sum() / sum(cnter_loss)
                            
                    else:

                        cnter_loss_s = (output_ids_s != 1).sum(dim=1)
                        loss_s = loss_s.sum() / sum(cnter_loss_s)

                       
                        cnter_loss = (output_ids != 1).sum(dim=1)
                        loss = loss.sum() / sum(cnter_loss)

                """
                这一部分对ddp来说也是不需要的
                if n_gpu > 1:
                    loss = loss.mean()  # mean() to average on multi-gpu.
                    loss_s = loss_s.mean()
                    if args.toe_flag and args.return_moe_loss:
                        moe_loss = moe_loss.mean()
                    if 'otrl' in args.output_dir:
                        if args.limited == 'True' and global_step < args.limited_ratio * t_total:
                            pass
                        else:
                            cross_ot_loss = cross_ot_loss.mean()
                """
                
                if args.gradient_accumulation_steps > 1:   # 在进行梯度累积的时候需要用它们的平均loss,相当于是扩大了batch_size
                    loss = loss / args.gradient_accumulation_steps
                    loss_s = loss_s / args.gradient_accumulation_steps
                    moe_loss = moe_loss / args.gradient_accumulation_steps
                    if 'otrl' in args.output_dir:
                        if args.limited == 'True' and global_step < args.limited_ratio * t_total:
                            pass
                        else:
                            cross_ot_loss = cross_ot_loss / args.gradient_accumulation_steps

                if args.toe_flag == 'True' and args.return_moe_loss:
                    loss += moe_loss

                if 'otrl' in args.output_dir:
                    if args.limited == 'True' and global_step < args.limited_ratio * t_total:
                        pass
                    else:
                        # 算出一个整体的loss
                        alpha = args.alpha    # ot_loss的系数调节
                        loss += alpha * cross_ot_loss

                loss += loss_s

                if args.fp16:
                    with amp.scale_loss(loss, optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    loss.backward()
            
                # 这里如果是多卡的话，要手动的记录多卡的平均loss，而不是只算一张卡的loss
                if torch.distributed.is_initialized():
                    sync_loss = loss.detach().clone().cuda() if not loss.is_cuda else loss.detach().clone()
                    torch.distributed.all_reduce(sync_loss, op=torch.distributed.ReduceOp.SUM)
                    # 顺便把event_count的同步也完成
                    event_count_commu = event_count.detach().clone()
                    torch.distributed.all_reduce(event_count_commu, op=torch.distributed.ReduceOp.SUM)
                    if torch.distributed.get_rank() == 0:
                        avg_loss = sync_loss / torch.distributed.get_world_size()
                        tr_loss += avg_loss.item()
                elif not torch.distributed.is_initialized():
                    tr_loss += loss.item()

                # 这里要进行loss的同步
                if local_rank != -1:
                    # 全局通信
                    if torch.distributed.is_initialized() and args.toe_flag == 'True':
                        sync_storyline_load_balance_loss = load_balance_loss.detach().clone().cuda() if not load_balance_loss.is_cuda else load_balance_loss.detach().clone()
                        torch.distributed.all_reduce(sync_storyline_load_balance_loss, op=torch.distributed.ReduceOp.SUM)
                        # 但是只在某一个进程执行
                        if torch.distributed.get_rank() == 0:
                            avg_storyline_load_balance_loss = sync_storyline_load_balance_loss / torch.distributed.get_world_size()
                            tr_storyline_load_balance_loss += avg_storyline_load_balance_loss.item()
                    elif not torch.distributed.is_initialized() and args.toe_flag == 'True':
                        tr_storyline_load_balance_loss += load_balance_loss.item()

                    # 全局通信
                    if torch.distributed.is_initialized() and args.toe_flag == 'True':
                        sync_storyline_router_z_loss = router_z_loss.detach().clone().cuda() if not router_z_loss.is_cuda else router_z_loss.detach().clone()
                        torch.distributed.all_reduce(sync_storyline_router_z_loss, op=torch.distributed.ReduceOp.SUM)
                        # 只在某一个进程执行
                        if torch.distributed.get_rank() == 0:
                            avg_storyline_router_z_loss = sync_storyline_router_z_loss / torch.distributed.get_world_size()
                            tr_storyline_router_z_loss += avg_storyline_router_z_loss.item()
                    elif not torch.distributed.is_initialized() and args.toe_flag == 'True':
                        tr_storyline_router_z_loss += router_z_loss.item()

                nb_tr_examples += output_ids.size(0) * torch.distributed.get_world_size() # 这里计算的样本总量肯定是要翻倍的
                nb_tr_steps += 1    # 计算已经过了几个batch

                if (step + 1) % args.gradient_accumulation_steps == 0:   # 达到了梯度累积的比例，要进行梯度更新

                    # 这里其实多了一段，后面可以尝试一下如何消除
                    # lr_this_step = args.learning_rate * warmup_linear(global_step / t_total, args.warmup_proportion)

                    # for param_group in optimizer.param_groups:
                    #     param_group['lr'] = lr_this_step

                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1
                
                if step > 0 and step % 50 == 0:  # 这里的step指的是当前所处的step的个数，并且打印的是平均的loss值，这里50个steps就记录一次
                    log_info("current average train loss is %s" % (tr_loss / float(nb_tr_steps)))

                    if args.toe_flag == 'True':
                        log_info("current average storyline load balance loss is %s" % (tr_storyline_load_balance_loss / float(nb_tr_steps)))
                        log_info("current average storyline router-z loss is %s" % (tr_storyline_router_z_loss / float(nb_tr_steps)))

                    # 这里加一个ot loss观测一下变化, 打印当前全局更新的step的轮数，以及对应的p值
                    log_info("global_step: {}, mu: {}".format(global_step, p))  

                    # 打印的是平均有多少个样本用到了这样的结果。
                    log_info("event representation ratio {}".format(event_count_commu.item() / float(nb_tr_examples)))

            if args.do_eval:

                if os.path.isfile(
                        os.path.join(args.data_dir, "toe/roc_dev_data.pickle")) and 'wp' not in args.file_suffix:
                    data_to_pickle = pickle.load(open(os.path.join(args.data_dir, "toe/roc_dev_data.pickle"), "rb"))
                    eval_data = data_to_pickle['eval_data']
                    eval_story_inputs = data_to_pickle['eval_story_input']
                    eval_all_input_ids_index = data_to_pickle['eval_all_input_ids_index']
                    eval_all_output_ids_index = data_to_pickle['eval_all_output_ids_index']
                    eval_all_output_ids_s_index = data_to_pickle['eval_all_output_ids_s_index']
                    log_info("download the dataset from % s!" % os.path.join(args.data_dir, "toe/roc_dev_data.pickle"))

                elif os.path.isfile(
                        os.path.join(args.data_dir, "toe/wp_dev_data.pickle")) and 'wp' in args.file_suffix:
                    data_to_pickle = pickle.load(open(os.path.join(args.data_dir, "toe/wp_dev_data.pickle"), "rb"))
                    eval_data = data_to_pickle['eval_data']
                    eval_story_inputs = data_to_pickle['eval_story_input']
                    eval_all_input_ids_index = data_to_pickle['eval_all_input_ids_index']
                    eval_all_output_ids_index = data_to_pickle['eval_all_output_ids_index']
                    eval_all_output_ids_s_index = data_to_pickle['eval_all_output_ids_s_index']
                    log_info("download the dataset from % s!" % os.path.join(args.data_dir, "toe/wp_dev_data.pickle"))

                else:
                    # 如果都没有的话就要重新开始
                    with open("%s%s" % (args.data_dir, args.file_suffix.format('dev'))) as infile:
                        eval_data = json.load(infile)

                    # 这里在测试的时候只需要保持正常就好，因为它们不需要计算ot的loss，所以统一用bp的就可以了
                    if 'wp' in args.file_suffix:
                        eval_features = convert_to_wp_features_toe(eval_data, input_event_num=args.input_event_num,
                                                                  is_eval=True, use_story_input=use_story_input)

                    else:
                        # 同样的操作抽取验证集的特征，加载验证集的特征,这里也用update，确保它在训练和测试的时候use_story_input是一致的。
                        eval_features = convert_to_roc_features_toe_update(eval_data, input_event_num=0, is_eval=True,
                                                                   use_story_input=use_story_input)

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
                    eval_encoded_outputs_stories, eval_all_output_ids_s_index = encode_split_stories_to_features(eval_split_stories, tokenizer)

                    eval_output_ids_stories = eval_encoded_outputs_stories['input_ids']
                    # 这里不需要变成-100，保留pad就可以，后面的我们已经经过了特殊处理，这里不用变成-100即可
                    eval_output_mask_stories = eval_encoded_outputs_stories['attention_mask']

                    if use_story_input:
                        eval_story_inputs = select_field(eval_features, 'story_input')

                    # 用来标记batch中的每一个样本属于原始样本的哪一个样本
                    eval_key_indices = torch.tensor(list(range(len(eval_labels))), dtype=torch.long)

                    eval_data = TensorDataset(eval_input_ids, eval_input_mask, eval_key_indices, eval_output_ids,
                                              eval_output_mask, eval_output_ids_stories, eval_output_mask_stories)

                    data_to_pickle = {'eval_data': eval_data,
                                      'eval_story_input': eval_story_inputs if use_story_input else None,
                                      'eval_all_input_ids_index': eval_all_input_ids_index,
                                      'eval_all_output_ids_index': eval_all_output_ids_index,
                                      'eval_all_output_ids_s_index': eval_all_output_ids_s_index}

                    if 'wp' not in args.file_suffix:
                        with open(os.path.join(args.data_dir, 'toe/roc_dev_data.pickle'), 'wb') as file:
                            pickle.dump(data_to_pickle, file)
                    else:
                        with open(os.path.join(args.data_dir, 'toe/wp_dev_data.pickle'), 'wb') as file:
                            pickle.dump(data_to_pickle, file)

                # 这里同样要把index转换一下
                if args.toe_flag == 'True':
                    # 这里是要把这一部分feature转化成moe可用的index
                    eval_moe_all_input_ids_index = convert_to_toe_index(eval_data, copy.deepcopy(eval_all_input_ids_index),
                                                                   flag='encoder_input_id')

                # 测试的时候统一对所有的样本进行测试
                if local_rank == -1:   # 是否分布式决策sampler的规则
                    eval_sampler = SequentialSampler(eval_data)
                else:
                    eval_sampler = DistributedSampler(eval_data)    
                    
                eval_dataloader = DataLoader(eval_data, sampler=eval_sampler, batch_size=args.eval_batch_size)

                ddp_model.eval()
                ddp_story_model.eval()

                perplexity = []   # 记录其中的perplexity

                for batch in tqdm(eval_dataloader, desc="Evaluating"):
                    batch = tuple(t.to(device) for t in batch)   # 取出其中的一个batch
                    input_ids, input_masks, instance_indices, output_ids, output_masks, output_ids_s, output_masks_s = batch

                    if args.toe_flag == 'True':
                        eval_moe_input_index = [eval_moe_all_input_ids_index[index] for index in instance_indices]

                    with torch.no_grad():

                        if args.toe_flag == 'True':
                            # 这里同样第二项是不输入的
                            storylines = model.generate(input_ids=input_ids, prompt_index=eval_moe_input_index,
                                                        attention_mask=input_masks, max_length=args.gen_storyline_len,
                                                        num_beams=args.num_beams,
                                                        toe_flag=args.toe_flag)
                        else:
                            storylines = model.generate(input_ids, attention_mask=input_masks,
                                                        max_length=args.gen_storyline_len, num_beams=args.num_beams)

                        if use_story_input:

                            # storylines = make_new_story_input(storylines[:, 2:], output_ids, tokenizer,
                            #                                   eval_story_inputs, instance_indices)
                            
                            # storylines = make_new_story_input_update(storylines[:, 2:], output_ids, tokenizer,
                            #                                     eval_story_inputs, instance_indices)
                            
                            storylines = make_new_story_input_nullify(storylines)

                        else:
                            # 如果不用story_input就直接排除第一位的</s>
                            storylines = storylines[:, 1:]

                        # 对相应故事线的padding进行对应的masking，这里算loss的时候还是要把before, after, vague, eoe这几个special token的loss去掉才能和其他的模型公平对比
                        storyline_masks = torch.where(storylines == 1, 0, 1)

                        # 这里做一个decoder的输入，这里也是不设置为-100的，需要自己计算loss
                        decoder_output_ids_s = shift_tokens_right(output_ids_s, tokenizer.pad_token_id)

                        # 这里其实只有第一项
                        output = ddp_story_model(storylines, attention_mask=storyline_masks,
                                                    decoder_input_ids=decoder_output_ids_s, decoder_attention_mask=output_masks_s)

                        # 这里我们再另外单独的计算Loss
                        ce_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id, reduction='none')
                        lm_logits_s = output.logits

                        # 这里照常计算loss就可以
                        eval_loss_s = ce_loss_fct(lm_logits_s.view(-1, lm_logits_s.shape[-1]), output_ids_s.view(-1))
                        eval_loss_s = eval_loss_s.view(output_ids_s.size(0), -1)

                        # 然后和train一样单独计算它的loss，这样得到的应该要精准很多
                        cnter_eval_loss_s = (output_ids_s != 1).sum(dim=1)
                        eval_loss_s = eval_loss_s.sum() / sum(cnter_eval_loss_s)

                        if torch.distributed.is_initialized():
                            sync_eval_loss_s = eval_loss_s.detach().clone().cuda() if not eval_loss_s.cuda() else eval_loss_s.detach().clone()
                            gather_eval_loss_s = [torch.zeros_like(sync_eval_loss_s) for _ in range(torch.distributed.get_world_size())]
                            torch.distributed.all_gather(gather_eval_loss_s, sync_eval_loss_s)
                            # 这里也同样，只用在一个gpu的进程上执行就可以，这里如果去调评测的batch size还可以有不同的值
                            if torch.distributed.get_rank() == 0:
                                gather_eval_loss_s = [torch.exp(eval_loss_s).item() for eval_loss_s in gather_eval_loss_s]
                                perplexity.extend(gather_eval_loss_s)
                        else:
                            # 困惑度的本质就是loss取一个对数值即可
                            perplexity.append(torch.exp(eval_loss_s).item())

                # 防止某一个数组出现为空
                if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
                    # 虽然它会被要求生成对应的loss
                    log_info("Sequence Perplexity %.4f" % np.mean(perplexity))
                elif not torch.distributed.is_initialized():
                    log_info("Sequence Perplexity %.4f" % np.mean(perplexity))
                
                # 如果多卡则在一个进程上执行
                if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
                    if np.mean(perplexity) < best_eval_perplexity:
                        best_eval_perplexity = np.mean(perplexity)
                        # 以困惑度为基准模型进行存储
                        log_info("Save at Epoch %s" % epoch)
                        with open(output_perf_file, 'w') as outfile:
                            # 向文件夹中写入best的困惑值
                            outfile.write("%.4f" % best_eval_perplexity)
                        if args.save_model:
                            # 存入当前的最优模型，用一个进程存模型即可
                            torch.save(model_to_save.state_dict(), output_model_file)
                            torch.save(model_to_save_s.state_dict(), output_model_file_s)
                # 单卡就随便执行即可
                elif not torch.distributed.is_initialized():
                    if np.mean(perplexity) < best_eval_perplexity:
                        best_eval_perplexity = np.mean(perplexity)
                        # 以困惑度为基准模型进行存储
                        log_info("Save at Epoch %s" % epoch)
                        with open(output_perf_file, 'w') as outfile:
                            # 向文件夹中写入best的困惑值
                            outfile.write("%.4f" % best_eval_perplexity)
                        if args.save_model:
                            # 存入当前的最优模型
                            torch.save(model_to_save.state_dict(), output_model_file)
                            torch.save(model_to_save_s.state_dict(), output_model_file_s)

                # 单卡和多卡都必须同步
                # 模型切换回训练的模式
                ddp_model.train()
                ddp_story_model.train()

if __name__ == "__main__":
    main()
