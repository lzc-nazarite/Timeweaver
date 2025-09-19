"""the modeling python file for the mixture-of-experts bart"""
from transformers import BartForConditionalGeneration, BartModel
from transformers import BartPretrainedModel
from transformers import BartConfig
import sys
sys.path.append('/home/hadoop-aipnlp/anaconda3/envs/lzc_nlp/lib/python3.8/site-packages/transformers')
from transformers.modeling_outputs import (BaseModelOutput, Seq2SeqLMOutput)
from transformers.file_utils import ModelOutput

import torch
import torch.nn as nn
import random
import torch.nn.functional as F
from typing import Optional, List, Tuple, Union
import math
import numpy as np

"""
past key value确实通常在测试的时候才会用到，训练的时候对一个batch来说你是一下子全部过完了所有的数据，甚至都不需要存储past key value
但是测试的时候需要one by one的输入token，这个时候就要循序渐进的用key value
"""

class Seq2SeqLMOutputMoe(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    decoder_hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    decoder_attentions: Optional[Tuple[torch.FloatTensor]] = None
    cross_attentions: Optional[Tuple[torch.FloatTensor]] = None
    encoder_last_hidden_state: Optional[torch.FloatTensor] = None
    encoder_hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    encoder_attentions: Optional[Tuple[torch.FloatTensor]] = None
    moe_loss: Optional[Tuple[torch.FloatTensor]] = None

class BaseModelOutputMoe(ModelOutput):
    """
    一个专门用于记录encoder模型输出的类
    """
    last_hidden_state: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    moe_states: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    moe_region_loss: Optional[Tuple[torch.FloatTensor]] = None

class BaseModelOutputWithPastAndCrossAttentionsMoe(ModelOutput):
    """
    一个专门用于记录decoder模型输出的类
    """
    last_hidden_state: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    moe_states: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    cross_attentions: Optional[Tuple[torch.FloatTensor]] = None
    moe_region_loss: Optional[Tuple[torch.FloatTensor]] = None

class Seq2SeqModelOutputMoe(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    decoder_hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    decoder_attentions: Optional[Tuple[torch.FloatTensor]] = None
    cross_attentions: Optional[Tuple[torch.FloatTensor]] = None
    encoder_last_hidden_state: Optional[torch.FloatTensor] = None
    encoder_hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    encoder_attentions: Optional[Tuple[torch.FloatTensor]] = None
    moe_states: Optional[Tuple[Tuple[Tuple[torch.FloatTensor]]]] = None
    moe_region_loss: Optional[Tuple[torch.FloatTensor]] = None


def shift_tokens_right(input_ids: torch.Tensor, pad_token_id: int, decoder_strat_token_id: int):
    """
    Shift input ids one token to the right to put the </s> to the first of the token
    """
    shifted_input_ids = input_ids.new_zeros(input_ids.shape)
    shifted_input_ids[:, 1:] = input_ids[:, :-1].clone()
    shifted_input_ids[:, 0] = decoder_strat_token_id

    if pad_token_id is None:
        raise ValueError("self.model.config.pad_token_id has to be defined.")
    # 把所有设置为-100的token设置为pad，这样就不会计算它的loss
    shifted_input_ids.masked_fill_(shifted_input_ids == -100, pad_token_id)

    return shifted_input_ids

def _make_causal_mask(input_ids_shape: torch.Size, dtype: torch.dtype, past_key_values_length: int=0):
    """
    Make causal mask used for bi-directional self-attention
    """
    # 输入要填充的纬度
    bsz, tgt_len = input_ids_shape
    mask = torch.full((tgt_len, tgt_len), float("-inf"))
    # 定义一个mask.size(-1)的索引数字列表
    mask_cond = torch.arange(mask.size(-1))
    # 对满足条件的地方用0填充，生成左下角及对角线元素都是0的masked矩阵
    # 只对mask的地方进行负值的掩盖
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)

    if past_key_values_length > 0:
        # 对past_key_value不mask
        mask = torch.cat([torch.zeros(tgt_len, past_key_values_length, dtype=dtype), mask], dim=-1)

    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)


def _expand_mask(mask: torch.Tensor, dtype: torch.dtype, tgt_len: Optional[int] = None):
    """
    Expands attention_mask from `[bsz, seq_len]` to `[bsz, 1, tgt_seq_len, src_seq_len]`
    """
    bsz, src_len = mask.size()
    tgt_len = tgt_len if tgt_len is not None else src_len

    expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)

    inverted_mask = 1.0 - expanded_mask

    return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)

class Expert(nn.Module):
    """定义每一个专家的内部结构应该是什么"""
    def __init__(self, config, args):
        super(Expert, self).__init__()
        self.args = args
        self.config = config

        self.d_model = self.config.d_model
        self.sub_token_head = 4   # 这里可以是2， 4
        self.experts_nums = 16   # 这里对应的是8， 16
        self.expert_hidden_size = self.d_model // self.sub_token_head   # 256
        self.expert_intermediate_size = 1024  # 这里是1024
        self.expert_activation_dropout = 0.1   # 0.1

        # 这里后面是会对expert的参数进行赋值和随机初始化的
        self.intermediate_down = nn.Linear(self.expert_hidden_size, self.expert_intermediate_size)  # 192 * 768或者384 * 1536
        self.intermediate_up = nn.Linear(self.expert_intermediate_size, self.expert_hidden_size)  # 768 * 192或者1536 * 384

    def forward(self, x):
        """
        x: (B * L * head, d_head)
        """
        x = F.gelu(self.intermediate_down(x))
        x = F.dropout(x, p=self.expert_activation_dropout, training=self.training)
        x = self.intermediate_up(x)
        return x

class Router(nn.Module):
    """定义mixture-of-experts bart的Router模型"""
    def __init__(self, config, args):
        super(Router, self).__init__()
        self.args = args
        self.config = config

        # expert settings
        self.d_model = self.config.d_model
        self.sub_token_head = 4  # 这里可以是2，4
        self.expert_nums = 16    # 这里可以是8， 16
        self.expert_size = self.d_model // self.sub_token_head  # 这里可以是192， 384
        self.router_embedding = nn.Parameter(torch.randn(self.expert_size, self.expert_nums))
        # 对routing进行随机初始化，这里沿用的是Llama-MoE的方式
        nn.init.kaiming_uniform_(self.router_embedding, a=math.sqrt(5))

    def forward(self, x):
        """
        x: (B * L * head, d_head)
        """
        return torch.matmul(x, self.router_embedding)


class MH_MoE_Block(nn.Module):

    """完整的multi-head mixture of experts实现"""
    def __init__(self, config, args):
        super(MH_MoE_Block, self).__init__()
        # the original configuration
        self.args = args
        self.config = config

        # common setting
        self.hidden_size = self.config.d_model   # 768
        self.decoder_ffn_dim = self.config.decoder_ffn_dim   # 3072

        # the configuration for the MoE
        self.sub_token_head = 4      # 这里的head可以是2， 4
        self.experts_nums = 16       # 对应的应该是8， 16
        self.experts_per_token = 4   # 用的token的个数是2, 4
        self.expert_size = self.hidden_size // self.sub_token_head   # 1024 / 4 = 256
        self.prompt_classifier = nn.Linear(self.expert_size, 3) if self.args.prompt_classification is not None else None

        # set the expert and router
        self.in_proj = nn.Linear(self.hidden_size, self.hidden_size)   # 768 * 768
        # 定义若干个专家
        self.experts = nn.ModuleList([Expert(self.config, self.args) for _ in range(self.experts_nums)])
        # 定义相应的Router
        self.router = Router(self.config, self.args)
        # 定义其中的Merge函数
        self.out_merge = nn.Linear(self.hidden_size, self.hidden_size)
        # 定义输出的dropout
        self.moe_dropout = 0.3
        self.topk = self.args.topk   # 不同的专家数目有不同选择，分别是2， 4对应的专家是8， 16

        # add the final layer-norm layer
        self.moe_final_layer_norm = nn.LayerNorm(self.hidden_size)

        # 对网络进行特定的初始化方式
        nn.init.kaiming_uniform_(self.in_proj.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.out_merge.weight, a=math.sqrt(5))
        nn.init.constant_(self.in_proj.bias, 0.0)
        nn.init.constant_(self.out_merge.bias, 0.0)

        # 定义是否要进行classification
        self.prompt_classification = self.args.prompt_classification

    def forward(self, x, prompt_index, part_flag):
        """
        x: (B, L, d)
        prompt_index: training的时候应该是Optional[List[List]]的组合，测试的时候就是单一的一个数，并且是一个torch.Tensor, size是(batchsize, 1)
        这里中间其实还可以加一层merge
        如果是encoder部分的话，其实只需要无脑进行self.training部分即可，因为它的input_index是很完整的
        """
        # 训练阶段走的是这个, prompt index这个时候，但是要考虑生成的是storyline的情况
        if part_flag not in ['encoder', 'decoder', 'pretraining']:
            print('there must be something wrong!')

        # 只有在推理阶段，并且part_flag == 'decoder'的部分才需要开启相应的one-by-one的操作
        if (self.training or part_flag == 'encoder') or part_flag == 'pretraining':
            region_loss = None
            residule = x
            batch_size, seq_len, hidden_size = x.size()
            # mask_routing是(B * L * head, num_experts)，这是训练的时候一次性操作的，所有的</s>的mask都是负无穷，router label只有special token和</s>拥有，其他都是-1
            # router_label是(B * L * head, 1)
            mask_routing, router_label = self._creat_mask_routing(prompt_index, x.size(1))
            # (B * L * head, num_experts)
            mask_routing = mask_routing.to(x.device)
            # (B, L, d) -> (B, L, d)，先映射一层，然后准备进行多头的拆分
            x = self.in_proj(x)
            # (B, L, d) -> (B * L * head, d_head)，进行多头拆分，这里是很明显的临近拆分
            x = x.reshape(batch_size * seq_len * self.sub_token_head, self.expert_size).contiguous()
            # (B * L * head, d_head) - > (B * L * head, num_experts)，和expert_embedding进行计算得到logits
            router_logits = self.router(x)
            # 加上对应的masking routing，那么每一个token只能从预定义的里面进行选择，这里我们mask的规则也很简单，也就是规定只在相应的区域里选择
            router_logits = router_logits + mask_routing
            # softmax and get the corresponding experts，进行相应的softmax，负无穷的专家基本上是0，这里我们选四个专家
            router_weights = router_logits.softmax(dim=-1)
            # (B * L * head, k), (B * L * head, k)，左侧的k代表选出来的专家的weights，右侧的代表选出来的专家的索引，并且都是从高到低排列的，索引只取了这一行的后半部分
            router_weights_topk, selected_experts = torch.topk(router_weights, self.topk, dim=-1)

            # compute the corresponding loss，用于计算对应的分类loss，那其实这一块的分类loss是没有太大必要的，只对storyline model是有效的，这一块其实用处不大，可用可不用
            if self.prompt_classification is not None:
                # 计算对应部分你的这些Loss
                router_label = router_label.to(x.device)
                region_loss = self._compute_prompt_classification_loss(x, router_label)

            ## 这里我们换成qwen中实现的方式
            router_weights_topk = router_weights_topk.to(x.dtype)
            final_x = torch.zeros(
                (batch_size * seq_len * self.sub_token_head, self.expert_size), dtype=x.dtype, device=x.device
            )   # 这里把上面选出来的专家全部都变成one-hot适量，即为[B * L * h, K, N] -> [N, K, B * L * h]，它反应了对于第N个专家，每一个token选择的前K个top中如果有则会被选中，否则不会选中
            expert_mask = F.one_hot(selected_experts, num_classes=self.experts_nums).permute(2, 1, 0)

            for expert_idx in range(self.experts_nums):
                expert_layer = self.experts[expert_idx]   # 取出对应的该专家
                idx, top_x = torch.where(expert_mask[expert_idx])  # 得到选择这个专家的token，以及这是这个token选择的Topk中的第几个专家
                current_state = x[None, top_x].reshape(-1, self.expert_size)
                current_hidden_states = expert_layer(current_state) * router_weights_topk[top_x, idx, None]   # 把这些被选中的token经过这个MLP的处理，然后乘以对应的权重
                final_x.index_add_(0, top_x, current_hidden_states.to(x.dtype))   # 将处理好的这个权重，加在对应的位置上

            x = final_x.reshape(batch_size, seq_len, self.hidden_size)
            # 对这些多头的层进行合并
            x = self.out_merge(x)
            # 常规的残差网络
            x = residule + x
            # 最后接的是moe的layernorm
            x = self.moe_final_layer_norm(x)              

            """
            # compute for all experts, but bp for the selected experts，将x通过所有的experts，准备进行选取
            # (B * L * head, experts_num, d_head)
            all_expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
            # the dropout for the mixture of experts,对所有的这一个部分进行dropout
            all_expert_outputs = F.dropout(all_expert_outputs, p=self.moe_dropout, training=self.training)
            # (B * L * head, k，head)，把对应的每一个专家的输出都选出来，也就是被选中的专家的输出
            selected_expert_outputs = all_expert_outputs[torch.arange(all_expert_outputs.size(0)).unsqueeze(1), selected_experts]
            # get the final results (B * L * head, k，head),乘上这些专家的权重
            weighted_expert_outputs = selected_expert_outputs * router_weights_topk.unsqueeze(-1)
            # 对这些专家的结果进行专家求和，得到第二层的FFN的输出
            x = weighted_expert_outputs.sum(dim=1)
            # 完了之后取消多头，变回之前的维度
            x = x.reshape(batch_size, seq_len, self.hidden_size)
            # 对这些多头的层进行合并
            x = self.out_merge(x)
            # 常规的残差网络
            x = residule + x
            # 最后接的是moe的layernorm
            x = self.moe_final_layer_norm(x)
            """

            # 这里返回的维度需要标记一下
            # x的维度是 (B, L, d)
            # router_logits的维度是 (B * L * head, num_experts)
            # router_weights的维度是 (B * L * head, num_experts)
            # router label的维度是 (B * L * head, )
            # selected experts的维度是 (B * L * head, k), region_loss就是一个数值

            return x, router_logits, router_weights, router_label, selected_experts, region_loss if region_loss is not None else None

        # 不是的话只有decoder的部分是需要用到这一步操作的，推理的话就走这个部分
        elif not self.training and x.size(1) == 1 and part_flag != 'pretraining':
            # 在推理阶段走的是这一步，输入进来的x的第二个维度一定是1
            region_loss = None
            residule = x
            # 判断是否在测试阶段，并且是One-by-one的方式，且这里的seq_len应该是1
            batch_size, seq_len, hidden_size = x.size()
            # (B, L, d) -> (B, L, d)，先映射第一层，后面再逐层进行多头的拆分
            x = self.in_proj(x)
            # (B, L, d) -> (B * L * head, d_head)，进行多头的拆分
            x = x.reshape(batch_size * seq_len * self.sub_token_head, self.expert_size).contiguous()
            # （B * L * head, d_head） -> (B * L * head, num_experts)
            # 这里要临时生成对应的prompt_index，它代表的是当前的token应该是用什么routing的标签，要注意它应该是一个单纯的(B, 1)的tensor即可
            mask_routing = self._create_router_masking_inference(prompt_index)
            mask_routing = mask_routing.to(x.device)
            # 路由并加上相应的掩码机制
            router_logits = self.router(x)
            # 这里是同样的进行对应的mask操作，后面的基本上和上面是保持一致的
            router_logits = router_logits + mask_routing
            # 进行对应的softmax
            router_weights = router_logits.softmax(dim=-1)
            # (B * L *head, k), (B * L * head, k)，选出对应的前k个专家
            router_weights_topk, selected_experts = torch.topk(router_weights, self.topk, dim=-1)

            # compute for all experts, but bp for the selected experts，将x通过所有的experts，准备进行选取
            # (B * L * head, experts_num, d_head)
            all_expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
            # the dropout for the mixture of experts,对所有的这一个部分进行dropout
            all_expert_outputs = F.dropout(all_expert_outputs, p=self.moe_dropout, training=self.training)
            # (B * L * head, k，head)，把对应的每一个专家的输出都选出来
            selected_expert_outputs = all_expert_outputs[torch.arange(all_expert_outputs.size(0)).unsqueeze(1), selected_experts]
            # get the final results (B * L * head, k，head),乘上这些专家的权重
            weighted_expert_outputs = selected_expert_outputs * router_weights_topk.unsqueeze(-1)
            # 对这些专家的结果进行专家求和，得到第二层的FFN的输出
            x = weighted_expert_outputs.sum(dim=1)
            # 完了之后取消多头，变回之前的维度
            x = x.reshape(batch_size, seq_len, self.hidden_size)
            # 对这些多头的层进行合并
            x = self.out_merge(x)
            # 常规的残差网络
            x = residule + x
            # 最后接的是moe的layernorm
            x = self.moe_final_layer_norm(x)

            # 训练和测试的时候要返回的样本要尤其注意，很多flag的设置都是不对的，这里就没有router label了，其他都是保持一致的
            return x, router_logits, router_weights, None, selected_experts, region_loss if region_loss is not None else None

    def _create_router_masking_inference(self, prompt_index):
        """
        生成推理时刻的softmax masking
        """
        batch_size, seq_len = prompt_index.size()
        # 这里也是要修正成0.0
        mask_routing = torch.full((batch_size, self.sub_token_head * seq_len, self.experts_nums), 0.0)
        for idx, index in enumerate(prompt_index):
            if index == 50265 or index == 50268:
                # 说明是vague的生成模式或者是<eoe>的生成模式
                mask_routing[idx, :, :2] = torch.finfo(torch.float32).min
                mask_routing[idx, :, 8:] = torch.finfo(torch.float32).min
            elif index == 50266:
                # 说明是before的生成模式
                mask_routing[idx, :, :2] = torch.finfo(torch.float32).min
            elif index == 50267:
                # 说明是after的生成模式
                mask_routing[idx, :, 8:] = torch.finfo(torch.float32).min
            else:
                print('the prompt index is wrong, please check it')
                exit(0)
        # 把它均匀的平摊展开
        return mask_routing.reshape(batch_size * self.sub_token_head * seq_len, -1)

    def _compute_prompt_classification_loss(self, x, router_label):
        """
        这个函数的内容用于实时计算MoE中的分类loss
        x: (B * L * head, expert_size)
        router_label: (B * L * head, 1)
        """
        # 确保他们的Batch size应该是要保持一致的
        assert len(x) == len(router_label)
        # prompt预测对应的logits值
        predicted_logits = self.prompt_classifier(x)
        # 对所有的token都进行softmax
        norm_predicted_logits = predicted_logits.softmax(dim=-1)
        # router_label = -1的全部都不计算loss，这一点要注意了，这里的routing label为-1的都是不能计算的，所以它是无所谓的，前面做routing label的时候已经主动的设置为了1
        prompt_crossentropy_fct = torch.nn.CrossEntropyLoss(ignore_index=-1)
        # 计算对应的region loss
        region_loss = prompt_crossentropy_fct(norm_predicted_logits, router_label)
        return region_loss

    def _creat_mask_routing(self, prompt_index, max_len):
        # 生成softmax时的mask矩阵, max_len代表当下有多少个token，这里要充分的考虑storyline作为生成时encoder的情况
        # 这里如果全部为负的话，那对<s>和<pad>这些token算softmax的时候可能就会爆炸了，感觉这里应该是0.0，然后mask掉对应的负无穷部分
        mask_routing = torch.full((len(prompt_index), max_len * self.sub_token_head, self.experts_nums), 0.0)
        # 生成routing的grond truth label用于计算各种loss默认After的标签是0，VAGUE的标签是1，Before的标签是2，-1代表这个token不能被计算相应的router loss
        """ 
        注意这里是要求要对生成的storyline进行处理，必须以<eoe>结尾，且本文这里已经具备了能够处理第一个只有一个special token的能力
        因为保证了最后一个token一定是<eoe>，所以它是合理的
        对路由标签来说: after的默认标签是0，vague的默认标签是1，before的默认标签是2，-1代表这个位置的标签loss不应该进行计算
        对softmax的mask策略来说，after占据的专家是左边四个，vague是中间的8-12个，before则是右边的12-24个
        """
        # 这里仍然是以最大标签来作为记录，选择它们的路由标签
        routing_label = torch.full((len(prompt_index), max_len * self.sub_token_head), -1)
        # 这里最多是只有这么多的部分
        for i in range(len(prompt_index)):
            # 取出第i个样本的prompt index
            cur_prompt_index = prompt_index[i]
            for j in range(len(cur_prompt_index)):
                # 第一种情况是正常的，至少包含两个special token的
                if j == 0 and j != len(cur_prompt_index) - 1:
                    # 这里没有问题，无论对encoder还是decoder来说，第一个event或者说是第一个sentence，
                    # 它都是通过vague标签的，因为此时它不带有任何的时序特性，加0.0即不影响softmax的值即可，这里变成了12个专家
                    mask_routing[i, :cur_prompt_index[j][0] * self.sub_token_head, :2] = torch.finfo(torch.float32).min
                    mask_routing[i, :cur_prompt_index[j][0] * self.sub_token_head, 8:] = torch.finfo(torch.float32).min
                    # 并且这里值得注意的是第一项是不用于计算routing label的，因为它执行的一定是静态的路由

                # 第二种情况是异常的，仅仅只有一个special token的，那它要包含这个special token的生成，# 这里第一项也是不计算routing label的，因为它执行的也一定是静态的路由
                elif j == 0 and j == len(cur_prompt_index) - 1:
                    mask_routing[i, :(cur_prompt_index[j][0] + 1) * self.sub_token_head, :2] = torch.finfo(torch.float32).min
                    mask_routing[i, :(cur_prompt_index[j][0] + 1) * self.sub_token_head, 8:] = torch.finfo(torch.float32).min
                else:
                    # 如果不是第一个temporal prompt的标签，则要分别处理不同的token，如果之前的是After的标签(<eoe>, <before>, <after>, <vague>)，after是标签0, vague是标签1，before是标签2
                    if cur_prompt_index[j-1][1] == 50267:
                        mask_routing[i, cur_prompt_index[j-1][0] * self.sub_token_head: cur_prompt_index[j][0] * self.sub_token_head, 8:] = torch.finfo(torch.float32).min
                        # 这里只让这<after>这几个sub_token来进行分类即可，其他的都不管
                        routing_label[i, cur_prompt_index[j-1][0] * self.sub_token_head: (cur_prompt_index[j-1][0] + 1) * self.sub_token_head] = 0

                    elif cur_prompt_index[j-1][1] == 50268:
                        mask_routing[i, cur_prompt_index[j-1][0] * self.sub_token_head: cur_prompt_index[j][0] * self.sub_token_head, :2] = torch.finfo(torch.float32).min
                        mask_routing[i, cur_prompt_index[j-1][0] * self.sub_token_head: cur_prompt_index[j][0] * self.sub_token_head, 8:] = torch.finfo(torch.float32).min
                        # 这里只让这<vague>这几个sub_token来进行分类即可，其他的都不管
                        routing_label[i, cur_prompt_index[j-1][0] * self.sub_token_head: (cur_prompt_index[j-1][0] + 1) * self.sub_token_head] = 1

                    elif cur_prompt_index[j-1][1] == 50266:
                        mask_routing[i, cur_prompt_index[j-1][0] * self.sub_token_head: cur_prompt_index[j][0] * self.sub_token_head, :2] = torch.finfo(torch.float32).min
                        # 这里只让<before>这几个sub_token来进行分类即可，其他的都不管
                        routing_label[i, cur_prompt_index[j-1][0] * self.sub_token_head: (cur_prompt_index[j-1][0] + 1) * self.sub_token_head] = 2

                    elif cur_prompt_index[j-1][1] == 50265:
                        mask_routing[i, cur_prompt_index[j-1][0] * self.sub_token_head: cur_prompt_index[j][0] * self.sub_token_head, :2] = torch.finfo(torch.float32).min
                        mask_routing[i, cur_prompt_index[j-1][0] * self.sub_token_head: cur_prompt_index[j][0] * self.sub_token_head, 8:] = torch.finfo(torch.float32).min
                        # 这里只让<eoe>这几个sub_token进行分类即可，其他的都不管，这里说明它放宽了允许有eoe的出现
                        routing_label[i, cur_prompt_index[j-1][0] * self.sub_token_head: (cur_prompt_index[j][0] + 1) * self.sub_token_head] = 1
                    else:
                        # 如果这几个都不是则说明有错
                        print('there must be something wrong')
                        exit(0)
                    # 如果它还额外等于最后一位了，则要把最后的<eoe>给算上，我们默认最后一位是<eoe>
                    if j == len(cur_prompt_index) - 1:
                        # 这里我们是明显要求它最后一个prompt必须是<eoe>的结束标记，否则直接报错，这里+1是只包含了<eoe>，不包含</s>,</s>无论在encoder还是decoder都不会作为最后预测的loss，直接全部交给vague就可以
                        if cur_prompt_index[j][1] == 50265:
                            mask_routing[i, cur_prompt_index[j][0] * self.sub_token_head: (cur_prompt_index[j][0] + 1) * self.sub_token_head, :2] = torch.finfo(torch.float32).min
                            mask_routing[i, cur_prompt_index[j][0] * self.sub_token_head: (cur_prompt_index[j][0] + 1) * self.sub_token_head, 8:] = torch.finfo(torch.float32).min
                            routing_label[i, cur_prompt_index[j][0] * self.sub_token_head: (cur_prompt_index[j][0] + 1) * self.sub_token_head] = 1
                        else:
                            print('there must be something wrong')
                            exit(0)

        # 把batch size和sub_token的维度给合并了
        mask_routing = mask_routing.reshape(-1, mask_routing.size(-1))
        routing_label = routing_label.reshape(-1)
        return mask_routing, routing_label

class MoE_BartEncoder(BartPretrainedModel):

    def __init__(self, config, args, pretrained_encoder):
        super(MoE_BartEncoder, self).__init__(config)

        # common setting file
        self.pretrained_encoder = pretrained_encoder   # 这里的parameter输入进来也是一个dict要注意
        self.args = args
        self.config = config

        # the common setting for the original Bart Model
        self.d_model = self.config.d_model   # 1024
        self.encoder_ffn_dim = self.config.encoder_ffn_dim   # 4096
        self.encoder_layers = self.config.encoder_layers   # 12
        self.embed_scale = math.sqrt(self.d_model) if self.config.scale_embedding else 1.0   # 1.0
        # self._use_flash_attention_2 = self.config._attn_implementation == "flash_attention_2"  # False
        # self._use_sdpa = self.config._attn_implementation == "sdpa"  # False
        self.gradient_checkpointing = self.config.gradient_checkpointing
        self.encoder_dropout = self.config.dropout  # 0.1
        self.encoder_layerdrop = self.config.encoder_layerdrop  # 0.0
        self.encoder_activationdrop = self.config.activation_dropout    # 0.1

        """
        这里说一下MoE的setting配置
        根据每一个token拆成的sub_token的个数，这里有三种选择：3， 4， 6，对应的子token维度为256， 192， 128, 对应的expert intermediate size是768， 512， 512
        对应的是专家个数设置为: 12, 24, 36
        每一个token选择的专家个数是: 2, 4, 6，这里我们考虑的是，原来中间层中的3072的每一维，其实是由一个768维的矢量与原来的矢量点积得到的
        我们以每一个token选择的专家个数=2为例子，每一个中间子维度其实是由2 * 256
        """

        # the moe setting
        self.reinitialization = True  # 重新置换切分的FFN
        self.sub_token_head = 4  # 这里根据切分的多头个数，有以下几种选择，多头数是2,4即可
        self.experts_nums = 16   # 对应的专家个数依次可以是8和16
        self.experts_per_token = 4  # 对应选择的专家个数可以是2， 4
        self.insert_moe_per = 3     # 也就是encoder和decoder分别是插入了2层
        self.reinitialize_ratio = 0.5  # consistent with the qwen2-moe
        self.expert_intermediate_size = 1024   # 中间层的维度依次对应为1024
        self.encoder_moe_blocks = nn.ModuleList([MH_MoE_Block(self.config, self.args) for _ in range(self.encoder_layers // self.insert_moe_per)])  # 这里相当于encoder和decoder都分别建了4层

        # 初始化encoder中抽取出的预训练参数并初始化到对应的Matrix中
        # 把encoder的模型参数用来生成moe的ffn
        moe_pretrained_parameters = self._generate_moe_ffn_parameters(dict(self.pretrained_encoder.named_parameters()))
        # 将上述做好的参数进行对应的初始化
        self._initialize_pretrained_parameters_for_moe(self.encoder_moe_blocks, moe_pretrained_parameters)

        # 把多余的参数层全面都删除，避免占用内存
        self._del_extra_layer_parameters()

    def forward(
            self,
            input_ids=None,
            attention_mask=None,
            head_mask=None,
            inputs_embeds=None,
            output_attentions=None,
            output_hidden_states=None,
            output_moe_states=None,   # 主要用来记录里面的每一个moe是否应该输出对应的状体
            return_dict=None,
            **model_kwargs,   # 这里面其实就记录了prompt index
    ):
        # 首先处理一下输入
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
            # 这个主要是在推理的时候，要给开头加上一个batch size的维度的同时，最后一个维度不能是1，不然很多地方都会出错
            input_ids = input_ids.view(-1, input_shape[-1])
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        # 首先处理一下embedding layer的输入
        if inputs_embeds is None:
            # 将token id转化为对应的embedding
            inputs_embeds = self.pretrained_encoder.embed_tokens(input_ids) * self.embed_scale
            # 对这些embedding施加相应的positional encoding

        embed_pos = self.pretrained_encoder.embed_positions(input_shape)
        hidden_states = inputs_embeds + embed_pos
        hidden_states = self.pretrained_encoder.layernorm_embedding(hidden_states)
        hidden_states = F.dropout(hidden_states, p=self.encoder_dropout, training=self.training)

        # 开始进入Transformer的blocks
        if attention_mask is not None:
            # 加上对应的多头维度和batch size的维度
            attention_mask = _expand_mask(attention_mask, inputs_embeds.dtype)

        # 分别存放encoder输出的hidden states和对应的注意力权重
        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        """专门为MoE设置的一系列内容"""
        # 这里主要记录 router_logits, router_weights, selected_experts
        encoder_moe_states = () if output_moe_states else None
        encoder_region_loss = () if self.args.prompt_classification else None
        # 这里记录的是本批次输入样本的prompt_index,本质上是一个List(List)的组合，把这里的prompt index取出
        prompt_index = model_kwargs.get('prompt_index', None)

        # 要求head_mask的长度要等于已有的层数，否则head mask不是一一对应的
        if head_mask is not None:
            assert head_mask.size()[0] == (
                len(self.layers)
            ), f"The head_mask should be specified for {len(self.layers)} layers, but it is for {head_mask.size()[0]}."

        # 开始进行相应的前向传播
        for idx in range(self.encoder_layers):
            if output_hidden_states:
                # 每一层的hidden states都会存储
                encoder_states = encoder_states + (hidden_states, )
            dropout_probability = random.uniform(0, 1)
            if self.training and (dropout_probability < self.encoder_layerdrop):
                # 这一层的输入全部为空
                layer_outputs = (None, None)
            else:
                # 开始判断是否是MoE的对应层，如果是的话要分开写，不是的话直接一块处理就可以
                if idx not in [(i+1) * self.insert_moe_per -1 for i in range(self.encoder_layers // self.insert_moe_per)]:
                    # 不是MoE的对应层的话直接全部一起处理即可
                    layer_outputs = self.pretrained_encoder.layers[idx](
                        hidden_states,
                        attention_mask,
                        layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                        output_attentions=output_attentions)
                else:
                    # 这里对应的是Bart Encoder的部分，如果启用必须要有prompt index支撑
                    if prompt_index is not None:
                        # 如果是MoE的对应层，则要从attention开始分别处理
                        residual = hidden_states
                        hidden_states, attn_weights, _ = self.pretrained_encoder.layers[idx].self_attn(
                            hidden_states=hidden_states,
                            attention_mask=attention_mask,
                            layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                            output_attentions=output_attentions
                        )
                        # attention后的dropout+residual+layernorm
                        hidden_states = F.dropout(hidden_states, p=self.encoder_dropout, training=self.training)
                        hidden_states = residual + hidden_states
                        hidden_states = self.pretrained_encoder.layers[idx].self_attn_layer_norm(hidden_states)

                        # 进行MoE的FFN操作，输出的维度分别是
                        # x的维度 (B, L, d), router_logits的维度是(B * L * head, num_experts), router_logits的维度是 (B * L * head, num_experts)
                        # router label的维度是(B * L * head,)
                        # selected experts的维度是 (B * L * head, k)
                        # 这里就要送到MoE中进行处理了, region_loss就是一个单纯的数
                        if self.args.pretraining:
                            hidden_states, router_logits, router_weights, router_label, selected_experts, region_loss = \
                            self.encoder_moe_blocks[(idx + 1) // self.insert_moe_per - 1](hidden_states, prompt_index,
                                                                                          part_flag='pretraining')
                        else:
                            hidden_states, router_logits, router_weights, router_label, selected_experts, region_loss = self.encoder_moe_blocks[(idx+1) // self.insert_moe_per -1](hidden_states, prompt_index, part_flag='encoder')

                        if hidden_states.dtype == torch.float16 and (
                                torch.isinf(hidden_states).any() or torch.isnan(hidden_states).any()
                        ):
                            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
                            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

                        if output_attentions:
                            layer_outputs = (hidden_states, attn_weights)
                        else:
                            layer_outputs = (hidden_states, )
                        # 这里把后面的所有用列表封装好传吹起了，还有对应的loss
                        # 也就是layer output的第一项是hidden_states,第二项是attention，第三项则是对应的Moe，必须是对应的这两层才可以取出对应的输出
                        if output_moe_states and idx in [(i+1) * self.insert_moe_per - 1 for i in range(self.encoder_layers // self.insert_moe_per)]:
                            layer_outputs += (([router_logits, router_weights, router_label, selected_experts], ),)

                        # 上面这里其实就是为了构造每一层的输出确保和前面的保持一致
                        if self.args.prompt_classification:
                            # 最后一项才是相应的loss
                            encoder_region_loss = encoder_region_loss + (region_loss, )

                    else:
                        # 如果MoE的这一层没有准备prompt index，那就直接输出None, None即可
                        layer_outputs = (None, None)
                        # 这里加continue是为了避免moe导致的layer_outputs为空影响到下一轮的输入
                        continue

                # 把hidden_states取出赋值给下一层的循环
                hidden_states = layer_outputs[0]

            # 把每一层的输出取出
            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1], )

            # 如果本层中含有moe_states，取出对应的内容到外面计算loss，只有对应的两层有这样的输出
            if output_moe_states and idx in [(i+1) * self.insert_moe_per - 1 for i in range(self.encoder_layers // self.insert_moe_per)]:
                encoder_moe_states = encoder_moe_states + layer_outputs[-1]

        # 存最后一层输出的hidden_states
        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states, )

        # 输出相应的结果
        if not return_dict:
            return tuple(v for v in [hidden_states, encoder_states, all_attentions] if v is not None)
        # 最后这里的encoder_states应该是一个Optional[Tuple[Tuple[]]]，外层的Tuple里有两项，分别表示对应MoE层的输出
        # 而这两项里的每一项都包含了四个, router_logits, router_weights, router_label, selected experts
        # 这里我改了这个类新增了这个模型的输出
        # 这里就可以按照索引直接取东西即可
        # hidden_states存储输入以及每一层的输出, last_hidden_states就是最后一层，attentions是每一层的attentions结果
        # moe_states是对应的moe层输出的router_logits和router_weights这一种，是两个tuple，moe_region_loss也是两个tuple
        return BaseModelOutputMoe(
            last_hidden_state=hidden_states, hidden_states=encoder_states, attentions=all_attentions,
            moe_states=encoder_moe_states, moe_region_loss=encoder_region_loss)

    def _del_extra_layer_parameters(self):
        for layer_index in range(self.encoder_layers):
            # 删除初始化后的一系列参数
            if layer_index in [(i + 1) * self.insert_moe_per - 1 for i in range(self.encoder_layers // self.insert_moe_per)]:
                del self.pretrained_encoder.layers[layer_index].fc1
                del self.pretrained_encoder.layers[layer_index].fc2
                del self.pretrained_encoder.layers[layer_index].final_layer_norm
        return None

    def _generate_moe_ffn_parameters(self, pretrained_parameters):
        """从原预训练好的pretrained parameter中获取对应FFN的切分参数，这里pretrained_parameters输入进来的就是一个dict了要注意这一点"""
        ffn_template = ['layers.{}.fc1.weight', 'layers.{}.fc1.bias',
                        'layers.{}.fc2.weight', 'layers.{}.fc2.bias']
        layernorm_template = ['layers.{}.final_layer_norm.weight', 'layers.{}.final_layer_norm.bias']
        # 按照上述的次序依次来存储模型的参数，内层的每一个list里存放的是按顺序切分好的expert的初始化参数
        moe_pretrained_parameters = []
        # 抽出对应每一层的参数
        for i in range(self.encoder_layers // self.insert_moe_per):
            layer_index = (i + 1) * self.insert_moe_per - 1
            cur_ffn_template = [template.format(layer_index) for template in ffn_template]
            cur_layernorm_template = [template.format(layer_index) for template in layernorm_template]
            # 取出对应的参数，分别封装
            pretrained_ffn_parameters = [pretrained_parameters[cur_template] for cur_template in cur_ffn_template]
            pretrained_layernorm_parameters = [pretrained_parameters[cur_template] for cur_template in cur_layernorm_template]
            # 这里有四个元组分别封装的是拆分好的fc1.weight, fc1.bias, fc2.weight, fc2.bias
            # 把上面的参数分别包装好Optional(List[Tuple])
            re_pretrained_ffn_parameters = self._split_and_reinitilization_tensors(pretrained_ffn_parameters)
            # 把这一层对应的layernorm也对应着封装进去，每一个都是对应的tuple
            re_pretrained_ffn_parameters.append(pretrained_layernorm_parameters)
            # 添加到对应的预训练参数中，加到对应的moe参数中
            moe_pretrained_parameters.append(re_pretrained_ffn_parameters)
        # 最后返回的这一个应该是Optional(List[List[Tuple]])，最外层的List存储的是是每一个MoE，内层的MoE代表的MoE中的五个部分，up,down的weight和bias，以及最后的layernorm
        # 最内层的Tuple代表每一个部分被切分成的每一个小块
        return moe_pretrained_parameters

    def _initialize_pretrained_parameters_for_moe(self, moe_blocks, moe_pretrained_parameters):
        """把上述得到的参数进行对应的初始化"""
        for i, (moe_block, moe_pretrained_block_parameter) in enumerate(zip(moe_blocks, moe_pretrained_parameters)):
            for j in range(self.experts_nums):
                # 对每一个专家，取出对应位置的参数
                moe_block.experts[j].intermediate_down.weight.data = moe_pretrained_block_parameter[0][j]
                moe_block.experts[j].intermediate_down.bias.data = moe_pretrained_block_parameter[1][j]
                moe_block.experts[j].intermediate_up.weight.data = moe_pretrained_block_parameter[2][j]
                moe_block.experts[j].intermediate_up.bias.data = moe_pretrained_block_parameter[3][j]
            # 最后的两个layernorm的bias
            moe_block.moe_final_layer_norm.weight.data = moe_pretrained_block_parameter[4][0]
            moe_block.moe_final_layer_norm.weight.bias = moe_pretrained_block_parameter[4][1]

        print('the initialization for moe-bart encoder ffn is done!')
        return None


    def _split_and_reinitilization_tensors(self, parameters_tensor_list):
        """
        切分这一块要区分一些概念，原来的纬度是(4096 * 1024) 和 (1024 * 4096)，由于用了sub_token，所以首先对1024切分成子token的份数，然后确定ffn
        中间层扩张后的大小，然后才是4096要被切分多少份，例如这里sub_token为4，则1024切分成4份，每一份是256，而ffn=4*256 = 1024，所以4096 // 1024 = 4
        一共需要切分成6份
        """
        # 取出里面的每一份Parameter
        for i, parameter in enumerate(parameters_tensor_list):
            if len(parameter.size()) == 1 and parameter.size(0) == 4096:
                """这里处理ffn中up的bias模块"""
                random_indics = torch.randperm(parameter.size(0))
                shuffle_parameter = parameter[random_indics]
                # 对bias来说，它需要copy对应的份数
                shuffle_parameter = shuffle_parameter.repeat(self.experts_nums // (self.encoder_ffn_dim // self.expert_intermediate_size))
                # 对参数进行重新随机初始化
                shuffle_parameter = self._random_renitialization_for_moe(shuffle_parameter, fan_in=1024) + shuffle_parameter
                # 随机加上百分之50的噪声
                shuffle_parameter = torch.split(shuffle_parameter, split_size_or_sections=self.expert_intermediate_size, dim=0)
                parameters_tensor_list[i] = shuffle_parameter

            elif len(parameter.size()) == 2 and parameter.size(0) == 4096:
                """这里处理ffn中up的linear模块"""
                # 首先对行进行切分，4096 // 1024就是4
                random_indics = torch.randperm(parameter.size(0))
                # 这里已经做到了打乱顺序
                shuffle_parameter = parameter[random_indics]
                # 重新随机初始化一部分，随机初始化了50%，其他我们是保持不动的
                shuffle_parameter = self._random_renitialization_for_moe(shuffle_parameter, fan_in=None) + shuffle_parameter
                # 沿着行的维度进行切分，然后在列的维度上再拼接起来
                shuffle_parameter = torch.cat(torch.split(shuffle_parameter, split_size_or_sections=self.expert_intermediate_size, dim=0), dim=1)
                # 沿着列的维度再切成每一个子块，然后得到对应的tuple即可
                shuffle_parameter = torch.split(shuffle_parameter, split_size_or_sections=self.d_model // self.sub_token_head, dim=1)
                parameters_tensor_list[i] = shuffle_parameter

            elif len(parameter.size()) == 1 and parameter.size(0) == 1024:
                """这里处理ffn中down的bias模块"""
                # 首先依然是常规的乱序处理
                random_indics = torch.randperm(parameter.size(0))
                # 打乱顺序
                shuffle_parameter = parameter[random_indics]
                # 然后开始copy对应的倍数
                shuffle_parameter = shuffle_parameter.repeat(self.experts_nums // (self.encoder_ffn_dim // self.expert_intermediate_size))
                # 重新随机初始化一部分
                shuffle_parameter = self._random_renitialization_for_moe(shuffle_parameter, fan_in=4096) + shuffle_parameter
                # copy完毕之后进行常规的split切分
                shuffle_parameter = torch.split(shuffle_parameter, split_size_or_sections=self.d_model // self.sub_token_head, dim=0)
                # 参数存到这一块的模型当中
                parameters_tensor_list[i] = shuffle_parameter

            elif len(parameter.size()) == 2 and parameter.size(0) == 1024:
                # 首先依然是常规的乱序处理
                random_indics = torch.randperm(parameter.size(0))
                # 然后是打乱顺序
                shuffle_parameter = parameter[random_indics]
                # 重新随机初始化一部分
                shuffle_parameter = self._random_renitialization_for_moe(shuffle_parameter, fan_in=None) + shuffle_parameter
                # 然后开始横向切
                shuffle_parameter = torch.cat(torch.split(shuffle_parameter, split_size_or_sections=self.d_model // self.sub_token_head, dim=0), dim=1)
                # 最后再纵向切
                shuffle_parameter = torch.split(shuffle_parameter, split_size_or_sections=self.expert_intermediate_size, dim=1)
                # 参数存储到对应的模块当中
                parameters_tensor_list[i] = shuffle_parameter

        return parameters_tensor_list

    def _random_renitialization_for_moe(self, parameter, fan_in=None):
        """follow qwen2, reinitialize the weights with the probability of 0.5"""
        if len(parameter.size()) == 2:
            # 这里是对weight的权重参数初始化
            reinitialization_parameter = torch.rand_like(parameter)
            parameter_mask = torch.rand_like(reinitialization_parameter) < self.args.reinitialization_ratio 
            nn.init.kaiming_uniform_(reinitialization_parameter, a=math.sqrt(5))
            reinitialization_parameter.requires_grad = False
            reinitialization_parameter[parameter_mask] = torch.tensor(0.0)
            return reinitialization_parameter
        elif len(parameter.size()) == 1:
            # 这里是对bias的权重参数初始化
            reinitialization_parameter = torch.rand_like(parameter)
            parameter_mask = torch.rand_like(reinitialization_parameter) < self.args.reinitialization_ratio 
            fan_in = fan_in
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(reinitialization_parameter, -bound, bound)
            reinitialization_parameter.requires_grad = False
            reinitialization_parameter[parameter_mask] = torch.tensor(0.0)
            return reinitialization_parameter

class MoE_BartDecoder(BartPretrainedModel):

    def __init__(self, config, args, pretrained_decoder):
        super(MoE_BartDecoder, self).__init__(config)

        # common setting file
        self.pretrained_decoder = pretrained_decoder
        self.args = args
        self.config = config

        # the common setting for the original Bart Model
        self.d_model = self.config.d_model   # 1024
        self.decoder_ffn_dim = self.config.decoder_ffn_dim    # 4096
        self.decoder_layers = self.config.decoder_layers      # 这里是12层
        self.embed_scale = math.sqrt(self.d_model) if config.scale_embedding else 1.0   # 1.0
        # self._use_flash_attention_2 = self.config._attn_implementation == "flash_attention_2"  # 这里为False
        # self._use_sdpa = self.config._attn_implementation == "sdpa"
        self.gradient_checkpointing = self.config.gradient_checkpointing
        self.decoder_dropout = self.config.dropout   # 0.1
        self.decoder_layerdrop = self.config.decoder_layerdrop   # 0.0
        self.decoder_activationdrop = self.config.activation_dropout    # 0.1

        # the moe setting
        self.reinitialization = True  # 重新置换切分的FFN
        self.sub_token_head = 4  # 这里根据切分的多头个数，有以下几种选择，多头数可以是2， 4
        self.experts_nums = 16  # 对应的专家个数依次可以是8，16
        self.experts_per_token = 4  # 对应选择的专家个数可以是2， 4
        self.insert_moe_per = 3  # 每三层才插入一个MoE的结构
        self.reinitialize_ratio = 0.5  # consistent with the qwen2-moe
        self.expert_intermediate_size = 1024  # 中间层的维度依次对应为1536， 768
        self.decoder_moe_blocks = nn.ModuleList(
            [MH_MoE_Block(self.config, self.args) for _ in range(self.decoder_layers // self.insert_moe_per)])  # 建两层

        # 初始化encoder中抽取出的预训练参数并初始化到对应的Matrix中
        # 把encoder的模型参数用来生成moe的ffn
        moe_pretrained_parameters = self._generate_moe_ffn_parameters(dict(self.pretrained_decoder.named_parameters()))
        # 将上述做好的参数进行对应的初始化
        self._initialize_pretrained_parameters_for_moe(self.decoder_moe_blocks, moe_pretrained_parameters)

        # 把多余的参数层全面都删除，避免占用内存
        self._del_extra_layer_parameters()

    def forward(
            self,
            input_ids=None,
            attention_mask=None,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            head_mask=None,
            cross_attn_head_mask=None,
            past_key_values=None,
            inputs_embeds=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            output_moe_states=None,   # 主要是存储一系列的router参数，用来在训练阶段计算相应的loss
            **model_kwargs,
    ):
        # 先进行decoder的基本配置
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        # 这里也是一样，主要是为了推理的时候处理单个样本
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")

        # past_key_values_length，统计past_key_value的长度，past_key_values一共有六组(代表六层)，每一组里有四个，分别是self.attention
        # 以及cross-attention的key和value
        past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0

        # 开始进行decoder的词表操作
        if inputs_embeds is None:
            inputs_embeds = self.pretrained_decoder.embed_tokens(input_ids) * self.embed_scale

        # 和past_key_value结合，并考虑decoder中的causal attention特点
        attention_mask = self._prepare_decoder_attention_mask(
            attention_mask, input_shape, inputs_embeds, past_key_values_length
        )

        # expand encoder attention mask，这个是用来做encoder-decoder cross attention的模块
        if encoder_hidden_states is not None and encoder_attention_mask is not None:
            # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
            encoder_attention_mask = _expand_mask(encoder_attention_mask, inputs_embeds.dtype, tgt_len=input_shape[-1])

        # 得到对应的位置
        positions = self.pretrained_decoder.embed_positions(input_shape, past_key_values_length)
        # 进行一开始的表查询和位置嵌入，并做一层相应的layernorm
        hidden_states = inputs_embeds + positions
        hidden_states = self.pretrained_decoder.layernorm_embedding(hidden_states)
        # 这里layernorm之后也有一个dropout，和标准的transformer是一摸一样的
        hidden_states = F.dropout(hidden_states, p=self.decoder_dropout, training=self.training)

        # decoder layers中的一系列存储内容
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        all_cross_attentions = () if (output_attentions and encoder_hidden_states is not None) else None
        next_decoder_cache = () if use_cache else None


        """这里是为MoE指定的一系列配备"""
        # 输出decoder的moe_states
        decoder_moe_states = () if output_moe_states else None  # 这里主要记录 router_logits, router_weights, selected_experts
        # 输出decoder的moe_loss
        decoder_region_loss = () if self.args.prompt_classification else None  # 这里用来记录decoder中的moe的loss的情况
        prompt_index = model_kwargs.get('prompt_index', None)  # 这里记录的是本批次输入样本的prompt_index,本质上是一个List(List)的组合

        # 首先确保head mask和cross attention head mask是对的
        for attn_mask, mask_name in zip([head_mask, cross_attn_head_mask], ["head_mask", "cross_attn_head_mask"]):
            if attn_mask is not None:
                assert attn_mask.size()[0] == (
                    len(self.layers)
                ), f"The `{mask_name}` should be specified for {len(self.layers)} layers, but it is for {head_mask.size()[0]}."

        # 然后开始遍历decoder中的每一层，其中对应的部分要切开来进行处理
        for idx in range(self.decoder_layers):
            # 这里同样先存储对应的每一层的输入
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            # 同理如果dropout layer这里就直接跳过了
            dropout_probability = random.uniform(0, 1)
            if self.training and (dropout_probability < self.decoder_layerdrop):
                continue

            # 这里的past_key_value专门指的是decoder中的，如果有的话将取出
            past_key_value = past_key_values[idx] if past_key_values is not None else None

            # 开始分别处理decoder的每一层
            if idx not in [(i+1) * self.insert_moe_per -1 for i in range(self.decoder_layers // self.insert_moe_per)]:
                # 如果不是moe的对应层则直接调用模块统一处理
                layer_outputs = self.pretrained_decoder.layers[idx](
                    hidden_states,
                    attention_mask=attention_mask,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                    cross_attn_layer_head_mask=(
                        cross_attn_head_mask[idx] if cross_attn_head_mask is not None else None
                    ),
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )
            # 否则说明它在对应的moe层中则要分别处理每一个子模块
            else:
                # 没有对应的prompt_index直接跳出，说明这一块不对
                if prompt_index is None and self.args.moe_decoder:
                    print('something is wrong in moe-decoder, overlooking the prompt index')
                    exit(0)
                else:
                    residual = hidden_states
                    # 这里前两层是进行self_attention的key和value
                    self_attn_past_key_value = past_key_value[:2] if past_key_value is not None else None
                    # 定义残差，准备进行注意力模块和MoE模块
                    hidden_states, self_attn_weights, present_key_value = self.pretrained_decoder.layers[idx].self_attn(
                        hidden_states=hidden_states,
                        past_key_value=self_attn_past_key_value,
                        attention_mask=attention_mask,
                        layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                        output_attentions=output_attentions,
                    )
                    hidden_states = F.dropout(hidden_states, p=self.decoder_dropout, training=self.training)
                    hidden_states = residual + hidden_states
                    hidden_states = self.pretrained_decoder.layers[idx].self_attn_layer_norm(hidden_states)

                    # 然后做cross attention的相应部分
                    cross_attn_present_key_value = None
                    cross_attn_weights = None
                    # 必须要有encoder_hidden_states才能进行cross attention的计算
                    if encoder_hidden_states is not None:
                        residual = hidden_states
                        # 取出past key value中的cross attention算子
                        cross_attn_past_key_value = past_key_value[-2:] if past_key_value is not None else None

                        hidden_states, cross_attn_weights, cross_attn_present_key_value = self.pretrained_decoder.layers[idx].encoder_attn(
                            hidden_states=hidden_states,
                            key_value_states=encoder_hidden_states,
                            attention_mask=encoder_attention_mask,
                            layer_head_mask=(cross_attn_head_mask[idx] if cross_attn_head_mask is not None else None),
                            past_key_value=cross_attn_past_key_value,
                            output_attentions=output_attentions,
                        )

                        hidden_states = F.dropout(hidden_states, p=self.decoder_dropout, training=self.training)
                        hidden_states = residual + hidden_states
                        hidden_states = self.pretrained_decoder.layers[idx].encoder_attn_layer_norm(hidden_states)

                        # 将本次key-value的结果加到之前的，这样下次就可以继续使用了
                        present_key_value = present_key_value + cross_attn_present_key_value
                    # hidden states的维度是[B, L, D], router_logits维度是[B*L*sub_token, expert_num],router_label维度是(B*L*sub_token),selected_experts维度是(B * L*sub_token, k),region loss其实就是一个单一的数
                    # 进行最后MoE的FFN，这里其实encoder和decoder走的是同一个模块里面的，所以encoder改好了，decoder也就改好了，这里先不专注，encoder和decoder里用的是一样的
                    if self.args.pretraining:
                        hidden_states, router_logits, router_weights, router_label, selected_experts, region_loss = \
                        self.decoder_moe_blocks[(idx + 1) // self.insert_moe_per - 1](hidden_states, prompt_index,
                                                                                      part_flag='pretraining')
                    else:
                        hidden_states, router_logits, router_weights, router_label, selected_experts, region_loss = self.decoder_moe_blocks[(idx + 1) // self.insert_moe_per - 1](hidden_states, prompt_index, part_flag='decoder')

                    layer_outputs = (hidden_states, )

                    # 这里是要收集各类的的atteniton weights
                    if output_attentions:
                        layer_outputs += (self_attn_weights, cross_attn_weights)

                    # 把前面的present_key_value传递出去，主要是在inference的时候会被使用到，这一点至关重要
                    if use_cache:
                        layer_outputs += (present_key_value, )

                    # 如果MoE的话在这里加入
                    if output_moe_states and idx in [(i+1) * self.insert_moe_per -1 for i in range(self.decoder_layers // self.insert_moe_per)]:
                        layer_outputs += (([router_logits, router_weights, router_label, selected_experts],), )

                    # 额外加入这一步，来计算相应的loss
                    if self.args.prompt_classification:
                        decoder_region_loss = decoder_region_loss + (region_loss, )

            # 这里同样是取出hidden_states方便延续到下一层中
            hidden_states = layer_outputs[0]

            # 下一轮的encoder生成用到的past key value
            if use_cache:
                next_decoder_cache += (layer_outputs[3 if output_attentions else 1], )

            # 得到的各类注意力权重
            if output_attentions:
                all_self_attns += (layer_outputs[1], )

                # 说明需要进行encoder的cross attention
                if encoder_hidden_states is not None:
                    all_cross_attentions += (layer_outputs[2], )

            # 只要有这个MoE，它就一定是最后一个，确实永远都是取最后一个的
            if output_moe_states and idx in [(i+1) * self.insert_moe_per -1 for i in range(self.decoder_layers // self.insert_moe_per)]:
                decoder_moe_states += layer_outputs[-1]

        # 把最后生成的加进来
        if output_hidden_states:
            all_hidden_states += (hidden_states, )

        # 统一赋值给next_cache
        next_cache = next_decoder_cache if use_cache else None

        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, next_cache, all_hidden_states, all_self_attns, all_cross_attentions]
                if v is not None
            )
        # 这里就是在原来的基础上在最后加了两样东西
        return BaseModelOutputWithPastAndCrossAttentionsMoe(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            cross_attentions=all_cross_attentions,
            moe_states=decoder_moe_states,
            moe_region_loss=decoder_region_loss,
        )

    # 这里主要是考虑到decoder中的causal attention mask以及past_key_value中拓宽的attention mask
    def _prepare_decoder_attention_mask(self, attention_mask, input_shape, inputs_embeds, past_key_values_length):
        # create causal mask
        # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
        combined_attention_mask = None
        if input_shape[-1] > 1:
            combined_attention_mask = _make_causal_mask(
                input_shape, inputs_embeds.dtype, past_key_values_length=past_key_values_length
            ).to(self.device)

        if attention_mask is not None:
            # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
            expanded_attn_mask = _expand_mask(attention_mask, inputs_embeds.dtype, tgt_len=input_shape[-1])
            combined_attention_mask = (
                expanded_attn_mask if combined_attention_mask is None else expanded_attn_mask + combined_attention_mask
            )

        return combined_attention_mask

    def _del_extra_layer_parameters(self):
        for layer_index in range(self.decoder_layers):

            if layer_index in [(i + 1) * self.insert_moe_per - 1 for i in
                               range(self.decoder_layers // self.insert_moe_per)]:
                del self.pretrained_decoder.layers[layer_index].fc1
                del self.pretrained_decoder.layers[layer_index].fc2
                del self.pretrained_decoder.layers[layer_index].final_layer_norm
        return None

    def _generate_moe_ffn_parameters(self, pretrained_parameters):
        """从原预训练好的pretrained parameter中获取对应FFN的切分参数，这里pretrained_parameters输入进来的就是一个dict了要注意这一点"""
        ffn_template = ['layers.{}.fc1.weight', 'layers.{}.fc1.bias',
                        'layers.{}.fc2.weight', 'layers.{}.fc2.bias']
        layernorm_template = ['layers.{}.final_layer_norm.weight', 'layers.{}.final_layer_norm.bias']
        # 按照上述的次序依次来存储模型的参数，内层的每一个list里存放的是按顺序切分好的expert的初始化参数
        moe_pretrained_parameters = []
        # 抽出对应每一层的参数
        for i in range(self.decoder_layers // self.insert_moe_per):
            layer_index = (i + 1) * self.insert_moe_per - 1
            cur_ffn_template = [template.format(layer_index) for template in ffn_template]
            cur_layernorm_template = [template.format(layer_index) for template in layernorm_template]
            # 取出对应的参数，分别封装
            pretrained_ffn_parameters = [pretrained_parameters[cur_template] for cur_template in cur_ffn_template]
            pretrained_layernorm_parameters = [pretrained_parameters[cur_template] for cur_template in
                                               cur_layernorm_template]
            # 这里有四个元组分别封装的是拆分好的fc1.weight, fc1.bias, fc2.weight, fc2.bias
            # 把上面的参数分别包装好
            re_pretrained_ffn_parameters = self._split_and_reinitilization_tensors(pretrained_ffn_parameters)
            # 把这一层对应的layernorm也对应着封装进去，每一个都是对应的tuple
            re_pretrained_ffn_parameters.append(pretrained_layernorm_parameters)
            # 添加到对应的预训练参数中，加到对应的moe参数中
            moe_pretrained_parameters.append(re_pretrained_ffn_parameters)

        return moe_pretrained_parameters

    def _initialize_pretrained_parameters_for_moe(self, moe_blocks, moe_pretrained_parameters):
        """把上述得到的参数进行对应的初始化"""
        for i, (moe_block, moe_pretrained_block_parameter) in enumerate(zip(moe_blocks, moe_pretrained_parameters)):
            for j in range(self.experts_nums):
                # 对每一个专家，取出对应位置的参数
                moe_block.experts[j].intermediate_down.weight.data = moe_pretrained_block_parameter[0][j]
                moe_block.experts[j].intermediate_down.bias.data = moe_pretrained_block_parameter[1][j]
                moe_block.experts[j].intermediate_up.weight.data = moe_pretrained_block_parameter[2][j]
                moe_block.experts[j].intermediate_up.bias.data = moe_pretrained_block_parameter[3][j]
            # 最后的两个layernorm的bias
            moe_block.moe_final_layer_norm.weight.data = moe_pretrained_block_parameter[4][0]
            moe_block.moe_final_layer_norm.weight.bias = moe_pretrained_block_parameter[4][1]

        print('the initialization for moe-bart decoder ffn is done!')
        return None

    def _split_and_reinitilization_tensors(self, parameters_tensor_list):
        """
        切分这一块要区分一些概念，原来的纬度是(4096 * 1024) 和 (1024 * 4096)，由于用了sub_token，所以首先对1024切分成子token的份数，然后确定ffn
        中间层扩张后的大小，然后才是4096要被切分多少份，例如这里sub_token为4，则1024切分成4份，每一份是256，而ffn=4*256 = 1024，所以4096 // 1024 = 4
        一共需要切分成6份
        """
        # 取出里面的每一份Parameter
        for i, parameter in enumerate(parameters_tensor_list):
            if len(parameter.size()) == 1 and parameter.size(0) == 4096:
                """这里处理ffn中up的bias模块"""
                random_indics = torch.randperm(parameter.size(0))
                shuffle_parameter = parameter[random_indics]
                # 对bias来说，它需要copy对应的份数
                shuffle_parameter = shuffle_parameter.repeat(
                    self.experts_nums // (self.decoder_ffn_dim // self.expert_intermediate_size))
                # 对参数进行重新随机初始化
                shuffle_parameter = self._random_renitialization_for_moe(shuffle_parameter, fan_in=1024) + shuffle_parameter
                # 随机加上百分之50的噪声
                shuffle_parameter = torch.split(shuffle_parameter, split_size_or_sections=self.expert_intermediate_size, dim=0)
                parameters_tensor_list[i] = shuffle_parameter

            elif len(parameter.size()) == 2 and parameter.size(0) == 4096:
                """这里处理ffn中up的linear模块"""
                # 首先对行进行切分，4096 // 1024就是4
                random_indics = torch.randperm(parameter.size(0))
                # 这里已经做到了打乱顺序
                shuffle_parameter = parameter[random_indics]
                # 重新随机初始化一部分
                shuffle_parameter = self._random_renitialization_for_moe(shuffle_parameter, fan_in=None) + shuffle_parameter
                # 沿着行的维度进行切分，然后在列的维度上再拼接起来
                shuffle_parameter = torch.cat(
                    torch.split(shuffle_parameter, split_size_or_sections=self.expert_intermediate_size, dim=0), dim=1)
                # 沿着列的维度再切成每一个子块，然后得到对应的tuple即可
                shuffle_parameter = torch.split(shuffle_parameter, split_size_or_sections=self.d_model // self.sub_token_head, dim=1)
                parameters_tensor_list[i] = shuffle_parameter

            elif len(parameter.size()) == 1 and parameter.size(0) == 1024:
                """这里处理ffn中down的bias模块"""
                # 首先依然是常规的乱序处理
                random_indics = torch.randperm(parameter.size(0))
                # 打乱顺序
                shuffle_parameter = parameter[random_indics]
                # 然后开始copy对应的倍数
                shuffle_parameter = shuffle_parameter.repeat(self.experts_nums // (self.decoder_ffn_dim // self.expert_intermediate_size))
                # 重新随机初始化一部分
                shuffle_parameter = self._random_renitialization_for_moe(shuffle_parameter, fan_in=4096) + shuffle_parameter
                # copy完毕之后进行常规的split切分
                shuffle_parameter = torch.split(shuffle_parameter, split_size_or_sections=self.d_model // self.sub_token_head, dim=0)
                # 参数存到这一块的模型当中
                parameters_tensor_list[i] = shuffle_parameter

            elif len(parameter.size()) == 2 and parameter.size(0) == 1024:
                # 首先依然是常规的乱序处理
                random_indics = torch.randperm(parameter.size(0))
                # 然后是打乱顺序
                shuffle_parameter = parameter[random_indics]
                # 重新随机初始化一部分
                shuffle_parameter = self._random_renitialization_for_moe(shuffle_parameter, fan_in=None) + shuffle_parameter
                # 然后开始横向切
                shuffle_parameter = torch.cat(
                    torch.split(shuffle_parameter, split_size_or_sections=self.d_model // self.sub_token_head, dim=0), dim=1)
                # 最后再纵向切
                shuffle_parameter = torch.split(shuffle_parameter, split_size_or_sections=self.expert_intermediate_size, dim=1)
                # 参数存储到对应的模块当中
                parameters_tensor_list[i] = shuffle_parameter

        return parameters_tensor_list

    def _random_renitialization_for_moe(self, parameter, fan_in=None):
        """follow qwen2, reinitialize the weights with the probability of 0.5"""
        if len(parameter.size()) == 2:
            # 这里是对weight的权重参数初始化
            reinitialization_parameter = torch.rand_like(parameter)
            parameter_mask = torch.rand_like(reinitialization_parameter) < self.args.reinitialization_ratio 
            nn.init.kaiming_uniform_(reinitialization_parameter, a=math.sqrt(5))
            reinitialization_parameter.requires_grad = False
            reinitialization_parameter[parameter_mask] = torch.tensor(0.0)
            return reinitialization_parameter
        elif len(parameter.size()) == 1:
            # 这里是对bias的权重参数初始化
            reinitialization_parameter = torch.rand_like(parameter)
            parameter_mask = torch.rand_like(reinitialization_parameter) < self.args.reinitialization_ratio
            fan_in = fan_in
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(reinitialization_parameter, -bound, bound)
            reinitialization_parameter.requires_grad = False
            reinitialization_parameter[parameter_mask] = torch.tensor(0.0)
            return reinitialization_parameter

# 修改这个Bart模型来适配上面的模型
class MoE_Bart_large(BartPretrainedModel):

    def __init__(self, config, args):
        super(MoE_Bart_large, self).__init__(config)
        # the configuration
        self.args = args
        self.config = config
        # load the original model
        self.pretrained_model = BartForConditionalGeneration.from_pretrained(self.args.model)

        # 分别定义它的encoder和decoder模型，这里定义了16个专家可以保持不变
        self.experts_num = 16
        if self.args.moe_encoder:
            self.encoder = MoE_BartEncoder(self.config, self.args, self.pretrained_model.model.encoder)
        else:
            self.encoder = self.pretrained_model.model.encoder

        if self.args.moe_decoder:
            self.decoder = MoE_BartDecoder(self.config, self.args, self.pretrained_model.model.decoder)
        else:
            self.decoder = self.pretrained_model.model.decoder

    # 返回自己全新定义好的encoder和decoder
    def get_encoder(self):
        return self.encoder

    def get_decoder(self):
        return self.decoder

    # 直接调用bart里的方法对embedding进行resize即可,调整的是里面对应的模型
    def resize_token_embeddings(self, new_num_tokens: int) -> nn.Embedding:
        new_embeddings = self.pretrained_model.resize_token_embeddings(new_num_tokens)
        return new_embeddings

    def get_output_embeddings(self):
        return self.pretrained_model.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.pretrained_model.lm_head = new_embeddings

    # 这里要重写一个准备input_ids的
    def prepare_inputs_for_generation(self, decoder_input_ids, past=None, attention_mask=None, head_mask=None,
                                      decoder_head_mask=None, cross_attn_head_mask=None, use_cache=None,
                                      encoder_outputs=None, **kwargs):
        if past is not None:
            decoder_input_ids = decoder_input_ids[:, -1:]

        return {
            "input_ids": None,  # encoder_outputs is defined. input_ids not needed,
            "encoder_outputs": encoder_outputs,
            "past_key_values": past,
            "decoder_input_ids": decoder_input_ids,
            "attention_mask": attention_mask,
            "head_mask": head_mask,
            "decoder_head_mask": decoder_head_mask,
            "cross_attn_head_mask": cross_attn_head_mask,
            "use_cache": use_cache,  # change this to avoid caching (presumably for debugging)
        }

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            # cached cross_attention states don't have to be reordered -> they are always the same
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past[:2])
                + layer_past[2:],
            )
        return reordered_past

    # 从这里重写自己的forward函数
    def forward(
            self,
            input_ids: torch.LongTensor = None,  # encoder端口输入的input_id
            prompt_index: Tuple[List[List[int]]] = None,  # 用于指定prompt的位置，方便进行moe的专家分配，并且这里应该是两个prompt index，一个用于encoder，一个用于decoder
            attention_mask: Optional[torch.Tensor] = None, # (Optional) encoder端输入的attention mask
            decoder_input_ids: Optional[torch.LongTensor] = None,  # (Optional) decoder端输入的input id
            decoder_attention_mask: Optional[torch.LongTensor] = None,  # (Optional) decoder端输入的attention mask
            head_mask: Optional[torch.Tensor] = None,  # (Optional) encoder端的head mask
            decoder_head_mask: Optional[torch.Tensor] = None,  # (Optional) decoder端的head mask
            cross_attn_head_mask: Optional[torch.Tensor] = None,  # (Optional) cross attention的mask
            encoder_outputs: Optional[List[torch.FloatTensor]] = None,  # (Optional) encoder端的输出
            past_key_values: Optional[List[torch.FloatTensor]] = None,  # (Optional) decoder的past key value前缀
            inputs_embeds: Optional[List[torch.FloatTensor]] = None, # (Optional), encoder端跳过look up table的输入
            decoder_inputs_embeds: Optional[List[torch.FloatTensor]] = None, # (Optional), decoder端跳过look up table的输入
            labels: Optional[torch.LongTensor] = None,  # (Optional), 用于计算masked language generation的标签
            use_cache: Optional[bool] = None, # (Optional), 是否需要返回下一步计算的past key value
            output_attentions: Optional[bool] = None,  # (Optional), 是否需要输出最后的attention
            output_hidden_states: Optional[bool] = None,  # (Optional), 是否输出最后的hidden_states
            output_moe_states: Optional[bool] = None,   #  (Optional), 是否返回MoE的router中的一系列运算过程
            return_moe_loss: Optional[bool] = None,    # (Optional), 是否返回MoE在进行encoder和decoder时router过程导致的一系列损失
            return_dict: Optional[bool] = None,  # 是否以字典的形式返回相应的结果
    ):

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # 如果decoder_id为NUll，则将labels作为decoder的输入进行常规语言模型的训练
        if labels is not None:
            if decoder_input_ids is None:
                decoder_input_ids = shift_tokens_right(
                    labels, self.config.pad_token_id, self.config.decoder_start_token_id
                )

        # 下面开始是Bart Model里的东西
        # 然后观测Bart模型中相应的输入和输出是怎么写的
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = shift_tokens_right(
                input_ids, self.config.pad_token_id, self.config.decoder_start_token_id
            )

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # 是否要输出moe的状态，决策是否要输出moe的states，主要是包括了一系列用来计算router方式loss的一些必需品
        output_moe_states = output_moe_states if output_moe_states is not None else self.args.output_moe_states

        # 先过模型的encoder，过完encoder之后其实可以直接按照类的取属性方法取出里面相应的值
        if encoder_outputs is None:
            # 第一份是encoder的prompt index，这里就包含了encoder_moe_states了，这里我们主动调用forward函数

            if self.args.moe_encoder:
                """
                这里如果是自己的encoder，那么我们输出的部分是进行了相应的改写的，具体来说包括了
                [0]: last_hidden_states,
                [1]: hidden_states
                [2]: attentions
                [3]: moe encoder states
                [4]: moe encoder region loss
                """
                # 这里的训练和测试是同步的，因为encoder根本不需要one by one
                encoder_outputs = self.encoder.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    head_mask=head_mask,
                    inputs_embeds=inputs_embeds,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    output_moe_states=output_moe_states,
                    return_dict=return_dict,
                    # 这里已经把encoder的prompt_index输入进去了，这里面就已经分别包含了encoder和decoder各自的prompt
                    prompt_index=prompt_index[0])
            else:
                # 否则它输出的就是正常的MoE输出的部分，这一个部分其实不会怎么用到
                """
                输出的encoder_outputs包含的内容有
                [0]: last_hidden_states,
                [1]: hidden_states
                [2]: attentions
                """
                encoder_outputs = self.encoder.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    head_mask=head_mask,
                    inputs_embeds=inputs_embeds,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict)

        if self.args.moe_decoder:
            # 这里的训练和测试是不同步的，需要拆开来one by one的看
            # 这里也包含了decoder_moe_states
            """
            如果是自己的decoder，则要对输出进行一系列的改写
            [0]: last_hidden_state
            [1]: past_key_values (包含了四项)
            [2]: hidden_states
            [3]: attentions
            [5]: cross_attentions
            [6]: moe_decoder_states
            [7]: moe_decoder_region_loss
            """
            decoder_outputs = self.decoder.forward(
                input_ids=decoder_input_ids,
                attention_mask=decoder_attention_mask,
                encoder_hidden_states=encoder_outputs[0],
                encoder_attention_mask=attention_mask,
                head_mask=decoder_head_mask,
                cross_attn_head_mask=cross_attn_head_mask,
                past_key_values=past_key_values,
                inputs_embeds=decoder_inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                # 输出MoE对应的states
                output_moe_states=output_moe_states,
                return_dict=return_dict,
                # 这里也已经把decoder的prompt_index输入进去了，分别包含了encoder和decoder各自的prompt，这里要尤其注意，输入的prompt只会包含两部分的东西，一个是encoder的prompt_index，一个是Decoder的prompt_index
                prompt_index=prompt_index[1])
        else:
            # 正常的decoder会输出的相应的东西
            """
            [0]: last_hidden_state
            [1]: past_key_values (包含了四项)
            [2]: hidden_states
            [3]: attentions
            [5]: cross_attentions
            """
            decoder_outputs = self.decoder.forward(
                input_ids=decoder_input_ids,
                attention_mask=decoder_attention_mask,
                encoder_hidden_states=encoder_outputs[0],
                encoder_attention_mask=attention_mask,
                head_mask=decoder_head_mask,
                cross_attn_head_mask=cross_attn_head_mask,
                past_key_values=past_key_values,
                inputs_embeds=decoder_inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict)

        # 这里要把所有的输出全部都整合到一起
        outputs = Seq2SeqModelOutputMoe(
            # 前面都是一样的，这里，这里只需要划分不同的moe可能decoder的输出不同即可
            last_hidden_state=decoder_outputs.last_hidden_state,
            past_key_values=decoder_outputs.past_key_values,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
            # 这里直接把moe states给合并起来，同样也是一个Optional[Tuple[Tuple]],外层的tuple代表的是moe的某一层的输出参数，内层的tuple代表的是这一层的具体参数
            # 分别encoder中两层的moe输出以及decoder两层的moe输出
            moe_states=None if not self.training else (encoder_outputs.moe_states + decoder_outputs.moe_states if self.args.moe_decoder and decoder_outputs.moe_states else (encoder_outputs.moe_states if self.args.moe_encoder and encoder_outputs.moe_states else None)),
            # 是一个Optional[Tuple]，tuple中的每一层代表的是该层对应的moe的相应loss
            moe_region_loss=None if not self.training else (encoder_outputs.moe_region_loss + decoder_outputs.moe_region_loss if self.args.moe_decoder and decoder_outputs.moe_region_loss else (encoder_outputs.moe_region_loss if self.args.moe_encoder and encoder_outputs.moe_region_loss else None))
            # 把对应的moe loss都放到一起
            )

        # 这里就和之前是保持一致的
        lm_logits = self.pretrained_model.lm_head(outputs[0]) + self.pretrained_model.final_logits_bias
        masked_lm_loss = None
        if labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss()
            masked_lm_loss = loss_fct(lm_logits.view(-1, self.config.vocab_size), labels.view(-1))

        # here we process the loss for the router of moe
        if return_moe_loss:
            # 本质是一个tuple, tuple里包含了四个数，每一个数字都是encoder或者decoder一层的分类损失
            if outputs.moe_region_loss is not None:
                moe_region_loss = torch.stack(outputs.moe_region_loss)
            else:
                moe_region_loss = None
            if outputs.moe_states is not None:
            # 是一个(3, 4)的tensor或者是(3,2)的tensor，代表第几个encoder/decoder里的after, vague, before的load balance，分别计算每一层的balance loss
                moe_load_balance_loss = self._correct_compute_load_balance_loss(outputs.moe_states, device=lm_logits.device)
            if outputs.moe_states is not None:
            # 是一个(3, 4)的tensor或者是(3,2)的tensor,代表几个encoder/decoder的after, vague, before的router-z loss
                moe_router_z_loss = self._compute_router_z_loss(outputs.moe_states, device=lm_logits.device)
        if not return_dict:
            output = (lm_logits,) + outputs[1:]
            # 对应的mask整理
            return ((masked_lm_loss,) + output) if masked_lm_loss is not None else output

        return Seq2SeqLMOutputMoe(
            loss=masked_lm_loss,   # 它是有可能为空的，为空的话根本就索引不到它
            logits=lm_logits,
            past_key_values=outputs.past_key_values,
            decoder_hidden_states=outputs.decoder_hidden_states,
            decoder_attentions=outputs.decoder_attentions,
            cross_attentions=outputs.cross_attentions,
            encoder_last_hidden_state=outputs.encoder_last_hidden_state,
            encoder_hidden_states=outputs.encoder_hidden_states,
            encoder_attentions=outputs.encoder_attentions,
            # 这里把对应的loss作为最后一项额外的返回出去即可
            moe_loss=(moe_region_loss, moe_load_balance_loss, moe_router_z_loss) if return_moe_loss else None)

    def _correct_compute_load_balance_loss(self, moe_states, device):
        """
        这里是纠正过后的load balance loss计算，先将数据区分到不同的区域，然后进行相应的划分计算
        moe_states: Optional[Tuple[Tuple]]，外层的Tuple包含四项，分别是encoder中的两层MoE和decoder中两层MoE的路由结果输出
        内层的tuple包含下面的四项
        router_logits: (B * L * head, num_experts)
        router_weights: (B * L * head, expert_nums)
        router label: (B * L * head, 1)
        selected_experts: (B * L * head, k)
        选择after，标签为0，选择vague，标签为1，选择before，标签为2
        """
        all_layers_after_balance_loss = []
        all_layers_vague_balance_loss = []
        all_layers_before_balance_loss = []
        # 这里开始遍历每一层的temporal of expert输出，这是合理的
        for layer_moe_states in moe_states:
            # router_logits维度是(B * L * sub_token, experts_num), router_weights维度是(B * L * sub_token, experts_num), router_label的维度是(B * L * sub_token,), seletced_experts的维度是(B * L * sub_token, topk)
            router_logits, router_weights, router_label, selected_experts = layer_moe_states
            # 取出每一层对应的label应该选什么，选择对应应该被选的指标
            after_count = torch.sum(router_label == 0)
            vague_count = torch.sum(router_label == 1)  # 包括了<eoe>的，这里如果batch为32的话，<eoe>会稳定的提供192个token，比例还是近似1:2:4的
            before_count = torch.sum(router_label == 2)
            """分区域开始计算不同expert的loss"""
            after_balance_loss, vague_balance_loss, before_balance_loss = torch.tensor(0.0).to(device), torch.tensor(0.0).to(device), torch.tensor(0.0).to(device)
            for region_flag in ['after', 'vague', 'before']:
                # 首先从after的标签数据开始计算，确保after的标签数据是不为0的
                if region_flag == 'after' and after_count != 0:
                    # after标签只涉及到前面八个专家的loss计算
                    for i in range(8):
                        # 选出为after标签的数据判断索引等于第i个专家，得到相应的f_i，也就是每一个专家被选择的频次
                        f_i = torch.sum(selected_experts[router_label == 0] == i) * 8 / after_count / 4
                        # 选出为after标签的数据判断索引等于，将概率全部加起来之后选择第i个专家得到相应的概率总和
                        p_i = torch.sum(router_weights[router_label == 0], dim=0)[i] / after_count
                        # 计算对应的after balance loss，这里要乘以8是因为after可调用的专家总数就是这么多，在after这里就把所有的专家给计算完成了
                        after_balance_loss += f_i * p_i
                elif region_flag == 'vague' and vague_count != 0:
                    # vague标签只涉及到中间的6个专家的loss计算
                    for i in range(2, 8):
                        # 选出为vague标签的数据判断索引等于第i个专家，得到对应的f_i，也就是每一个专家被选择的频次
                        f_i = torch.sum(selected_experts[router_label == 1] == i) * 6 / vague_count / 4
                        # 选出为vague标签的数据判断索引等于，将概率全部加起来之后选择第i个专家得到相应的概率总和
                        p_i = torch.sum(router_weights[router_label == 1], dim=0)[i] / vague_count
                        # 计算对应的vague balance loss
                        vague_balance_loss += f_i * p_i
                elif region_flag == 'before' and before_count != 0:
                    # before标签只涉及到后面的14个专家的loss计算
                    for i in range(2, 16):
                        # 选出为before标签的数据判断索引等于第i个专家，得到对应的f_i，也就是每一个专家被选择的频次
                        f_i = torch.sum(selected_experts[router_label == 2] == i) * 14 / before_count / 4
                        # 选出为before标签的数据判断索引等于，将概率全部加起来之后选择第i个专家得到相应的概率总和
                        p_i = torch.sum(router_weights[router_label == 2], dim=0)[i] / before_count
                        # 计算对应的before balance loss，before这里可以调用14个专家
                        before_balance_loss += f_i * p_i

            all_layers_after_balance_loss.append(after_balance_loss)
            all_layers_vague_balance_loss.append(vague_balance_loss)
            all_layers_before_balance_loss.append(before_balance_loss)

        all_layers_after_balance_loss = torch.stack(all_layers_after_balance_loss)
        all_layers_vague_balance_loss = torch.stack(all_layers_vague_balance_loss)
        all_layers_before_balance_loss = torch.stack(all_layers_before_balance_loss)

        return torch.stack((all_layers_after_balance_loss, all_layers_vague_balance_loss, all_layers_before_balance_loss), dim=0)


    def _compute_load_balance_loss(self, moe_states, device):
        """
        moe_states: Optional[Tuple[Tuple]]，外层的Tuple包含四项，分别是encoder中的两层MoE和decoder中两层MoE的路由结果输出
        内层的tuple包含下面的四项
        router_logits: (B * L * head, num_experts)
        router_weights: (B * L * head, expert_nums)
        router label: (B * L * head, 1)
        selected_experts: (B * L * head, k)
        选择after，标签为0，选择vague，标签为1，选择before，标签为2
        """
        all_layers_after_balance_loss = []
        all_layers_vague_balance_loss = []
        all_layers_before_balance_loss = []
        # 这里开始遍历每一层的输出，这是合理的
        for layer_moe_states in moe_states:
            # 取出每一层的有用物品
            # router_logits维度是(B * L * sub_token, experts_num), router_weights维度是(B * L * sub_token, experts_num), router_label的维度是(B * L * sub_token,), seletced_experts的维度是(B * L * sub_token, topk)
            router_logits, router_weights, router_label, selected_experts = layer_moe_states
            # 取出每一层对应的label应该选什么，选择对应应该被选的指标
            after_count = torch.sum(router_label == 0)
            vague_count = torch.sum(router_label == 1)    # 包括了<eoe>的，这里如果batch为32的话，<eoe>会稳定的提供192个token，比例还是近似1:2:4的
            before_count = torch.sum(router_label == 2)
            # 准备分别计算不同的loss
            after_balance_loss, vague_balance_loss, before_balance_loss = torch.tensor(0.0).to(device), torch.tensor(0.0).to(device), torch.tensor(0.0).to(device)
            # 这里遍历并求和了每一层专家在这里的所有loss
            for i in range(self.experts_num):
                # 用于计算after对应的routing experts，分别计算这些对应的loss
                if i >= 0 and i < 2 and after_count != 0:
                    # router_label为0说明选择的是after，从这里面选出选中第i个experts再除以总数
                    f_i = torch.sum(selected_experts[router_label == 0] == i) / after_count
                    # router_label为0说明选择的是after，从这里面选出第i个experts再除以总数
                    p_i = torch.sum(router_weights[router_label == 0], dim=0)[i] / after_count
                    # 算对应的after balance loss
                    after_balance_loss += f_i * p_i * 2   # 这里操作的是每一类的专家的个数
                elif i >= 2 and i < 8 and vague_count != 0:
                    # 下面的以此类推
                    f_i = torch.sum(selected_experts[router_label == 1] == i) / vague_count
                    p_i = torch.sum(router_weights[router_label == 1], dim=0)[i] / vague_count
                    vague_balance_loss += f_i * p_i * 6   # 这里操作的是每一类的专家的个数
                elif i >= 8 and before_count != 0:
                    # 这里也是以此类推
                    f_i = torch.sum(selected_experts[router_label == 2] == i) / before_count
                    p_i = torch.sum(router_weights[router_label == 2], dim=0)[i] / before_count
                    before_balance_loss += f_i * p_i * 8  # 这里操作的是每一类的专家的个数

            # 得到总体的，每一层有3个loss，一共有4或者是2层，这里每一个都是一个list，里面包含了四个数，每一个列表代表<before>/<after>/<vague>的专家在所有层的loss
            all_layers_after_balance_loss.append(after_balance_loss)
            all_layers_vague_balance_loss.append(vague_balance_loss)   # 这里其实也说明在训练的早期，vague的初期分配是极其不均匀的
            all_layers_before_balance_loss.append(before_balance_loss)
            # 叠加起来返回的是一个4*3或者是2*3的tensor
        all_layers_after_balance_loss = torch.stack(all_layers_after_balance_loss)
        all_layers_vague_balance_loss = torch.stack(all_layers_vague_balance_loss)
        all_layers_before_balance_loss = torch.stack(all_layers_before_balance_loss)
        return torch.stack((all_layers_after_balance_loss, all_layers_vague_balance_loss, all_layers_before_balance_loss), dim=0)

    def _compute_router_z_loss(self, moe_states, device):
        """
        moe_states: Optional[Tuple[Tuple]]，外层的Tuple包含四项，分别是encoder中的两层MoE和decoder中两层MoE的路由结果输出
        内层的tuple包含下面的四项
        router_logits: (B * L * head, num_experts)
        router_weights: (B * L * head, expert_nums)
        router label: (B * L * head, 1)
        selected_experts: (B * L * head, k)
        选择after，标签为0，选择vague，标签为1，选择before，标签为2
        """
        all_layers_after_router_loss = []
        all_layers_vague_router_loss = []
        all_layers_before_router_loss = []
        for layer_moe_states in moe_states:
            router_logits, router_weights, router_label, selected_experts = layer_moe_states
            after_count = torch.sum(router_label == 0)
            vague_count = torch.sum(router_label == 1)
            before_count = torch.sum(router_label == 2)
            exp_router_logits = torch.exp(router_logits)
            after_router_loss, vague_router_loss, before_router_loss = torch.tensor(0.0).to(device), torch.tensor(0.0).to(device), torch.tensor(0.0).to(device)
            # 这里其实已经自动实现了数据的分批计算了
            if after_count != 0:
                after_router_loss += torch.sum(torch.pow(torch.log(torch.sum(exp_router_logits[router_label == 0], dim=1)), 2)) / after_count
            if vague_count != 0:
                vague_router_loss += torch.sum(torch.pow(torch.log(torch.sum(exp_router_logits[router_label == 1], dim=1)), 2)) / vague_count
            if before_count != 0:
                before_router_loss += torch.sum(torch.pow(torch.log(torch.sum(exp_router_logits[router_label == 2], dim=1)), 2)) / before_count

            # 这里同样也是加入的是每一层的loss，一共有四层
            all_layers_after_router_loss.append(after_router_loss)
            all_layers_vague_router_loss.append(vague_router_loss)
            all_layers_before_router_loss.append(before_router_loss)

        all_layers_after_router_loss = torch.stack(all_layers_after_router_loss)
        all_layers_vague_router_loss = torch.stack(all_layers_vague_router_loss)
        all_layers_before_router_loss = torch.stack(all_layers_before_router_loss)

        # 叠加起来也是一个3*4的tensor
        return torch.stack((all_layers_after_router_loss, all_layers_vague_router_loss, all_layers_before_router_loss), dim=0)
