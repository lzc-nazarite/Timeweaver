"""
This file is computing all metrics for storyline and story
"""
from tqdm import tqdm
import string
from collections import Counter
import json
import spacy
import os
import torch
import nltk
import random
import numpy as np
from torch.utils.data import TensorDataset, DataLoader, SequentialSampler
from nlgeval import NLGEval
import argparse
import nltk

# nlp = spacy.load('en_core_web_sm')
# nltk_ana = nltk.data.load('tokenizers/punkt/english.pickle')

def cal_distinct(ngrams):
    """
    :param ngrams: 输入的是一个列表
    :return: 返回当前sentence的ngrams的重复程度
    """
    return len(set(ngrams)) / float(len(ngrams))


def contains_repeat(ngrams):
    """
    :param ngrams: 输入的是一个列表，里面包含当前句子中所有的ngrams
    :return: 返回标记，判断是否有重复的ngrams
    """
    # 无重复标记则返回False，否则返回True
    return False if len(set(ngrams)) == len(ngrams) else True


def sep_output_sents(output):
    return nltk.tokenize.sent_tokenize(output)

def collect_all_ngrams_try(sents, n=4):
    """收集它的n元组"""
    ngrams = []
    tokens = sents.split(' ')
    if len(tokens) >= n:
        for i in range(len(tokens)-n+1):
            ngrams.append(' '.join(tokens[i:i+n]))
    return ngrams

def collect_all_ngrams_flatten(sents, n=4):
    ngrams = []
    sent = ' '.join(sents)
    tokens = sent.split(' ')
    if len(tokens) >=4 :
        for i in range(len(tokens)-n+1):
            ngrams.append(' '.join(tokens[i:i+n]))
    return ngrams

def collect_all_ngrams(sents, n=4):
    """收集它的n元组"""
    ngrams = []
    for sent in sents:
        # 切分成不同的词汇，手机它的n元组
        tokens = sent.split(' ')
        if len(tokens) >= n:
            for i in range(len(tokens)-n+1):
                ngrams.append(' '.join(tokens[i:i+n]))
    return ngrams

def compute_distinct_ratio_story(file_path):
    """计算故事局部的distinct ratio"""
    story_data = json.load(open(file_path, 'r'))
    tgrams, fgrams = Counter(), Counter()
    print('computing the local distinct ratio for {} story in {} file'.format(len(story_data), file_path))
    for sample_story_data in tqdm(story_data):
        # 先分句子
        sentences = nltk.sent_tokenize(sample_story_data)
        # 然后对句子中进行分词，并且把标点符号作为一个单独的标记，记录它的ngram
        tokenized_sentences = [nltk.word_tokenize(sentence) for sentence in sentences]
        tokenized_sentences = [[word.lower() for word in tokens] for tokens in tokenized_sentences]
        # 计算三元组和四元组
        for tokens in tokenized_sentences:
            tgrams.update(list(nltk.ngrams(tokens, 3)))
            fgrams.update(list(nltk.ngrams(tokens, 4)))
    # 统计三元组和四元组构成的distinction分数
    print('>' * 89)
    print('Total 3 Grams: {}, Distinct 3 Grams Ratio: {}'.format(len(tgrams), (len(tgrams) / sum(tgrams.values())) * 100))
    print('>' * 89)
    print('Total 4 Grams: {}, Distinct 4 Grams Ratio: {}'.format(len(fgrams), (len(fgrams) / sum(fgrams.values())) * 100))


def compute_mt_metric(pred_path, gold_path, wp=False):
    """得到生成的故事在机器翻译上的常用指标，这个是按照测试集上的标准进行测验的，不用管"""
    pred = json.load(open(pred_path, 'r'))
    gold_dataset = json.load(open(gold_path, 'r'))
    if wp:
        gold = [(' '.join(gold_example['story'])).lower() for gold_example in gold_dataset]
    else:
        gold = [example['story'].lower() for example in gold_dataset]
    token_len, pred_to_eval, gold_to_eval = [], [], []
    missing_counter = 0
    print('computing the mt metric for {} stories in {} file'.format(len(pred), pred_path))
    for i, (sample_pred, sample_gold) in enumerate(zip(pred, gold)):
        token_len.append(len(sample_pred.split(' ')))
        sents = sep_output_sents(sample_pred)
        golds = sep_output_sents(sample_gold)

        if len(sents) == 1 or len(golds) == 1:
            missing_counter += 1
            continue
        if wp:
            pred_to_eval.append(sample_pred)
            start = 0
        else:
            pred_to_eval.append(' '.join(sents[1:]))
            start = 1
        gold_to_eval.append(' '.join(golds[start:]))

    print('start evaluating ...')
    nlgeval = NLGEval(no_skipthoughts=True, no_glove=True)
    metrics_dict = nlgeval.compute_metrics([gold_to_eval], pred_to_eval)
    print('>' * 89)
    print(metrics_dict)

def sum_num_list(number_list):
    sum = 0
    for num in number_list:
        sum = sum + num
    return sum

# 这个也重新自己统计一遍
def compute_repeat(pred_path, wp=False):
    pred = json.load(open(pred_path, 'r'))
    repeat_f = [[] for _ in range(4)]
    whole_token_len = []
    for i, sample_pred in enumerate(pred):
        # 和上面一样，先分句后分词，统一的计算词的个数，但是保留了标点符号的个数，为了和原文保持一致
        whole_token_len.append(len(sample_pred.split(' ')))
        sentences = nltk.sent_tokenize(sample_pred)
        tokenized_sentences = [nltk.word_tokenize(sentence) for sentence in sentences]
        tokenized_sentences = [[word.lower() for word in tokens] for tokens in tokenized_sentences]
        if wp:
            start = 0
        else:
            start = 1
        for j in range(4):
            ngrams = []
            for tokens in tokenized_sentences[start:]:
                ngrams.extend(list(nltk.ngrams(tokens, j+1)))
            repeat_f[j].append(contains_repeat(ngrams))

    print('computing the repeat metric for {} story in {} file'.format(len(pred), pred_path))
    print('>'*89)
    print('===========')
    for k in range(4):
        print('Flatten Repeat-%s %.4f' % (k+1, np.mean(repeat_f[k])))
        print('==========')
    print('The token len is %.4f' % np.mean(whole_token_len))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",
                        default="gpt2",
                        type=str, required=False)
    parser.add_argument("--device_num",
                        default="4",
                        type=str, required=False)
    parser.add_argument("--eval_batch_size",
                        default=16,
                        type=int, required=False)
    parser.add_argument("--seed",
                        default=5,
                        type=int, required=False)
    args = parser.parse_args()
    story_file_path = [
        'stories_from_gen_with_rel_output_pipeline_story_input_bp_13.json',
                       ]
    wp_flag = False
    if wp_flag:
        base_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/generation/'
        gold_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/data/test_story_generation_wp_baseline_final.json'
    else:
        base_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/generation/'
        gold_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/KAI/luzhicong_queue/flashback/flashback_gen-main/data/test_story_generation_all_complete_final.json'
    for story_file_path in story_file_path:
        compute_distinct_ratio_story(os.path.join(base_path, story_file_path))
        compute_mt_metric(os.path.join(base_path, story_file_path), gold_path, wp=wp_flag)
        compute_repeat(os.path.join(base_path, story_file_path), wp=wp_flag)



