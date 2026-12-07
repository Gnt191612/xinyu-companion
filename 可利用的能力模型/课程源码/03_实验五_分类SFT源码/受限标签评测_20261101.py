# -*- coding: utf-8 -*-
"""受限标签打分评测：只在「正向」「负向」两个候选里选概率更高的一个。

背景
----
  1B 是预训练模型，零样本自由生成时会续写影评而不是给标签
  （实测 4 种提示词，解析失败 17~18/20）。
  旧轮次报告的基座 95% 应来自受限解码：把输出约束为两个候选标签之一。
  本脚本按该方式评测，使「基座 / LoRA / 全量」在同一协议下可比。

协议
  · 提示词：影评 + 「情感：」
  · 取最后一个位置的 logits，比较「正向」与「负向」首个 token 的分数
  · 解析永远成功，分母固定；准确率 = 预测标签与 gold 一致的比例
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

from 本地CUDA运行时 import prepare_model   # noqa: E402
import torch                              # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: E402

DATA = Path(r'D:\Homework_Archive\实验五\准备\正式IMDB划分')
EVAL_N = 100
MAX_IN = 192
LABELS = ('正向', '负向')


def macro_f1(pairs):
    f1s = []
    for lab in LABELS:
        tp = sum(1 for g, p in pairs if g == lab and p == lab)
        fp = sum(1 for g, p in pairs if g != lab and p == lab)
        fn = sum(1 for g, p in pairs if g == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', default='')
    ap.add_argument('--tag', default='base_score')
    args = ap.parse_args()

    out_dir = ROOT / '实验五' / '重训_20261101' / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dir = prepare_model('1b')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                        trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        low_cpu_mem_usage=True).to('cuda').eval()

    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()

    # 每个标签的首 token
    lab_ids = {}
    for lab in LABELS:
        ids = tok(lab, add_special_tokens=False).input_ids
        lab_ids[lab] = ids[0]
    print('标签首 token:', {k: v for k, v in lab_ids.items()}, flush=True)

    rows = [json.loads(l) for l in (DATA / 'test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()][:EVAL_N]
    pairs = []
    preds = []
    for i, row in enumerate(rows, 1):
        review = row['text'].split('\n', 1)[-1][:800]
        msgs = [{'role': 'user', 'content': f'影评：{review}\n情感：'}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors='pt', truncation=True, max_length=MAX_IN).to('cuda')
        with torch.inference_mode():
            logits = model(**enc).logits[0, -1]
        scores = {lab: float(logits[tid]) for lab, tid in lab_ids.items()}
        pred = max(scores, key=scores.get)
        pairs.append((row['target'], pred))
        preds.append({'sample_id': row['sample_id'], 'gold': row['target'],
                      'pred': pred, 'scores': scores})
        if i % 25 == 0:
            print(f'  {i}/{EVAL_N}', flush=True)

    acc = sum(1 for g, p in pairs if g == p) / len(pairs)
    report = {'协议': '受限标签打分（正向/负向 首 token 二选一）',
              '标签': args.tag, '适配器': args.adapter or None,
              '准确率': round(acc, 4), 'macro_F1': round(macro_f1(pairs), 4),
              '题数': len(pairs),
              '预测分布': dict(Counter(p for _, p in pairs)),
              'gold分布': dict(Counter(g for g, _ in pairs))}
    (out_dir / '评测指标.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                          encoding='utf-8')
    (out_dir / '逐条打分.jsonl').write_text(
        '\n'.join(json.dumps(x, ensure_ascii=False) for x in preds), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
