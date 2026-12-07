# -*- coding: utf-8 -*-
"""受限标签打分（提示词可切换），用于对齐训练时的提示词格式。

--prompt train：使用数据里的原始提示词（请判断影评情感，仅输出正向或负向。）
--prompt eval ：使用「影评：…\\n情感：」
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
    ap.add_argument('--tag', default='score')
    ap.add_argument('--prompt', choices=['train', 'eval'], default='eval')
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

    lab_ids = {lab: tok(lab, add_special_tokens=False).input_ids[0] for lab in LABELS}

    rows = [json.loads(l) for l in (DATA / 'test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()][:EVAL_N]
    pairs, preds = [], []
    for i, row in enumerate(rows, 1):
        if args.prompt == 'train':
            content = row['text'][:1000]
        else:
            review = row['text'].split('\n', 1)[-1][:800]
            content = f'影评：{review}\n情感：'
        prompt = tok.apply_chat_template([{'role': 'user', 'content': content}],
                                         tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors='pt', truncation=True,
                  max_length=MAX_IN).to('cuda')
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
    report = {'协议': '受限标签打分', '提示词模式': args.prompt,
              '适配器': args.adapter or '基座', '标签': args.tag,
              '准确率': round(acc, 4), 'macro_F1': round(macro_f1(pairs), 4),
              '题数': len(pairs), '预测分布': dict(Counter(p for _, p in pairs))}
    (out_dir / '评测指标.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                          encoding='utf-8')
    (out_dir / '逐条打分.jsonl').write_text(
        '\n'.join(json.dumps(x, ensure_ascii=False) for x in preds), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
