# -*- coding: utf-8 -*-
"""单配置全量评测：在完整 2500 条测试集上评测指定适配器。"""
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
from peft import PeftModel                # noqa: E402

DATA = Path(r'D:\Homework_Archive\实验五\准备\正式IMDB划分')
OUT = ROOT / '实验五' / '重训_20261101'
LABELS = ('正向', '负向')
MAX_IN = 192
BATCH = 32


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
    ap.add_argument('--tag', required=True)
    args = ap.parse_args()

    model_dir = prepare_model('1b')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                        trust_remote_code=True)
    rows = [json.loads(l) for l in
            (DATA / 'test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    lab_ids = {lab: tok(lab, add_special_tokens=False).input_ids[0] for lab in LABELS}

    base = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        low_cpu_mem_usage=True).to('cuda')
    ck = OUT / args.tag / 'checkpoint'
    model = PeftModel.from_pretrained(base, str(ck)).to('cuda').eval()

    pairs = []
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i + BATCH]
        prompts = []
        for row in batch:
            review = row['text'].split('\n', 1)[-1][:800]
            prompts.append(tok.apply_chat_template(
                [{'role': 'user', 'content': f'影评：{review}\n情感：'}],
                tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors='pt', padding=True, truncation=True,
                  max_length=MAX_IN, pad_to_multiple_of=8).to('cuda')
        with torch.inference_mode():
            logits = model(**enc).logits
        last = enc['attention_mask'].sum(dim=1) - 1
        for j, row in enumerate(batch):
            lg = logits[j, int(last[j])]
            scores = {lab: float(lg[tid]) for lab, tid in lab_ids.items()}
            pairs.append((row['target'], max(scores, key=scores.get)))

    acc = sum(1 for g, p in pairs if g == p) / len(pairs)
    out_dir = OUT / f'{args.tag}_全量'
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {'标签': args.tag, '协议': '受限标签打分（2500 条）',
              '准确率': round(acc, 4), 'macro_F1': round(macro_f1(pairs), 4),
              '题数': len(pairs),
              '预测分布': dict(Counter(p for _, p in pairs))}
    (out_dir / '评测指标.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
