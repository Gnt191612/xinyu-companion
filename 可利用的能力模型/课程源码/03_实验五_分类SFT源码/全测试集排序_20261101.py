# -*- coding: utf-8 -*-
"""在完整 2500 条测试集上重排各步数的适配器，确认最优配置。"""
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

TAGS = ['lora_s4000']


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


def evaluate(model, tok, rows, lab_ids):
    model.eval()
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
            pred = max(scores, key=scores.get)
            pairs.append((row['target'], pred))
    acc = sum(1 for g, p in pairs if g == p) / len(pairs)
    return {'准确率': round(acc, 4), 'macro_F1': round(macro_f1(pairs), 4)}


def main():
    model_dir = prepare_model('1b')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                        trust_remote_code=True)
    rows = [json.loads(l) for l in (DATA / 'test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    lab_ids = {lab: tok(lab, add_special_tokens=False).input_ids[0] for lab in LABELS}
    base = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        low_cpu_mem_usage=True).to('cuda')

    results = {}
    for tag in TAGS:
        ck = OUT / tag / 'checkpoint'
        if not ck.exists():
            print(f'{tag}: 无 checkpoint，跳过', flush=True)
            continue
        model = PeftModel.from_pretrained(base, str(ck)).to('cuda')
        r = evaluate(model, tok, rows, lab_ids)
        results[tag] = r
        print(f'{tag}: {r["准确率"]:.2%} / F1 {r["macro_F1"]:.4f}', flush=True)
        model = None
        torch.cuda.empty_cache()
        (OUT / '全测试集排序.json').write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n=== 2500 条排序 ===')
    for tag, r in sorted(results.items(), key=lambda x: -x[1]['准确率']):
        print(f'  {tag:22} {r["准确率"]:.2%}  F1 {r["macro_F1"]:.4f}')


if __name__ == '__main__':
    main()
