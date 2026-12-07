# -*- coding: utf-8 -*-
"""实验五：在完整测试集（2500 条）上评测基座与最优适配器。

动机：此前所有对照都用测试集前 100 条，100 条抽样误差约 ±4 个百分点，
不足以支撑「84% vs 77%」这种 7 点差距的结论。本脚本在全部 2500 条上重测，
用更大的分母确认差异是否真实存在。

协议与之前一致：受限标签打分（正向/负向 首 token 二选一），
提示词「影评：…\\n情感：」，分母为全部 2500 条。
"""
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
OUT = ROOT / '实验五' / '重训_20261101'
LABELS = ('正向', '负向')
MAX_IN = 192
BATCH = 16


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


def evaluate(model, tok, rows, lab_ids, tag):
    model.eval()
    pairs = []
    correct = 0
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i + BATCH]
        prompts = []
        for row in batch:
            review = row['text'].split('\n', 1)[-1][:800]
            prompt = tok.apply_chat_template(
                [{'role': 'user', 'content': f'影评：{review}\n情感：'}],
                tokenize=False, add_generation_prompt=True)
            prompts.append(prompt)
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
            correct += int(pred == row['target'])
        if (i // BATCH) % 20 == 0:
            print(f'  {tag}: {min(i+BATCH, len(rows))}/{len(rows)}', flush=True)
    acc = correct / len(pairs)
    return {'准确率': round(acc, 4), 'macro_F1': round(macro_f1(pairs), 4),
            '题数': len(pairs), '预测分布': dict(Counter(p for _, p in pairs))}


def main():
    model_dir = prepare_model('1b')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                        trust_remote_code=True)
    rows = [json.loads(l) for l in (DATA / 'test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    print(f'测试集 {len(rows)} 条', flush=True)
    lab_ids = {lab: tok(lab, add_special_tokens=False).input_ids[0] for lab in LABELS}

    base = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        low_cpu_mem_usage=True).to('cuda')
    r_base = evaluate(base, tok, rows, lab_ids, '基座')
    print('基座:', r_base, flush=True)

    from peft import PeftModel
    best = OUT / 'lora_lr1e-5_s150' / 'checkpoint'
    model = PeftModel.from_pretrained(base, str(best)).to('cuda')
    r_ft = evaluate(model, tok, rows, lab_ids, 'LoRA150')
    print('LoRA150:', r_ft, flush=True)

    report = {'协议': '受限标签打分（全测试集）',
              '测试集条数': len(rows),
              '基座': r_base, 'LoRA150': r_ft,
              '差值': {'准确率': round(r_ft['准确率'] - r_base['准确率'], 4),
                     'macro_F1': round(r_ft['macro_F1'] - r_base['macro_F1'], 4)}}
    (OUT / '全测试集评测.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                         encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
