# -*- coding: utf-8 -*-
"""探测：重复抑制能否让「已答对但陷入循环」的题目正常终止。

对象：test/number_theory/1032.json（gold=2220）
已知事实：8192 预算下模型在开头就算出 2220，随后陷入
「所以 2220 是第一个满足条件的4位数。但等等，有没有更小的数？…」的循环，
跑到 8192 仍无 EOS，耗时 4492 秒。

对照三组：
  A. 基线（no_repeat_ngram_size=None）
  B. no_repeat_ngram_size=20
  C. repetition_penalty=1.05
每组 max_new_tokens=4096，观察是否自然结束、输出耗时、末尾是否含正确答案。
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '准备工作'))
from 本地CUDA运行时 import LocalModel      # noqa: E402

SRC = ROOT / '实验三/CUDA运行/7B快思考截断100题_预算4096_20261030/原始预测.jsonl'
OUT = ROOT / '实验三/CUDA运行/重复抑制探测_20261101'
OUT.mkdir(parents=True, exist_ok=True)
SID = 'test/number_theory/1032.json'
GOLD = '2220'


def run_variant(rt, prompt, name, **kw):
    torch = rt.torch
    tok = rt.tokenizer
    messages = [{'role': 'system', 'content': ''}, {'role': 'user', 'content': prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors='pt').to('cuda')
    n_in = inputs['input_ids'].shape[1]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = rt.model.generate(
            **inputs, do_sample=False, max_new_tokens=4096,
            pad_token_id=tok.eos_token_id, logits_to_keep=1, **kw)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    toks = out[0][n_in:]
    ended = len(toks) > 0 and int(toks[-1]) == tok.eos_token_id
    pred = tok.decode(toks, skip_special_tokens=True).strip()
    rec = {'变体': name, '参数': kw, '输出token数': int(len(toks)),
           '自然结束': bool(ended), '耗时秒': round(el, 1),
           '含2220': '2220' in pred, 'prediction': pred,
           'raw_output': tok.decode(toks, skip_special_tokens=False)}
    print(f'[{name}] tok={len(toks)} 结束={ended} {el:.0f}s 含2220={"2220" in pred}', flush=True)
    print(f'   末尾160字: {pred[-160:]!r}', flush=True)
    return rec


def main():
    rows = [json.loads(l) for l in SRC.read_text(encoding='utf-8').splitlines() if l.strip()]
    row = next(r for r in rows if r['sample_id'] == SID)
    prompt = row['prompt'] + ' /no_think'

    rt = LocalModel(size='7b', quantize=True, attention='sdpa')
    print('模型就绪', flush=True)

    results = []
    variants = [
        ('A_基线', {}),
        ('B_不重复n元组20', {'no_repeat_ngram_size': 20}),
        ('C_重复惩罚1.05', {'repetition_penalty': 1.05}),
    ]
    for name, kw in variants:
        try:
            results.append(run_variant(rt, prompt, name, **kw))
        except Exception as e:
            print(f'[{name}] 失败: {type(e).__name__}: {e}', flush=True)
            results.append({'变体': name, '错误': f'{type(e).__name__}: {e}'})

    (OUT / '探测结果.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n已写入 {OUT / "探测结果.json"}', flush=True)


if __name__ == '__main__':
    main()
