# -*- coding: utf-8 -*-
"""小规模验证：重复抑制能否让「答对后循环」的题正常结束（3072 预算，约 10 分钟）。

对象 test/number_theory/1032.json（gold=2220）
对照：
  A 基线（无抑制）
  B no_repeat_ngram_size=20
  C repetition_penalty=1.05
记录：输出 token、是否自然结束、耗时、是否含 2220。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '准备工作'))
from 本地CUDA运行时 import LocalModel      # noqa: E402

SRC = ROOT / '实验三/CUDA运行/7B快思考截断100题_预算4096_20261030/原始预测.jsonl'
OUT = ROOT / '实验三/CUDA运行/重复抑制小规模验证_20261101'
OUT.mkdir(parents=True, exist_ok=True)
SID = 'test/number_theory/1032.json'
MAXN = 3072


def run(rt, prompt, name, **kw):
    torch = rt.torch
    tok = rt.tokenizer
    text = tok.apply_chat_template(
        [{'role': 'system', 'content': ''}, {'role': 'user', 'content': prompt}],
        tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors='pt').to('cuda')
    n_in = inputs['input_ids'].shape[1]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = rt.model.generate(**inputs, do_sample=False, max_new_tokens=MAXN,
                                pad_token_id=tok.eos_token_id, logits_to_keep=1, **kw)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    toks = out[0][n_in:]
    ended = len(toks) > 0 and int(toks[-1]) == tok.eos_token_id
    pred = tok.decode(toks, skip_special_tokens=True).strip()
    rec = {'变体': name, '参数': {k: v for k, v in kw.items()},
           '输出token数': int(len(toks)), '自然结束': bool(ended),
           '耗时秒': round(el, 1), '含2220': '2220' in pred,
           '末尾200字': pred[-200:]}
    print(f'[{name}] tok={len(toks)} 结束={ended} {el:.0f}s 含2220={"2220" in pred}', flush=True)
    print(f'   末尾: {pred[-160:]!r}', flush=True)
    return rec


def main():
    row = None
    for line in SRC.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r['sample_id'] == SID:
            row = r
            break
    prompt = row['prompt'] + ' /no_think'

    rt = LocalModel(size='7b', quantize=True, attention='sdpa')
    print('模型就绪', flush=True)

    results = []
    for name, kw in [('A_基线', {}),
                     ('B_不重复n元组20', {'no_repeat_ngram_size': 20}),
                     ('C_重复惩罚1.05', {'repetition_penalty': 1.05})]:
        try:
            results.append(run(rt, prompt, name, **kw))
        except Exception as e:
            print(f'[{name}] 失败 {type(e).__name__}: {e}', flush=True)
            results.append({'变体': name, '错误': f'{type(e).__name__}: {e}'})
        (OUT / '结果.json').write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已写入 {OUT / "结果.json"}', flush=True)


if __name__ == '__main__':
    main()
