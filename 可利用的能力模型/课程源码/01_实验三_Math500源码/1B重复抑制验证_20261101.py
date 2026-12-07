# -*- coding: utf-8 -*-
"""1B 模型上验证重复抑制能否让「截断」输出正常结束。

选 3 条 1B 本机 CUDA 轮中呈重复循环形态的截断题，对比：
  A 基线（无抑制）
  B no_repeat_ngram_size=20
  C repetition_penalty=1.05
1B 模型小、速度快，单条约 30~90 秒，整体几分钟可完成。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '准备工作'))
from 本地CUDA运行时 import LocalModel      # noqa: E402

SRC = Path(r'D:\Homework_Archive\实验三\CUDA运行\1B_Math500数值稳定复验_20261028'
           r'\原始预测.jsonl')
OUT = ROOT / '实验三/CUDA运行/1B重复抑制验证_20261101'
OUT.mkdir(parents=True, exist_ok=True)
IDS = ['test/precalculus/927.json', 'test/prealgebra/1139.json',
       'test/geometry/434.json']
MAXN = 2048


def run(rt, prompt, **kw):
    torch, tok = rt.torch, rt.tokenizer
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
    return {'输出token数': int(len(toks)), '自然结束': bool(ended),
            '耗时秒': round(el, 1),
            'prediction': tok.decode(toks, skip_special_tokens=True).strip()}


def main():
    rows = {}
    for line in SRC.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r['sample_id']] = r

    rt = LocalModel(size='1b', quantize=True, attention='sdpa')
    print('1B 模型就绪', flush=True)

    results = []
    for sid in IDS:
        row = rows[sid]
        prompt = row['prompt']
        for name, kw in [('A_基线', {}),
                         ('B_不重复20', {'no_repeat_ngram_size': 20}),
                         ('C_惩罚1.05', {'repetition_penalty': 1.05})]:
            try:
                res = run(rt, prompt, **kw)
            except Exception as e:
                res = {'错误': f'{type(e).__name__}: {e}'}
            rec = {'sample_id': sid, 'gold': str(row.get('gold'))[:40],
                   '变体': name, **{k: v for k, v in res.items() if k != 'prediction'},
                   '末尾160字': (res.get('prediction') or '')[-160:]}
            results.append(rec)
            print(f'  {sid.split("/")[-1]:22s} {name:12s} '
                  f'tok={rec.get("输出token数")} 结束={rec.get("自然结束")} '
                  f'{rec.get("耗时秒")}s', flush=True)
            (OUT / '结果.json').write_text(
                json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print('全部完成', flush=True)


if __name__ == '__main__':
    main()
