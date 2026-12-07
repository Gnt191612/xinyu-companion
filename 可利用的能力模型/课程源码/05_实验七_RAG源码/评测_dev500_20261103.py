# -*- coding: utf-8 -*-
"""在更大的开发集上评测已训练的阅读器 checkpoint，降低评测噪声。

用法：python 评测_dev500.py <checkpoint目录> [题数]
"""
import json
import re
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

BASE = ROOT / '实验七' / '阅读器训练_20261103'
PROMPT = ('根据下列段落回答问题，只输出最短的答案（一个词或一个短语），不要解释。\n\n'
          '段落：\n{ctx}\n\n问题：{q}\n答案：')
MAXLEN = 768


def norm(s):
    s = (s or '').strip().lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = re.sub(r'[^a-z0-9\u4e00-\u9fff ]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def em_f1(pred, gold):
    p, g = norm(pred), norm(gold)
    if not p or not g:
        return 0, 0.0
    if p == g:
        return 1, 1.0
    pc, gc = Counter(p.split()), Counter(g.split())
    common = sum((pc & gc).values())
    if not common:
        return 0, 0.0
    prec, rec = common / sum(pc.values()), common / sum(gc.values())
    return 0, 2 * prec * rec / (prec + rec)


def main():
    ckpt = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    rows = [json.loads(l) for l in (BASE / 'dev500.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()][:n]

    model_dir = prepare_model('1b')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True).to('cuda')
    model = PeftModel.from_pretrained(base, str(ckpt)).to('cuda').eval()

    em_c, f1s = 0, 0.0
    for i, r in enumerate(rows):
        user = PROMPT.format(ctx=r['c'], q=r['q'])
        prompt = tok.apply_chat_template([{'role': 'user', 'content': user}],
                                         tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors='pt', truncation=True, max_length=MAXLEN).to('cuda')
        with torch.inference_mode():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=24,
                                 pad_token_id=tok.eos_token_id)
        ans = tok.decode(gen[0][enc['input_ids'].shape[1]:], skip_special_tokens=True)
        ans = ans.strip().split('\n')[0]
        e, f = em_f1(ans, r['a'])
        em_c += e
        f1s += f
        if (i + 1) % 100 == 0:
            print(f'  {i+1}/{len(rows)} 累计 EM={em_c/(i+1):.2%}', flush=True)

    em = em_c / len(rows)
    f1 = f1s / len(rows)
    print(json.dumps({'checkpoint': ckpt.name, '题数': len(rows),
                      'EM': round(em, 4), 'F1': round(f1, 4)}, ensure_ascii=False))
    out = BASE / f'dev500_{ckpt.name}.json'
    out.write_text(json.dumps({'checkpoint': str(ckpt), 'n': len(rows),
                               'EM': round(em, 4), 'F1': round(f1, 4)},
                              ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
