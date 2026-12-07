# -*- coding: utf-8 -*-
"""量化 v3 的检索能力：Top-5 里是否含答案（recall@5），并统计答案出现的最小名次。"""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

import numpy as np   # noqa: E402
import torch         # noqa: E402
from 本地CUDA运行时 import LocalModel  # noqa: F401,E402  （把 CUDA兼容依赖 加入 sys.path）
import faiss          # noqa: E402
from transformers import AutoModel, AutoTokenizer   # noqa: E402
from 准备工具 import read_rows   # noqa: E402

V3 = ROOT / '实验七' / 'CUDA运行' / 'v3_段落池检索_20261101'
PREP = Path(r'D:\Homework_Archive\实验七\准备')


def main():
    paras = [json.loads(l) for l in (V3 / '段落池.jsonl').read_text(encoding='utf-8').splitlines()]
    index = faiss.deserialize_index(
        np.frombuffer((V3 / '段落池.faiss').read_bytes(), dtype=np.uint8).copy())
    emb_dir = Path(r'D:\Homework_Archive\共享资源\models\all-MiniLM-L6-v2')
    tok = AutoTokenizer.from_pretrained(emb_dir, local_files_only=True)
    model = AutoModel.from_pretrained(emb_dir, local_files_only=True,
                                     attn_implementation='sdpa').eval()
    torch.set_num_threads(8)

    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}

    def embed(t):
        enc = tok([t], padding=True, truncation=True, max_length=256, return_tensors='pt')
        with torch.inference_mode():
            h = model(**enc).last_hidden_state
            m = enc['attention_mask'].unsqueeze(-1)
            p = (h * m).sum(1) / m.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(p, p=2, dim=1).float().numpy()

    for K in (5, 10, 20):
        hit = 0
        ranks = []
        for q in qs:
            a = str(gold[q['_id']]).lower()
            D, I = index.search(embed(q['question']), K)
            r = None
            for j, idx in enumerate(I[0], 1):
                if idx < 0:
                    continue
                blob = f"{paras[int(idx)]['title']} {paras[int(idx)]['text']}".lower()
                if a in blob:
                    r = j
                    break
            if r:
                hit += 1
                ranks.append(r)
        print(f'Top-{K} 含答案: {hit}/100', end='')
        if ranks:
            print(f'  中位名次={sorted(ranks)[len(ranks)//2]}')
        else:
            print()


if __name__ == '__main__':
    main()
