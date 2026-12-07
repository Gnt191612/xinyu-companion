# -*- coding: utf-8 -*-
"""重跑 7B 快思考完整 500 题（max_new_tokens=4096），补回被清理删除的产物。

背景
----
原 7B_Math500快思考500题_无人值守20261023 目录（500 条原始预测 + 判分）在 10-31
被清理删除，只在 准备状态.json 保留了判分结果（374/500 = 74.8%）。
数学等价评测.py 强制要求恰好 500 个独立题目，因此要重新生成合规产物。

本次与原轮的差异（必须在报告中披露）
  * max_new_tokens: 2048 → 4096（目的是看能否救回原本截断的 100 题）
  * 其余协议完全不变：/no_think 快思考、贪心解码、batch=1、sdpa、NF4 双重量化

断点续跑：已完成的条目不重跑，中断后可从 checkpoint 继续。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '准备工作'))
from 本地CUDA运行时 import LocalModel   # noqa: E402

INP = ROOT / '实验三/准备/正式Math500/推理输入.jsonl'
OUT = ROOT / '实验三/CUDA运行/7B快思考500题_预算4096_20261031'
NEW_MAX = 4096


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in INP.read_text(encoding='utf-8').splitlines() if x.strip()]
    out_jsonl = OUT / '原始预测.jsonl'

    # 断点续跑：读已完成的条目
    done = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    done[r['sample_id']] = r
                except Exception:
                    pass
    todo = [r for r in rows if r['sample_id'] not in done]
    print(f'总计 {len(rows)} 题，已完成 {len(done)}，本次待跑 {len(todo)}', flush=True)
    if not todo:
        print('全部已完成', flush=True)
        return

    runtime = LocalModel(size='7b', quantize=True, attention='sdpa')
    info = {'协议': '快思考 /no_think（官方标记），max_new_tokens=4096',
            '与原轮差异': '仅输出预算由2048提高到4096；权重/解码/批量/注意力/输入完全一致',
            '总题数': len(rows), '已完成': len(done),
            '起始时间': time.strftime('%Y-%m-%d %H:%M:%S'),
            '模型': runtime.metadata}
    (OUT / '运行信息.json').write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                       encoding='utf-8')

    t_start = time.time()
    with out_jsonl.open('a', encoding='utf-8') as f:
        for i, r in enumerate(todo):
            t0 = time.time()
            result = runtime.generate(r['prompt'], max_new_tokens=NEW_MAX,
                                      max_input_tokens=8192)
            rec = {**r, **result}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            el = time.time() - t0
            avg = (time.time() - t_start) / (i + 1)
            left = (len(todo) - i - 1) * avg / 3600
            print(f'{i+1}/{len(todo)} {r["sample_id"]} tok={result.get("输出token数")} '
                  f'trunc={result.get("truncated")} {el:.0f}s '
                  f'(平均{avg:.0f}s, 剩余约{left:.1f}h)', flush=True)
            info['已完成'] = len(done) + i + 1
            info['最后更新时间'] = time.strftime('%Y-%m-%d %H:%M:%S')
            (OUT / '运行信息.json').write_text(
                json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')

    (OUT / '推理完成.json').write_text(json.dumps(
        {'完成': True, '总题数': len(rows), '时间': time.time()},
        ensure_ascii=False, indent=2), encoding='utf-8')
    print('全部完成', flush=True)


if __name__ == '__main__':
    main()
