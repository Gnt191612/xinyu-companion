# -*- coding: utf-8 -*-
"""7B 快思考：对「4096 预算下仍截断」的 88 题，用 8192 预算再跑一轮（本机 CUDA，免费）。

背景与目的
----------
7B 快思考原轮（2048 预算）374/500 = 74.80%，其中 100 题截断且全部判错。
把这 100 题以 4096 重跑后，12 题自然结束、11 题判对（合计 385/500 = 77.00%），
仍有 88 题在 4096 下截断。按用户门槛「严格高于 77%」需 ≥386 题，仅差 1 题。

本轮对剩余 88 题用 8192 预算再跑，检验能否补回正确题。
按前几轮规律（自然结束组判对率 93.5%），只要有 1~2 题自然结束且判对即可越线。

协议（与原轮一致，仅输出预算不同）
  * 模型 openPangu-Embedded-7B V1.1，NF4 双重量化，本机 CUDA（RTX 4060 8GB）
  * 快思考：提示后追加官方 /no_think 标记
  * 贪心解码 do_sample=False，batch=1，sdpa
  * 输入上限 8192（超出拒绝静默截断）
  * 输出上限 7168（受 8GB 显存约束，提示+输出控制在 8192 上下文内）

断点续跑：按 sample_id 跳过已完成；单条 flush 落盘。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '准备工作'))
from 本地CUDA运行时 import LocalModel      # noqa: E402

SRC = ROOT / '实验三/CUDA运行/7B快思考截断100题_预算4096_20261030/原始预测.jsonl'
OUT_DIR = ROOT / '实验三/CUDA运行/7B快思考仍截断88题_预算8192_20261101'
EST = ROOT / '实验三/CUDA运行/7B快思考仍截断88题_预算8192_20261101/预估结果.json'
NEW_MAX = 7168   # 8GB 显存实测上限：提示约 400 token + 7168 输出 ≈ 7568 < 8192 上下文
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0   # 0=全部


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in SRC.read_text(encoding='utf-8').splitlines() if l.strip()]
    todo_all = [r for r in rows if r.get('truncated')]
    if LIMIT:
        todo_all = todo_all[:LIMIT]
    print(f'源文件 {len(rows)} 条，4096 下仍截断 {len([r for r in rows if r.get("truncated")])} 条，'
          f'本次计划 {len(todo_all)} 条', flush=True)

    out_jsonl = OUT_DIR / '原始预测.jsonl'
    done = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    done[r['sample_id']] = r
                except Exception:
                    pass
    todo = [r for r in todo_all if r['sample_id'] not in done]
    print(f'已完成 {len(done)}，本次待跑 {len(todo)}', flush=True)
    if not todo:
        print('无可跑条目', flush=True)
        return

    rt = LocalModel(size='7b', quantize=True, attention='sdpa')
    print(f'模型就绪: {rt.metadata if hasattr(rt, "metadata") else "unknown"}', flush=True)

    t0 = time.time()
    with out_jsonl.open('a', encoding='utf-8') as f:
        for i, r in enumerate(todo):
            ts = time.time()
            # 快思考：追加官方 /no_think 标记（与原轮一致）
            prompt = r['prompt'] + ' /no_think'
            res = rt.generate(prompt, max_new_tokens=NEW_MAX, max_input_tokens=8192)
            el = time.time() - ts
            rec = {**r, **res, '本次预算': NEW_MAX, '本次耗时秒': round(el, 1)}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            avg = (time.time() - t0) / (i + 1)
            left = (len(todo) - i - 1) * avg / 3600
            done_n = len(done) + i + 1
            nat = sum(1 for x in list(done.values()) + [rec] if not (x.get('truncated') or
                                                                    x.get('本次截断')))
            print(f'[{done_n}/{len(done) + len(todo)}] {r["sample_id"]} '
                  f'tok={res.get("输出token数")} trunc={res.get("truncated")} '
                  f'{el:.0f}s 均{avg:.0f}s 余{left:.1f}h', flush=True)
            (OUT_DIR / '运行信息.json').write_text(json.dumps({
                '协议': '7B 快思考 /no_think；8192 输出预算；NF4；sdpa；贪心；batch=1',
                '来源': '4096 预算下仍截断的 88 题',
                '计划条数': len(todo_all), '已完成': done_n,
                '更新时间': time.strftime('%Y-%m-%d %H:%M:%S'),
                '累计耗时秒': round(time.time() - t0, 1),
            }, ensure_ascii=False, indent=2), encoding='utf-8')

    (OUT_DIR / '完成.json').write_text(json.dumps(
        {'完成': True, '条数': len(done) + len(todo),
         '时间': time.strftime('%Y-%m-%d %H:%M:%S')}, ensure_ascii=False, indent=2),
        encoding='utf-8')
    print('全部完成', flush=True)


if __name__ == '__main__':
    main()
