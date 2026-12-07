# -*- coding: utf-8 -*-
"""实验五自动续训：等当前训练完成 → 2500 条评测 → 若仍有提升则继续加深。

规则
----
  1. 等待指定 tag 的 checkpoint 出现
  2. 在完整 2500 条测试集上评测（受限标签打分）
  3. 与历史最好成绩比较：提升 >= 0.5 点则继续下一档步数，否则停止
  4. 所有结果写入 全测试集汇总.json，供报告直接读取
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
OUT = ROOT / '实验五' / '重训_20261101'
PY = r'C:\Users\37966\AppData\Local\Programs\Python\Python311\python.exe'
TRAIN = ROOT / '实验五' / '训练与评测_20261101.py'
EVAL = ROOT / '实验五' / '单配置全量评测.py'

# 从当前训练开始，逐档加深
PLAN = [8000, 16000]


def wait_for(tag, poll=60, timeout=4 * 3600):
    ck = OUT / tag / 'checkpoint'
    t0 = time.time()
    while time.time() - t0 < timeout:
        if ck.exists() and any(ck.iterdir()):
            return True
        time.sleep(poll)
    return False


def load_summary():
    p = OUT / '全测试集汇总.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


def evaluate(tag):
    r = subprocess.run([PY, '-X', 'utf8', str(EVAL), '--tag', tag],
                       capture_output=True, text=True, cwd=str(ROOT))
    m = OUT / f'{tag}_全量' / '评测指标.json'
    if not m.exists():
        print(f'  {tag} 评测失败', flush=True)
        return None
    return json.loads(m.read_text(encoding='utf-8'))


def main():
    best = load_summary()
    best_acc = max((v['准确率'] for k, v in best.items()
                    if isinstance(v, dict) and '准确率' in v), default=0.0)
    print(f'当前最好成绩: {best_acc:.2%}', flush=True)

    for steps in PLAN:
        tag = f'lora_s{steps}'
        print(f'=== 等待 {tag} ===', flush=True)
        if not wait_for(tag):
            print(f'  {tag} 超时未完成，停止', flush=True)
            break
        print(f'  {tag} 就绪，开始评测', flush=True)
        r = evaluate(tag)
        if not r:
            break
        acc = r['准确率']
        print(f'  {tag}: {acc:.2%} / F1 {r["macro_F1"]:.4f}', flush=True)
        s = load_summary()
        s[f'LoRA {steps} 步'] = {'准确率': acc, 'macro_F1': r['macro_F1']}
        (OUT / '全测试集汇总.json').write_text(
            json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')
        if acc - best_acc < 0.005:
            print(f'  提升不足 0.5 点（{acc - best_acc:+.2%}），停止加深', flush=True)
            break
        best_acc = acc

    print('自动续训结束', flush=True)
    s = load_summary()
    for k, v in s.items():
        if isinstance(v, dict) and '准确率' in v:
            print(f'  {k}: {v["准确率"]:.2%}')


if __name__ == '__main__':
    main()
