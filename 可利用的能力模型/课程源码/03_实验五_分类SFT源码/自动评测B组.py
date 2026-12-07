# -*- coding: utf-8 -*-
"""自动评测守护：等 lr=2e-5 那组训练完成后，自动在 2500 条上评测并写入汇总。

与 自动续训_20261101.py 的区别：本脚本只负责 B 组（lr=2e-5）的评测，
不做续训决策（续训由 A 组 pipeline 负责）。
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
EVAL = ROOT / '实验五' / '单配置全量评测.py'

TAG = 'lora_lr2e-5_s4000'
KEY = 'LoRA lr=2e-5 / 4000 步'


def main():
    ck = OUT / TAG / 'checkpoint'
    print(f'等待 {TAG} 的 checkpoint…', flush=True)
    t0 = time.time()
    while time.time() - t0 < 6 * 3600:
        if ck.exists() and any(ck.iterdir()):
            break
        time.sleep(60)
    else:
        print('超时未完成', flush=True)
        return

    print('checkpoint 就绪，开始评测', flush=True)
    subprocess.run([PY, '-X', 'utf8', str(EVAL), '--tag', TAG],
                   capture_output=True, text=True, cwd=str(ROOT))
    m = OUT / f'{TAG}_全量' / '评测指标.json'
    if not m.exists():
        print('评测未产出指标文件', flush=True)
        return

    r = json.loads(m.read_text(encoding='utf-8'))
    print(f'{TAG}: {r["准确率"]:.2%} / F1 {r["macro_F1"]:.4f}', flush=True)

    s = json.loads((OUT / '全测试集汇总.json').read_text(encoding='utf-8'))
    s[KEY] = {'准确率': r['准确率'], 'macro_F1': r['macro_F1']}
    (OUT / '全测试集汇总.json').write_text(
        json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写入 全测试集汇总.json', flush=True)


if __name__ == '__main__':
    main()
