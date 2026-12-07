# -*- coding: utf-8 -*-
"""补跑短步数组：找出不退化的最优点（50/100/150 步）。"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
SCRIPT = ROOT / '实验五' / '训练与评测_20261101.py'
OUT = ROOT / '实验五' / '重训_20261101'
PY = r'C:\Users\37966\AppData\Local\Programs\Python\Python311\python.exe'

CONFIGS = [
    ('lora', 1e-5, 50, 'lora_lr1e-5_s50'),
    ('lora', 1e-5, 100, 'lora_lr1e-5_s100'),
    ('lora', 1e-5, 150, 'lora_lr1e-5_s150'),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for method, lr, steps, tag in CONFIGS:
        cmd = [PY, '-X', 'utf8', str(SCRIPT), '--method', method,
               '--lr', str(lr), '--steps', str(steps), '--tag', tag]
        t0 = time.time()
        print(f'>>> {tag}', flush=True)
        with open(OUT / f'{tag}.out', 'w', encoding='utf-8') as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
        metric = OUT / tag / '评测指标.json'
        m = json.loads(metric.read_text(encoding='utf-8')) if metric.exists() else {'错误': '无指标'}
        m['tag'] = tag
        m['耗时秒'] = round(time.time() - t0, 1)
        summary.append(m)
        print(f'    {tag} -> {json.dumps(m, ensure_ascii=False)}', flush=True)
        (OUT / '短步数汇总.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('短步数组完成', flush=True)


if __name__ == '__main__':
    main()
