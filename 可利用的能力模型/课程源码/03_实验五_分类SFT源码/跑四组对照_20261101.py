# -*- coding: utf-8 -*-
"""依次跑实验五的四组对照训练与评测，汇总结果。"""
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
    ('lora', 1e-5, 300, 'lora_lr1e-5_s300'),
    ('lora', 5e-6, 300, 'lora_lr5e-6_s300'),
    ('lora', 1e-5, 1000, 'lora_lr1e-5_s1000'),
    ('full', 5e-6, 300, 'full_lr5e-6_s300'),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for method, lr, steps, tag in CONFIGS:
        logp = OUT / f'{tag}.out'
        cmd = [PY, '-X', 'utf8', str(SCRIPT), '--method', method,
               '--lr', str(lr), '--steps', str(steps), '--tag', tag]
        t0 = time.time()
        print(f'>>> 开始 {tag} ({method}, lr={lr:g}, steps={steps})', flush=True)
        with open(logp, 'w', encoding='utf-8') as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                           cwd=str(ROOT))
        metric = OUT / tag / '评测指标.json'
        if metric.exists():
            m = json.loads(metric.read_text(encoding='utf-8'))
        else:
            m = {'错误': '未生成评测指标'}
        m['tag'] = tag
        m['耗时秒'] = round(time.time() - t0, 1)
        summary.append(m)
        print(f'    {tag} -> {json.dumps(m, ensure_ascii=False)}', flush=True)
        (OUT / '对照汇总.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('=== 全部完成 ===', flush=True)
    for m in summary:
        print(json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
