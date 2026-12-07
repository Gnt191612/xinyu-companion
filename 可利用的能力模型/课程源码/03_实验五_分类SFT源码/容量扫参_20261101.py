# -*- coding: utf-8 -*-
"""LoRA 容量扫参：秩 16、全线性层、更高学习率，均在 150 步附近。"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
TRAIN = ROOT / '实验五' / '训练与评测_20261101.py'
SCORE = ROOT / '实验五' / '受限标签评测_20261101.py'
OUT = ROOT / '实验五' / '重训_20261101'
PY = r'C:\Users\37966\AppData\Local\Programs\Python\Python311\python.exe'

CONFIGS = [
    ('lora_r16_s150', ['--lora-r', '16', '--steps', '150', '--lr', '1e-5']),
    ('lora_alllin_s150', ['--all-linear', '--steps', '150', '--lr', '1e-5']),
    ('lora_r8_s150_lr2e-5', ['--steps', '150', '--lr', '2e-5']),
]


def main():
    rows = []
    for tag, extra in CONFIGS:
        print(f'>>> {tag}', flush=True)
        t0 = time.time()
        with open(OUT / f'{tag}.out', 'w', encoding='utf-8') as f:
            subprocess.run([PY, '-X', 'utf8', str(TRAIN), '--method', 'lora',
                            '--tag', tag] + extra,
                           stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
        ck = OUT / tag / 'checkpoint'
        if not ck.exists():
            print('   无 checkpoint', flush=True)
            continue
        with open(OUT / f'{tag}_score.out', 'w', encoding='utf-8') as f:
            subprocess.run([PY, '-X', 'utf8', str(SCORE), '--adapter', str(ck),
                            '--tag', f'{tag}_受限'],
                           stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
        m = OUT / f'{tag}_受限' / '评测指标.json'
        if m.exists():
            r = json.loads(m.read_text(encoding='utf-8'))
            r['tag'] = tag
            r['耗时秒'] = round(time.time() - t0, 1)
            rows.append(r)
            print(f'    {tag} -> {r["准确率"]} / F1 {r["macro_F1"]}', flush=True)
            (OUT / '容量扫参汇总.json').write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print('完成', flush=True)


if __name__ == '__main__':
    main()
