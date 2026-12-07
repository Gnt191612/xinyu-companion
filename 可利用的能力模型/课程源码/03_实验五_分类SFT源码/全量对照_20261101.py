# -*- coding: utf-8 -*-
"""全量微调对照：100 / 150 步，训后用受限标签打分。"""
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

CONFIGS = [(100, 1e-5), (150, 1e-5)]


def main():
    rows = []
    for steps, lr in CONFIGS:
        tag = f'full_lr{lr:g}_s{steps}'
        print(f'>>> {tag}', flush=True)
        t0 = time.time()
        with open(OUT / f'{tag}.out', 'w', encoding='utf-8') as f:
            subprocess.run([PY, '-X', 'utf8', str(TRAIN), '--method', 'full',
                            '--lr', str(lr), '--steps', str(steps), '--tag', tag],
                           stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
        ck = OUT / tag / 'checkpoint'
        if not ck.exists():
            print('   无 checkpoint（可能显存不足）', flush=True)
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
            (OUT / '全量汇总.json').write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print('全量对照完成', flush=True)


if __name__ == '__main__':
    main()
