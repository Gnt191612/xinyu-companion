# -*- coding: utf-8 -*-
"""报告自动重生成守护：等实验五两组训练与评测都结束后，自动重生成报告与 PDF。

触发条件
--------
  1. 没有正在运行的「训练与评测_20261101」进程
  2. 没有正在运行的评测进程（单配置全量评测）
  3. 全测试集汇总.json 的修改时间晚于上次生成报告的时间

动作
----
  1. python 准备工作\\生成实验五报告_v2.py
  2. LibreOffice 转 PDF
  3. python 准备工作\\审计报告数字.py（打印结果便于核对）
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
OUT = ROOT / '实验五' / '重训_20261101'
SUMMARY = OUT / '全测试集汇总.json'
REPORT = ROOT / '阶段报告_20261023' / '实验五_1B分类SFT.docx'
PY = r'C:\Users\37966\AppData\Local\Programs\Python\Python311\python.exe'
NODE = (r'D:\dsh-harness-desktop\resources\runtime\primary-runtime\dependencies'
        r'\node\bin\node.exe')
CLI = (r'D:\dsh-harness-desktop\resources\app.asar.unpacked\dsh\node_modules'
       r'\@deepseek-ai\libreoffice-kit\lib\cli.js')
LOG = OUT / '报告自动生成.log'


def log(msg):
    line = f'{time.strftime("%H:%M:%S")} {msg}'
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def busy():
    """是否还有训练或评测在跑。"""
    ps = subprocess.run(
        ['powershell', '-NoProfile', '-Command',
         "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         "Where-Object { $_.CommandLine -match '训练与评测_20261101|单配置全量评测' } | "
         "Select-Object -ExpandProperty ProcessId"],
        capture_output=True, text=True)
    return bool(ps.stdout.strip())


def main():
    log('守护启动')
    last = 0.0
    idle_rounds = 0
    while True:
        time.sleep(60)
        if not SUMMARY.exists():
            continue
        mtime = SUMMARY.stat().st_mtime
        if busy():
            idle_rounds = 0
            continue
        idle_rounds += 1
        if idle_rounds < 2:      # 连续两分钟空闲才认为真的结束
            continue
        if mtime <= last:
            continue

        log('检测到新结果且训练已结束，开始重生成报告')
        r = subprocess.run([PY, '-X', 'utf8',
                            str(ROOT / '准备工作' / '生成实验五报告_v2.py')],
                           capture_output=True, text=True, cwd=str(ROOT))
        log('生成: ' + (r.stdout or '')[-200:].strip())
        pdf = REPORT.with_suffix('.pdf')
        if pdf.exists():
            pdf.unlink()
        subprocess.run([NODE, CLI, 'convert', '--input', str(REPORT),
                        '--output', str(pdf)], capture_output=True, text=True)
        log(f'PDF 生成: {pdf.exists()}')
        a = subprocess.run([PY, '-X', 'utf8',
                            str(ROOT / '准备工作' / '审计报告数字.py')],
                           capture_output=True, text=True, cwd=str(ROOT))
        log('审计:\n' + (a.stdout or '')[-600:])
        last = mtime


if __name__ == '__main__':
    main()
