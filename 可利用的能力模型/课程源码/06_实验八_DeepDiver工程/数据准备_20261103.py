# -*- coding: utf-8 -*-
"""实验八 步骤1：把 BrowseComp-ZH 官方加密 xlsx 解密成可用的 jsonl。

官方仓库给出的是加密的 browsecomp-zh-encrypted.xlsx，每一行的 canary 列
本身就是该行的解密口令。解密算法见官方 data/browsecomp-zh-decrypt.py：
key = sha256(password) 循环铺满密文长度，逐字节 XOR。

本脚本不修改官方文件，只读取并输出到实验八/数据/ 下。
"""
import base64
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
SRC = Path(r'D:\Homework_Archive\共享资源\BrowseComp-ZH官方\源码\data\browsecomp-zh-encrypted.xlsx')
OUT_DIR = ROOT / '实验八' / '数据'


def derive_key(password: str, length: int) -> bytes:
    key = hashlib.sha256(password.encode()).digest()
    return key * (length // len(key)) + key[: length % len(key)]


def decrypt(ciphertext_b64: str, password: str) -> str:
    encrypted = base64.b64decode(ciphertext_b64)
    key = derive_key(password, len(encrypted))
    return bytes(a ^ b for a, b in zip(encrypted, key)).decode('utf-8')


def main():
    if not SRC.is_file():
        raise SystemExit(f'找不到官方加密文件：{SRC}')
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    df = pd.read_excel(SRC)
    print(f'原始行数 {len(df)}，列 {list(df.columns)}')

    if 'canary' not in df.columns:
        raise SystemExit("缺少 canary 列，无法解密")

    ok, bad = 0, 0
    records = []
    for idx, row in df.iterrows():
        pw = row['canary']
        rec = {'原始行号': int(idx)}
        failed = False
        for col in ['Topic', 'Question', 'Answer']:
            raw = row.get(col)
            if pd.isna(raw):
                rec[col] = ''
                continue
            try:
                rec[col] = decrypt(str(raw), str(pw))
            except Exception as e:
                rec[col] = ''
                failed = True
                print(f'  行{idx} 列{col} 解密失败: {type(e).__name__}')
        if failed:
            bad += 1
        else:
            ok += 1
        records.append(rec)

    # 补一个稳定 id
    for i, r in enumerate(records):
        r['id'] = f'bc-zh-{i:03d}'

    out = OUT_DIR / 'BrowseComp_ZH_解密.jsonl'
    with out.open('w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    valid = [r for r in records if r['Question'] and r['Answer']]
    print(f'解密成功 {ok} 行，失败 {bad} 行')
    print(f'题目与答案都非空 {len(valid)} 行')
    print(f'已写出 {out}')

    stats = {
        '源文件': str(SRC),
        '总行数': len(df),
        '解密成功行': ok,
        '解密失败行': bad,
        '题目答案齐全行': len(valid),
        '输出': str(out),
        '解密算法': 'sha256(password) 循环铺满密文长度后逐字节 XOR（官方 browsecomp-zh-decrypt.py）',
    }
    (OUT_DIR / '数据统计.json').write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')

    if valid:
        print('样例：')
        print('  Topic   :', valid[0]['Topic'][:60])
        print('  Question:', valid[0]['Question'][:80])
        print('  Answer  :', valid[0]['Answer'][:60])


if __name__ == '__main__':
    main()
