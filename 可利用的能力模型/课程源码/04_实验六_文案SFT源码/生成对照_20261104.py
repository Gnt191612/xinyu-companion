# -*- coding: utf-8 -*-
"""实验六：基座 vs LoRA 的文案生成对照（同一进程内加载一次模型）。

用未参与训练的 5 条指令做生成对照，并做简单质量检查。
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

from 本地CUDA运行时 import prepare_model  # noqa: F401,E402

import torch                                          # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402
from peft import PeftModel                            # noqa: E402

MODEL = Path(r'E:\models7b\openPangu-Embedded-7B-V1.1')
DATA = Path(r'E:\Homework_Archive\实验六\准备\正式小红书划分\train.jsonl')
ADAPTER = ROOT / '实验六' / '单卡模拟四卡_20261104' / 'lora_s40_accum16'
OUT = ROOT / '实验六' / '单卡模拟四卡_20261104'
N = 5
MAXNEW = 160


def log(m):
    line = f'[{time.strftime("%H:%M:%S")}] {m}'
    print(line, flush=True)
    with (OUT / 'eval.log').open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def metrics(text):
    t = text or ''
    chars = len(t)
    rep = 0
    # 重复短语检测：连续 8 字片段出现 >=3 次
    for i in range(0, max(len(t) - 8, 1), 8):
        seg = t[i:i + 8]
        if seg and t.count(seg) >= 3:
            rep += 1
            break
    emoji = len(re.findall(r'[\U0001F300-\U0001FAFF\u2600-\u27BF]', t))
    eos = t.rstrip().endswith(('。', '！', '？', '~', '～', '.', '!', '?', '✨', '。'))
    return {'字符数': chars, '含重复片段': rep > 0, 'emoji数': emoji, '句末完整': eos}


def main():
    rows = [json.loads(l) for l in DATA.read_text(encoding='utf-8').splitlines() if l.strip()]
    # 取训练中未使用的尾部样本做对照
    picks = rows[-N:]
    log(f'对照样本 {N} 条（取自数据尾部，训练只用前 640 条循环）')

    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL), local_files_only=True, trust_remote_code=True,
        quantization_config=bnb, device_map={'': 0},
        attn_implementation='sdpa', low_cpu_mem_usage=True)
    log('基座已加载')

    def gen(prompt_text):
        prompt = tok.apply_chat_template([{'role': 'user', 'content': prompt_text}],
                                         tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors='pt', truncation=True, max_length=512).to('cuda')
        with torch.inference_mode():
            g = model.generate(**enc, do_sample=False, max_new_tokens=MAXNEW,
                               pad_token_id=tok.eos_token_id)
        return tok.decode(g[0][enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()

    results = []
    for i, r in enumerate(picks, 1):
        p = str(r.get('text') or '')
        t0 = time.time()
        base_out = gen(p)
        log(f'  [{i}/{N}] 基座生成 {len(base_out)} 字，用时 {time.time()-t0:.0f}s')
        results.append({'sample_id': r.get('sample_id'), 'prompt': p,
                        'reference': str(r.get('target') or '')[:400],
                        'base': base_out, 'base_metrics': metrics(base_out)})

    log('切换到 LoRA 适配器')
    model = PeftModel.from_pretrained(model, str(ADAPTER)).to('cuda')
    for i, it in enumerate(results, 1):
        t0 = time.time()
        out = gen(it['prompt'])
        it['lora'] = out
        it['lora_metrics'] = metrics(out)
        log(f'  [{i}/{N}] LoRA 生成 {len(out)} 字，用时 {time.time()-t0:.0f}s')

    (OUT / '生成对照.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')

    summary = {
        '样本数': N,
        '基座': {
            '平均字符数': round(sum(r['base_metrics']['字符数'] for r in results) / N, 1),
            '含重复片段条数': sum(1 for r in results if r['base_metrics']['含重复片段']),
            '句末完整条数': sum(1 for r in results if r['base_metrics']['句末完整']),
            '平均emoji数': round(sum(r['base_metrics']['emoji数'] for r in results) / N, 1),
        },
        'LoRA': {
            '平均字符数': round(sum(r['lora_metrics']['字符数'] for r in results) / N, 1),
            '含重复片段条数': sum(1 for r in results if r['lora_metrics']['含重复片段']),
            '句末完整条数': sum(1 for r in results if r['lora_metrics']['句末完整']),
            '平均emoji数': round(sum(r['lora_metrics']['emoji数'] for r in results) / N, 1),
        },
    }
    (OUT / '生成对照指标.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    log(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
