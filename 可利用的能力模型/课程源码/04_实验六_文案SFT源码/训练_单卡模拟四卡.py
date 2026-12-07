# -*- coding: utf-8 -*-
"""实验六：openPangu-7B 文案生成 SFT（单卡模拟四卡）。

四卡训练在单卡上的等效实现
------------------------
  · 数据并行（4 卡各处理 1/4 数据）→ 梯度累积 4（等效全局 batch 相同）
  · 课程建议每卡 batch=4 → 单卡 batch=1 × 梯度累积 16
  · 显存分摊 → 4-bit NF4 量化（QLoRA）+ 梯度检查点 + 8-bit AdamW

数据：E:\\Homework_Archive\\实验六\\准备\\正式小红书划分\\train.jsonl（1207 条）
模型：E:\\Homework_Archive\\共享资源\\models\\openPangu-Embedded-7B-V1.1
用法：python 训练_单卡模拟四卡.py [步数] [梯度累积]
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

from 本地CUDA运行时 import prepare_model  # noqa: F401,E402  导入即挂载依赖

import torch                                          # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer,   # noqa: E402
                          BitsAndBytesConfig)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402

MODEL = Path(r'E:\models7b\openPangu-Embedded-7B-V1.1')  # ASCII 路径：sentencepiece 不支持中文路径
DATA = Path(r'E:\Homework_Archive\实验六\准备\正式小红书划分\train.jsonl')
OUT = ROOT / '实验六' / '单卡模拟四卡_20261104'
LOG = OUT / 'train.log'

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ACCUM = int(sys.argv[2]) if len(sys.argv) > 2 else 16
MAXLEN = int(os.environ.get('MAXLEN', '256'))
LR = 2e-4


def log(m):
    line = f'[{time.strftime("%H:%M:%S")}] {m}'
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log(f'== 实验六 单卡模拟四卡 ==')
    log(f'步数={STEPS} 梯度累积={ACCUM} 等效全局 batch={1*ACCUM} maxlen={MAXLEN} lr={LR}')

    rows = [json.loads(l) for l in DATA.read_text(encoding='utf-8').splitlines() if l.strip()]
    log(f'数据 {len(rows)} 条')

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
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    cfg = LoraConfig(r=8, lora_alpha=16,
                     target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                     lora_dropout=0.05, bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable()
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f'可训练参数 {n_tr:,}')
    torch.cuda.empty_cache()
    log(f'加载后显存 {torch.cuda.memory_allocated()/1024**3:.2f} GiB（已清缓存）')

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR, betas=(0.9, 0.95))
    model.train()
    t0 = time.time()
    acc = 0.0
    loss_sum = 0.0
    cnt = 0
    for step in range(1, STEPS + 1):
        for _ in range(ACCUM):
            r = rows[(step * ACCUM + _) % len(rows)]
            user = str(r.get('text') or '')
            target = str(r.get('target') or '')
            prompt = tok.apply_chat_template([{'role': 'user', 'content': user}],
                                             tokenize=False, add_generation_prompt=True)
            full = prompt + target + (tok.eos_token or '')
            enc = tok(full, return_tensors='pt', truncation=True, max_length=MAXLEN,
                      padding='max_length').to('cuda')
            nh = tok(prompt, return_tensors='pt', truncation=True,
                     max_length=MAXLEN)['input_ids'].shape[1]
            labels = enc['input_ids'].clone()
            labels[:, :min(nh, labels.shape[1] - 1)] = -100
            out = model(**enc, labels=labels)
            loss = out.loss / ACCUM
            loss.backward()
            acc += float(out.loss)
            loss_sum += float(out.loss)
            cnt += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            log(f'  step {step}/{STEPS} loss={loss_sum/max(cnt,1):.4f} '
                f'峰值显存={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB '
                f'用时{time.time()-t0:.0f}s')
            loss_sum, cnt = 0.0, 0
        if step == STEPS:
            break

    ck = OUT / f'lora_s{STEPS}_accum{ACCUM}'
    model.save_pretrained(ck)
    log(f'已保存 {ck}')
    json.dump({'steps': STEPS, 'accum': ACCUM, 'eff_batch': ACCUM, 'maxlen': MAXLEN,
               'lr': LR, 'trainable': n_tr,
               'peak_gib': round(torch.cuda.max_memory_allocated()/1024**3, 2),
               'samples': len(rows)},
              (OUT / f'训练信息_s{STEPS}.json').open('w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    log('训练完成')


if __name__ == '__main__':
    main()