# -*- coding: utf-8 -*-
"""实验五：1B 在 IMDB 上的监督微调（重训），含同集评测。

背景
----
  100 步阶段：基座 95% / LoRA 94% / 全量 92%
  2000 步扩展：两者都退化到 51%（macro-F1 0.399）
  本轮目标：用不同的学习率与步数组合，找出不退化的配置。

协议（与原轮保持一致，便于对照）
  · 数据：正式IMDB划分/train.jsonl（20000 条）；评测：test.jsonl 前 100 条
  · 输入上限 128 token；标签为「正向/负向」，损失只计算标签部分
  · 贪心解码，最多 8 个新 token；解析失败的预测计错
  · 指标：全样本准确率 + macro-F1，分母固定 100

用法
  python 训练与评测_20261101.py --method lora --lr 1e-5 --steps 300 --tag lora_lr1e-5_s300
"""
import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

from 本地CUDA运行时 import prepare_model   # noqa: E402

import torch                     # noqa: E402
import torch.nn.functional as F   # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: E402
from peft import LoraConfig, get_peft_model   # noqa: E402

DATA = Path(r'D:\Homework_Archive\实验五\准备\正式IMDB划分')
OUT_ROOT = ROOT / '实验五' / '重训_20261101'
MAX_IN = 128
MAX_NEW = 8
EVAL_N = 100
LABELS = ('正向', '负向')


def log(msg, path):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def build_prompt(tok, row, mode='data'):
    """按 openPangu 的 chat 模板构造输入。

    mode='data'：使用数据里原有的提示词
    mode='eval'：与评测脚本完全一致的提示词（影评：… 情感：）
    mode='mixed'：每条样本随机二选一，用于提示词鲁棒性增强
    """
    if mode == 'mixed':
        import random
        mode = 'eval' if random.random() < 0.5 else 'data'
    if mode == 'eval':
        review = row['text'].split('\n', 1)[-1][:800]
        msgs = [{'role': 'user', 'content': f'影评：{review}\n情感：'}]
    else:
        msgs = row.get('data') or [{'role': 'user', 'content': row['text']}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def parse_label(text):
    t = (text or '').strip()
    for lab in LABELS:
        if lab in t:
            return lab
    if '正' in t[:4]:
        return '正向'
    if '负' in t[:4]:
        return '负向'
    return None


def macro_f1(pairs):
    labels = list(LABELS)
    f1s = []
    for lab in labels:
        tp = sum(1 for g, p in pairs if g == lab and p == lab)
        fp = sum(1 for g, p in pairs if g != lab and p == lab)
        fn = sum(1 for g, p in pairs if g == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['lora', 'full'], default='lora')
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--tag', default='')
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--adapter', default='')
    ap.add_argument('--lora-r', type=int, default=8)
    ap.add_argument('--all-linear', action='store_true')
    ap.add_argument('--prompt-mode', choices=['data', 'eval', 'mixed'], default='data')
    args = ap.parse_args()

    tag = args.tag or f'{args.method}_lr{args.lr:g}_s{args.steps}'
    out = OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    logp = out / 'run.log'

    log(f'== {tag} ==', logp)
    model_dir = prepare_model('1b')
    log(f'权重: {model_dir}', logp)

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                        trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        low_cpu_mem_usage=True).to('cuda')
    log(f'参数量 {sum(p.numel() for p in model.parameters()):,}', logp)

    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
        log(f'已加载适配器 {args.adapter}', logp)

    # ---------------- 训练 ----------------
    if not args.eval_only:
        rows = [json.loads(l) for l in (DATA / 'train.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
        log(f'训练样本 {len(rows)}', logp)

        if args.method == 'lora':
            r = args.lora_r
            targets = ('all-linear' if args.all_linear
                       else ['q_proj', 'k_proj', 'v_proj', 'o_proj'])
            cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                             target_modules=targets, task_type='CAUSAL_LM')
            model = get_peft_model(model, cfg)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            log(f'LoRA 可训练参数 {trainable:,}', logp)
            params = [p for p in model.parameters() if p.requires_grad]
        else:
            # 全量微调显存需求高，开启梯度检查点以适配 8GB 显卡
            model.gradient_checkpointing_enable()
            if hasattr(model, 'enable_input_require_grads'):
                model.enable_input_require_grads()
            params = list(model.parameters())
            log(f'全量可训练参数 {sum(p.numel() for p in params):,}', logp)

        model.train()
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        idx = 0
        t0 = time.time()
        losses = []
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.accum):
                row = rows[idx % len(rows)]
                idx += 1
                prompt_ids = tok(build_prompt(tok, row, args.prompt_mode), return_tensors='pt',
                                 truncation=True, max_length=MAX_IN).input_ids
                tgt_ids = tok(row['target'], add_special_tokens=False,
                              return_tensors='pt').input_ids
                input_ids = torch.cat([prompt_ids, tgt_ids], dim=1).to('cuda')
                labels = input_ids.clone()
                labels[:, :prompt_ids.shape[1]] = -100
                out_ = model(input_ids=input_ids, labels=labels)
                loss = out_.loss / args.accum
                loss.backward()
                step_loss += float(loss.item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(step_loss)
            if step % 10 == 0 or step == 1:
                log(f'  step {step}/{args.steps} loss={step_loss:.4f} '
                    f'峰值显存={torch.cuda.max_memory_allocated()/2**30:.2f}GiB '
                    f'用时 {time.time()-t0:.0f}s', logp)
            if torch.cuda.max_memory_allocated() / 2**30 > 7.9:
                log('  显存接近上限，提前停止', logp)
                break

        if args.method == 'lora':
            model.save_pretrained(out / 'checkpoint')
        else:
            model.save_pretrained(out / 'checkpoint', safe_serialization=False)
        (out / '训练信息.json').write_text(json.dumps({
            '方法': args.method, '学习率': args.lr, '步数': args.steps,
            '梯度累积': args.accum, '损失首末': [losses[0], losses[-1]] if losses else [],
            '训练秒': round(time.time() - t0, 1),
            '峰值显存GiB': round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        log('训练完成', logp)

    # ---------------- 评测 ----------------
    model.eval()
    tests = [json.loads(l) for l in (DATA / 'test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()][:EVAL_N]
    pairs = []
    res = []
    t0 = time.time()
    with torch.inference_mode():
        for i, row in enumerate(tests, 1):
            ids = tok(build_prompt(tok, row, args.prompt_mode), return_tensors='pt', truncation=True,
                      max_length=MAX_IN).input_ids.to('cuda')
            gen = model.generate(input_ids=ids, do_sample=False,
                                 max_new_tokens=MAX_NEW,
                                 pad_token_id=tok.eos_token_id)
            raw = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True).strip()
            pred = parse_label(raw)
            pairs.append((row['target'], pred))
            res.append({'sample_id': row['sample_id'], 'gold': row['target'],
                        'raw': raw, 'pred': pred})
            if i % 25 == 0:
                log(f'  评测 {i}/{EVAL_N}', logp)
    acc = sum(1 for g, p in pairs if g == p) / len(pairs)
    f1 = macro_f1(pairs)
    report = {'方法': args.method, '学习率': args.lr, '步数': args.steps,
              '准确率': round(acc, 4), 'macro_F1': round(f1, 4),
              '解析失败': sum(1 for _, p in pairs if p is None),
              '评测题数': len(pairs), '评测秒': round(time.time() - t0, 1)}
    (out / '评测指标.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                      encoding='utf-8')
    (out / '原始预测.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in res), encoding='utf-8')
    log(f'结果: {json.dumps(report, ensure_ascii=False)}', logp)


if __name__ == '__main__':
    main()
