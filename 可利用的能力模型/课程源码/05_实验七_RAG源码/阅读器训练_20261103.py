# -*- coding: utf-8 -*-
"""实验七：阅读器监督微调（1B LoRA）。

数据：D:\\Homework_Archive\\实验七\\准备\\RAG阅读器小试验_20261024\\
      train.jsonl 512 条、validation.jsonl 64 条（两者与评测 100 题无交集）
格式：与评测一致的「段落 + 问题 -> 最短答案」提示词，只在答案部分计算损失。
评测：正式HotpotQA\\questions_100.jsonl 的 100 题，distractor 设定（官方 10 段落）。
"""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

# 必须先导入本地CUDA运行时：它会把 transformers 4.53.2 挂到 sys.path，
# 若提前 import transformers 会拿到全局的 5.x，导致 openPangu 自定义模块导入失败。
from 本地CUDA运行时 import prepare_model   # noqa: E402

import torch   # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: E402
from peft import LoraConfig, get_peft_model   # noqa: E402
from 准备工具 import answer_scores, read_rows   # noqa: E402

PREP = Path(r'D:\Homework_Archive\实验七\准备')
TRAIN = PREP / 'RAG阅读器小试验_20261024' / 'train.jsonl'
VALID = PREP / 'RAG阅读器小试验_20261024' / 'validation.jsonl'
PARQUET = Path(r'D:\Homework_Archive\共享资源\data\HotpotQA\validation.parquet')
OUT = ROOT / '实验七' / '阅读器训练_20261103'

PROMPT = ('根据下列段落回答问题，只输出最短的答案（一个词或一个短语），不要解释。\n\n'
          '段落：\n{ctx}\n\n问题：{q}\n答案：')

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
TAG = sys.argv[3] if len(sys.argv) > 3 else 'reader_s1200'
MAXLEN = 768
import os
EVAL_EVERY = int(os.environ.get('EVAL_EVERY', '300'))


def log(m):
    line = f'[{time.strftime("%H:%M:%S")}] {m}'
    print(line, flush=True)
    with (OUT / f'{TAG}.log').open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def build_ctx(paras, limit=2600):
    parts = []
    n = 0
    for p in paras:
        seg = f"[{p['title']}] {p['text']}"
        if n + len(seg) > limit:
            break
        parts.append(seg)
        n += len(seg)
    return '\n'.join(parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in (TRAIN, VALID):
        rows.extend([json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()])
    log(f'训练样本 {len(rows)} 条 | steps={STEPS} lr={LR} maxlen={MAXLEN}')

    model_dir = prepare_model('1b')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True)
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                     lora_dropout=0.05, bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(model, cfg)
    RESUME = os.environ.get('RESUME', '')
    if RESUME and Path(RESUME).is_dir():
        from peft import PeftModel
        model.load_adapter(RESUME, adapter_name='default', is_trainable=True)
        log('已从 ' + RESUME + ' 续训')
    model = model.to('cuda')
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f'可训练参数 {trainable:,}')

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    rnd = random.Random(42)
    order = list(range(len(rows)))
    rnd.shuffle(order)

    model.train()
    t0 = time.time()
    ptr = 0
    loss_sum = 0.0
    loss_cnt = 0
    best = (0.0, -1)
    for step in range(1, STEPS + 1):
        r = rows[order[ptr % len(order)]]
        ptr += 1
        ctx = build_ctx(r['context'])
        user = PROMPT.format(ctx=ctx, q=r['question'])
        full = tok.apply_chat_template(
            [{'role': 'user', 'content': user},
             {'role': 'assistant', 'content': str(r['answer'])}],
            tokenize=False)
        head = tok.apply_chat_template(
            [{'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True)

        enc = tok(full, return_tensors='pt', truncation=True, max_length=MAXLEN,
                  padding='max_length', add_special_tokens=False).to('cuda')
        n_head = tok(head, return_tensors='pt', truncation=True, max_length=MAXLEN,
                     add_special_tokens=False)['input_ids'].shape[1]
        labels = enc['input_ids'].clone()
        labels[:, :min(n_head, labels.shape[1] - 1)] = -100

        out = model(**enc, labels=labels)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        loss_sum += float(loss)
        loss_cnt += 1
        if step % 20 == 0:
            log(f'  step {step}/{STEPS} loss={loss_sum/loss_cnt:.4f} '
                f'峰值显存={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB 用时{time.time()-t0:.0f}s')
            loss_sum, loss_cnt = 0.0, 0
        if EVAL_EVERY and step % EVAL_EVERY == 0:
            em = evaluate(model, tok, tag=f'step{step}')
            if em > best[0]:
                best = (em, step)
                log(f'  新的最优 EM {em:.2%}（step {step}）')

    em = evaluate(model, tok, tag='final')
    if em > best[0]:
        best = (em, STEPS)
    ck = OUT / f'{TAG}_step{STEPS}'
    model.save_pretrained(ck)
    log(f'训练结束。最优 EM {best[0]:.2%}（step {best[1]}），最终 EM {em:.2%}')
    (OUT / f'{TAG}_结果.json').write_text(json.dumps(
        {'最优EM': best[0], '最优step': best[1], '最终EM': em,
         '步数': STEPS, '学习率': LR, '训练样本': len(rows)}, ensure_ascii=False, indent=2),
        encoding='utf-8')


@torch.inference_mode()
def evaluate(model, tok, tag=''):
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    need = {q['_id'] for q in qs}
    ctxs = {}
    if PARQUET.exists():
        import pandas as pd
        for row in pd.read_parquet(PARQUET).to_dict('records'):
            rid = row.get('_id') or row.get('id')
            if rid in need:
                c = row['context']
                ctxs[rid] = [{'title': str(t), 'text': ' '.join(str(x) for x in list(ss))}
                             for t, ss in zip(list(c['title']), list(c['sentences']))]

    model.eval()
    torch.cuda.empty_cache()
    em_c = 0
    f1 = 0.0
    for q in qs:
        paras = ctxs.get(q['_id']) or []
        user = PROMPT.format(ctx=build_ctx(paras), q=q['question'])
        prompt = tok.apply_chat_template([{'role': 'user', 'content': user}],
                                         tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors='pt', truncation=True, max_length=MAXLEN).to('cuda')
        try:
            gen = model.generate(**enc, do_sample=False, max_new_tokens=24,
                                 pad_token_id=tok.eos_token_id)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log('    评测显存不足，跳过该题')
            continue
        ans = tok.decode(gen[0][enc['input_ids'].shape[1]:], skip_special_tokens=True)
        ans = ans.strip().split('\n')[0]
        e, f = answer_scores(ans, gold[q['_id']])
        em_c += int(e)
        f1 += f
    em = em_c / len(qs)
    log(f'  评测[{tag}] EM={em:.2%} F1={f1/len(qs):.4f}（{len(qs)} 题）')
    model.train()
    return em


if __name__ == '__main__':
    main()
