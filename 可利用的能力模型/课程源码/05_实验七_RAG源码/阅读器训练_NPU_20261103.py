# -*- coding: utf-8 -*-
"""实验七 阅读器微调（昇腾 NPU 版）。

数据：train_compact.jsonl（576 条，question/answer/context 已截断）
模型：/opt/huawei/edu-apaas/src/init/exp5_sft/openPangu-Embedded-1B-V1.1
评测：holdout_100.jsonl（100 题，distractor 设定）
"""
import json
import os
import random
import sys
import time

WORK = '/opt/huawei/edu-apaas/src/init/reader7'
DATA = os.path.join(WORK, 'train_compact.jsonl')
HOLD = os.path.join(WORK, 'holdout_100.jsonl')
OUT = os.path.join(WORK, 'out')
MODEL_CANDIDATES = [
    '/opt/huawei/edu-apaas/src/init/exp5_sft/openPangu-Embedded-1B-V1.1',
    '/opt/huawei/edu-apaas/src/init/models/openPangu-Embedded-1B-V1.1',
    '/opt/huawei/edu-apaas/src/init/AI_Experiment3/models/openPangu-Embedded-1B-V1.1',
]
STEPS = int(os.environ.get('STEPS', '1200'))
LR = float(os.environ.get('LR', '1e-4'))
MAXLEN = int(os.environ.get('MAXLEN', '768'))
LOG = os.path.join(WORK, 'train.log')

PROMPT = ('根据下列段落回答问题，只输出最短的答案（一个词或一个短语），不要解释。\n\n'
          '段落：\n{ctx}\n\n问题：{q}\n答案：')


def log(m):
    line = '[%s] %s' % (time.strftime('%H:%M:%S'), m)
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def find_model():
    for p in MODEL_CANDIDATES:
        if os.path.isdir(p):
            return p
    import glob
    hits = glob.glob('/opt/huawei/edu-apaas/src/init/**/openPangu-Embedded-1B-V1.1',
                     recursive=True)
    return hits[0] if hits else None


def norm(s):
    import re
    s = (s or '').strip().lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = re.sub(r'[^a-z0-9\u4e00-\u9fff ]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def em_f1(pred, gold):
    from collections import Counter
    p, g = norm(pred), norm(gold)
    if not p or not g:
        return 0, 0.0
    if p == g:
        return 1, 1.0
    pc, gc = Counter(p.split()), Counter(g.split())
    common = sum((pc & gc).values())
    if common == 0:
        return 0, 0.0
    prec, rec = common / sum(pc.values()), common / sum(gc.values())
    return 0, 2 * prec * rec / (prec + rec)


def main():
    os.makedirs(OUT, exist_ok=True)
    import warnings
    warnings.filterwarnings('ignore')
    import torch
    import torch_npu
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    torch.npu.set_device(0)
    mp = find_model()
    log('模型路径 ' + str(mp))
    log('torch %s torch_npu %s' % (torch.__version__, torch_npu.__version__))

    rows = [json.loads(l) for l in open(DATA, encoding='utf-8') if l.strip()]
    hold = [json.loads(l) for l in open(HOLD, encoding='utf-8') if l.strip()]
    log('训练 %d 条 | 评测 %d 条 | steps=%d lr=%g maxlen=%d'
        % (len(rows), len(hold), STEPS, LR, MAXLEN))

    tok = AutoTokenizer.from_pretrained(mp, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        mp, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        low_cpu_mem_usage=True)
    cfg = LoraConfig(r=8, lora_alpha=16,
                     target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                     lora_dropout=0.05, bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(model, cfg).to('npu:0')
    log('可训练参数 %s' % format(sum(p.numel() for p in model.parameters()
                                   if p.requires_grad), ','))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    rnd = random.Random(42)
    order = list(range(len(rows)))
    rnd.shuffle(order)

    def evaluate(tag):
        model.eval()
        em_c, f1s = 0, 0.0
        for r in hold:
            user = PROMPT.format(ctx=r['c'], q=r['q'])
            prompt = tok.apply_chat_template([{'role': 'user', 'content': user}],
                                             tokenize=False, add_generation_prompt=True)
            enc = tok(prompt, return_tensors='pt', truncation=True,
                      max_length=MAXLEN).to('npu:0')
            with torch.inference_mode():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=24,
                                     pad_token_id=tok.eos_token_id)
            ans = tok.decode(gen[0][enc['input_ids'].shape[1]:],
                             skip_special_tokens=True).strip().split('\n')[0]
            e, f = em_f1(ans, r['a'])
            em_c += e
            f1s += f
        em = em_c / len(hold)
        log('  评测[%s] EM=%.2f%% F1=%.4f' % (tag, em * 100, f1s / len(hold)))
        model.train()
        return em

    model.train()
    t0 = time.time()
    ptr, ls, lc, best = 0, 0.0, 0, (0.0, -1)
    for step in range(1, STEPS + 1):
        r = rows[order[ptr % len(order)]]
        ptr += 1
        user = PROMPT.format(ctx=r['c'], q=r['q'])
        full = tok.apply_chat_template([{'role': 'user', 'content': user},
                                        {'role': 'assistant', 'content': str(r['a'])}],
                                       tokenize=False)
        head = tok.apply_chat_template([{'role': 'user', 'content': user}],
                                       tokenize=False, add_generation_prompt=True)
        enc = tok(full, return_tensors='pt', truncation=True, max_length=MAXLEN,
                  add_special_tokens=False).to('npu:0')
        nh = tok(head, return_tensors='pt', truncation=True, max_length=MAXLEN,
                 add_special_tokens=False)['input_ids'].shape[1]
        labels = enc['input_ids'].clone()
        labels[:, :min(nh, labels.shape[1] - 1)] = -100
        loss = model(**enc, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        ls += float(loss)
        lc += 1
        if step % 20 == 0:
            log('  step %d/%d loss=%.4f 用时%.0fs' % (step, STEPS, ls / lc, time.time() - t0))
            ls, lc = 0.0, 0
        if step % 300 == 0:
            em = evaluate('step%d' % step)
            if em > best[0]:
                best = (em, step)
                model.save_pretrained(os.path.join(OUT, 'best_step%d' % step))
                log('  已保存最优 EM=%.2f%%' % (em * 100))
    em = evaluate('final')
    model.save_pretrained(os.path.join(OUT, 'final'))
    log('完成：最优 EM %.2f%%（step %d），最终 %.2f%%' % (best[0] * 100, best[1], em * 100))
    json.dump({'best_em': best[0], 'best_step': best[1], 'final_em': em,
               'steps': STEPS, 'lr': LR, 'n': len(rows)},
              open(os.path.join(OUT, 'result.json'), 'w'), ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
