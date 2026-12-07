# -*- coding: utf-8 -*-
"""实验三主体：1B 在 IMDB 上的提示词对照（昇腾 NPU + sdpa）。

背景：此前 IMDB 各版提示词结果（基线 76% / 改进 9% / 角色 33% / 英文 0%）
来自 attn_implementation='eager' 的昇腾轮，该配置在本平台会产出退化文本，
结论不可用。本脚本用 sdpa 重跑，输出四版提示词的准确率与原始预测。

提示词来源：课程 notebook「实验3-基于openPangu的Prompt Engineering--文本分类」
  · 基线：判断下面这句影评的情感倾向，正向输出 1，负向输出0。
  · 改进：改为输出"正向/负向"（语言模型风格）
  · 角色：加入「你是一名资深影评人」
  · 英文：整段提示词改为英文

评测：固定抽取 200 条 IMDB 测试样本，seed 固定；按预测中首个出现的关键词判分，
解析失败计错，分母固定 200。
"""
import json
import os
import random
import re
import shutil
import sys
import time
import traceback

WORK = '/mnt/workspace/guoningtong_lab3'
P = '/opt/huawei/edu-apaas/src/init/guoningtong_lab3'
MODEL_DIR = '/opt/huawei/edu-apaas/src/init/models/openPangu-Embedded-1B-V1.1'


def find_model():
    """自适应查找 1B 权重（各容器目录布局不同）。"""
    known = [
        MODEL_DIR,
        '/mnt/workspace/xixi/models/openPangu-Embedded-1B-V1.1',
        '/opt/huawei/edu-apaas/src/init/wky/models/openpangu/openPangu-Embedded-1B-V1.1',
    ]
    for home in (os.path.expanduser('~'), '/home/service', '/root'):
        hub = os.path.join(home, '.cache/huggingface/hub')
        if os.path.isdir(hub):
            for name in os.listdir(hub):
                if '1B' in name:
                    snap = os.path.join(hub, name, 'snapshots')
                    if os.path.isdir(snap):
                        for sub in os.listdir(snap):
                            known.append(os.path.join(snap, sub))
    for d in known:
        if os.path.isdir(d) and os.path.exists(os.path.join(d, 'config.json')):
            try:
                if any(f.endswith(('.safetensors', '.bin')) for f in os.listdir(d)):
                    return d
            except Exception:
                pass
    raise FileNotFoundError('未找到 1B 权重')
N = 200
SEED = 42
MAX_NEW = 16

PROMPTS = {
    'baseline': '判断下面这句影评的情感倾向，正向输出 1，负向输出0。\n影评：{text}',
    'improved': '判断下面这句影评的情感倾向，输出正向或负向。\n影评：{text}',
    'role': '你是一名资深影评人。判断下面这句影评的情感倾向，输出正向或负向。\n影评：{text}',
    'english': ('You are a senior film critic. Classify the sentiment of the following '
                'movie review. Answer with exactly one word: positive or negative.\n'
                'Review: {text}'),
}


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(WORK, 'run_imdb.log'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def parse_label(text, variant):
    """从输出中解析标签；解析失败返回 None。"""
    t = (text or '').strip().lower()
    # 去掉思考链标记
    t = re.sub(r'\[unused1[67]\]', ' ', t)
    if variant in ('baseline',):
        # 期望 1 / 0
        head = t[:40]
        if re.search(r'\b1\b', head):
            return 'Positive'
        if re.search(r'\b0\b', head):
            return 'Negative'
        return None
    head = t[:60]
    pos = head.find('positive') if variant == 'english' else head.find('正向')
    neg = head.find('negative') if variant == 'english' else head.find('负向')
    if pos < 0 and neg < 0:
        return None
    if pos >= 0 and (neg < 0 or pos < neg):
        return 'Positive'
    return 'Negative'


def main():
    os.makedirs(WORK, exist_ok=True)
    import torch
    import torch_npu  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_npu.npu.set_device(0)
    log(f'torch {torch.__version__} torch_npu {torch_npu.__version__}')

    # 数据：优先本地 jsonl，其次 HF 缓存
    data_path = os.path.join(P, 'imdb_test200.jsonl')
    if os.path.exists(data_path):
        rows = [json.loads(l) for l in open(data_path, encoding='utf-8') if l.strip()]
    else:
        from datasets import load_dataset
        ds = load_dataset('stanfordnlp/imdb', split='test')
        items = list(ds)
        random.Random(SEED).shuffle(items)
        rows = [{'text': items[i]['text'], 'label': int(items[i]['label'])} for i in range(N)]
        with open(data_path, 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    log(f'样本 {len(rows)} 条')

    mp = find_model()
    log('模型路径 ' + mp)
    tok = AutoTokenizer.from_pretrained(mp, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', low_cpu_mem_usage=True).to('npu:0').eval()
    log('模型就绪')

    summary = {}
    for variant, tpl in PROMPTS.items():
        out_path = os.path.join(WORK, f'imdb_{variant}.jsonl')
        done = set()
        if os.path.exists(out_path):
            for line in open(out_path, encoding='utf-8'):
                try:
                    done.add(json.loads(line)['idx'])
                except Exception:
                    pass
        correct = 0
        total = 0
        with open(out_path, 'a', encoding='utf-8') as fo:
            for i, r in enumerate(rows):
                if i in done:
                    continue
                text = r['text'].replace('\n', ' ')[:1200]
                gold = 'Positive' if r['label'] == 1 else 'Negative'
                t0 = time.time()
                try:
                    prompt = tpl.format(text=text)
                    msg = tok.apply_chat_template(
                        [{'role': 'system', 'content': ''},
                         {'role': 'user', 'content': prompt}],
                        tokenize=False, add_generation_prompt=True)
                    inputs = tok(msg, return_tensors='pt', truncation=True,
                                 max_length=2048).to('npu:0')
                    n_in = inputs['input_ids'].shape[1]
                    with torch.inference_mode():
                        out = model.generate(**inputs, do_sample=False,
                                             max_new_tokens=MAX_NEW,
                                             pad_token_id=tok.eos_token_id)
                    raw = tok.decode(out[0][n_in:], skip_special_tokens=True).strip()
                except Exception as e:
                    raw = ''
                    log(f'  !! {variant} #{i} {e}')
                pred = parse_label(raw, variant)
                ok = (pred == gold)
                correct += int(ok)
                total += 1
                fo.write(json.dumps({'idx': i, 'variant': variant, 'gold': gold,
                                     'raw': raw, 'pred': pred, 'ok': ok,
                                     '耗时秒': round(time.time() - t0, 2)},
                                    ensure_ascii=False) + '\n')
                fo.flush()
                if total % 25 == 0:
                    log(f'  {variant}: {total} 条，当前正确 {correct}')
        # 统计全量（含历史续跑）
        rows_all = [json.loads(l) for l in open(out_path, encoding='utf-8') if l.strip()]
        correct = sum(1 for x in rows_all if x.get('ok'))
        denom = len(rows)
        summary[variant] = {'正确': correct, '总数': denom,
                            '准确率': round(correct / denom, 4) if denom else 0,
                            '解析失败': sum(1 for x in rows_all if x.get('pred') is None)}
        log(f'{variant}: {correct}/{denom} = {summary[variant]["准确率"]:.2%}')
        with open(os.path.join(WORK, 'imdb_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            shutil.copy(os.path.join(WORK, 'imdb_summary.json'), P)
        except Exception:
            pass
    log('全部完成')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        log('FATAL ' + repr(e))
        traceback.print_exc()
        sys.exit(1)
