# -*- coding: utf-8 -*-
"""提示词探针：在 20 条样本上试多种提示词，找出基座能稳定输出「正向/负向」的格式。"""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

from 本地CUDA运行时 import prepare_model   # noqa: E402
import torch                     # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: E402

DATA = Path(r'D:\Homework_Archive\实验五\准备\正式IMDB划分')
N = 20
MAX_IN = 192
MAX_NEW = 8

VARIANTS = {
    'A_原样data': None,   # 用数据里的 data 字段
    'B_系统约束': {'sys': '你是一个情感分类助手，只输出「正向」或「负向」，不输出任何其他内容。',
                 'user': '影评：{review}\n情感：'},
    'C_直接问答': {'sys': '',
                 'user': '判断下面影评的情感倾向，只回答一个词：正向 或 负向。\n影评：{review}\n答案：'},
    'D_带选项': {'sys': '你是情感分类器。',
               'user': '影评：{review}\n请从「正向」「负向」中选择一个作为答案，只输出该词。'},
}


def parse(text, labels=('正向', '负向')):
    t = (text or '').strip()
    for lab in labels:
        if t.startswith(lab):
            return lab
    for lab in labels:
        if lab in t[:6]:
            return lab
    return None


def main():
    model_dir = prepare_model('1b')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                        trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        low_cpu_mem_usage=True).to('cuda').eval()

    rows = [json.loads(l) for l in (DATA / 'test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()][:N]
    out = {}
    for name, cfg in VARIANTS.items():
        correct = 0
        failed = 0
        samples = []
        for row in rows:
            review = row['text'].split('\n', 1)[-1][:900]
            if cfg is None:
                msgs = row.get('data') or [{'role': 'user', 'content': row['text']}]
            else:
                msgs = []
                if cfg['sys']:
                    msgs.append({'role': 'system', 'content': cfg['sys']})
                msgs.append({'role': 'user', 'content': cfg['user'].format(review=review)})
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors='pt', truncation=True,
                      max_length=MAX_IN).to('cuda')
            with torch.inference_mode():
                gen = model.generate(**ids, do_sample=False, max_new_tokens=MAX_NEW,
                                     pad_token_id=tok.eos_token_id)
            raw = tok.decode(gen[0][ids['input_ids'].shape[1]:], skip_special_tokens=True).strip()
            pred = parse(raw)
            if pred is None:
                failed += 1
            elif pred == row['target']:
                correct += 1
            if len(samples) < 3:
                samples.append({'gold': row['target'], 'pred': pred, 'raw': raw[:40]})
        out[name] = {'正确': correct, '解析失败': failed, '总数': N,
                     '准确率': round(correct / N, 3), '样例': samples}
        print(f'{name}: 正确 {correct}/{N}, 解析失败 {failed}', flush=True)
        for s in samples:
            print(f'    gold={s["gold"]} pred={s["pred"]} raw={s["raw"]!r}', flush=True)
    (ROOT / '实验五' / '重训_20261101' / '提示词探针.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写出 提示词探针.json')


if __name__ == '__main__':
    main()
