"""准备原生对话候选：补充场景、角色回放、分情感官方回放；不启动训练。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from transformers import AutoTokenizer


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def main():
    parser = argparse.ArgumentParser()
    for key in ['project', 'model', 'split', 'probes', 'output']:
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--official-per-class', type=int, default=12)
    parser.add_argument('--multiturn', type=Path)
    parser.add_argument('--role-corrections', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    style = '你是心语，一位温柔自然的AI陪伴助手。准确回应用户当前的意思，区分说话者和引用对象；请求你发表观点就给出观点。不要凭空猜测时间、经历、性格或记忆。只输出自然对话，不解释内部规则。'
    banned = {''.join(x['history'][-1]['content'].split()) for x in read(args.probes)}
    seen = set()
    output, excluded = [], []

    def add(row, source):
        text = ''.join(row['history'][-1]['content'].split())
        if text in banned or text in seen:
            excluded.append({'id': row['id'], 'reason': '诊断题精确重合或训练批内重复'})
            return False
        response = row['response_text']
        messages = [{'role': 'system', 'content': style}, *row['history']]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        count = len(tokenizer.encode(prompt, add_special_tokens=False)) + len(tokenizer.encode(response + tokenizer.eos_token, add_special_tokens=False))
        if count > 768:
            excluded.append({'id': row['id'], 'reason': '完整监督超过768token，未截断回答', 'tokens': count})
            return False
        seen.add(text)
        output.append({'id': row['id'], 'history': row['history'], 'response_text': response,
            'emotion_label': row['emotion_label'], 'source': source, 'tokens': count})
        return True

    for row in read(args.project / '数据/emotion_supplement_20261202/train.jsonl'):
        add(row, '本轮80条AI辅助合成增补')
    for row in read(args.project / '数据/companion_v24_clean3b/train.jsonl'):
        add(row, '历史角色回放：AI辅助合成，非新覆盖')
    if args.multiturn:
        for row in read(args.multiturn):
            add(row, '新增多轮合成场景，未经独立人工复核')
    if args.role_corrections:
        for row in read(args.role_corrections):
            add(row, '结构化角色纠正练习，模板分组，不视为独立自然语料')
    allowed = set(json.loads(args.split.read_text(encoding='utf-8'))['train'])
    official = [r for r in read(args.project / '数据/processed/train_sft.jsonl') if r['input']['id'] in allowed]
    random.Random(20261202).shuffle(official)
    quotas = Counter()
    conversations = set()
    for row in official:
        label = row['target']['emotion_label']
        conversation = row['input']['conversation_id']
        if quotas[label] >= args.official_per_class or conversation in conversations:
            continue
        if add({'id': row['input']['id'], 'history': row['input']['history'],
                'response_text': row['target']['response_text'], 'emotion_label': label}, '官方原训练分区回放'):
            quotas[label] += 1
            conversations.add(conversation)
    content = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in output)
    (args.output / 'train.jsonl').write_text(content, encoding='utf-8')
    (args.output / 'style.txt').write_text(style, encoding='utf-8')
    report = {'条数': len(output), '来源分布': dict(Counter(r['source'] for r in output)),
        '情感分布': dict(Counter(r['emotion_label'] for r in output)), '官方回放各类': dict(quotas),
        '排除数': len(excluded), '训练格式': '原生聊天，只监督response_text，无空画像/记忆标签',
        'max_length': 768, 'official_per_class': args.official_per_class,
        '数据sha256': hashlib.sha256((args.output / 'train.jsonl').read_bytes()).hexdigest(),
        '限制': '历史回放大量合成；官方回放按长度筛选，不能声称完整长对话覆盖；不作比赛格式替换，无独立人工验收。'}
    (args.output / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / 'excluded.json').write_text(json.dumps(excluded, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
