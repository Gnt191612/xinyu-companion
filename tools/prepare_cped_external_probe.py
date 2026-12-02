"""冻结CPED外部域诊断：预先限定标签对应、样本预算和精确去重，不参与训练。"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path


MAPPING = {'happy': 'joy', 'grateful': 'gratitude', 'relaxed': 'relaxed', 'neutral': 'neutral',
           'anger': 'anger', 'worried': 'anxiety', 'astonished': 'surprise', 'fear': 'fear',
           'sadness': 'sadness', 'disgust': 'disgust'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--original-train', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    existing = set()
    for line in args.original_train.read_text(encoding='utf-8-sig').splitlines():
        row = json.loads(line)
        existing.update(''.join(t['content'].split()) for t in row['input']['history'] if t['role'] == 'user')
    with args.csv.open(encoding='utf-8-sig', newline='') as handle:
        original = list(csv.DictReader(handle))
    groups = defaultdict(list)
    exclusions = Counter()
    for row in original:
        if row['Emotion'] not in MAPPING:
            exclusions['标签无明确对应'] += 1
            continue
        text = row['Utterance'].strip()
        if not text:
            exclusions['文本为空'] += 1
            continue
        if ''.join(text.split()) in existing:
            exclusions['与项目原训练用户文本精确重合'] += 1
            continue
        groups[row['Emotion']].append(row)
    chosen = []
    used_dialogues, used_texts = set(), set()
    for label in sorted(groups, key=lambda k: (len(groups[k]), k)):
        picked = 0
        ordered = sorted(groups[label], key=lambda r: hashlib.sha256(
            ('20261202|' + r['TV_ID'] + '|' + r['Dialogue_ID'] + '|' + r['Utterance_ID']).encode()).hexdigest())
        for row in ordered:
            dialogue = (row['TV_ID'], row['Dialogue_ID'])
            text = ''.join(row['Utterance'].split())
            if dialogue in used_dialogues or text in used_texts:
                continue
            used_dialogues.add(dialogue)
            used_texts.add(text)
            chosen.append({'input': {'id': f'cped_external_{len(chosen):04d}',
                'conversation_id': f"cped_{row['TV_ID']}_{row['Dialogue_ID']}",
                'history': [{'role': 'user', 'content': row['Utterance'].strip()}]},
                'target': {'emotion_label': MAPPING[label]}, 'source_label': label,
                'source_key': [row['TV_ID'], row['Dialogue_ID'], row['Utterance_ID']]})
            picked += 1
            if picked == 50:
                break
    (args.output / 'inputs_targets.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in chosen), encoding='utf-8')
    audit = {'原CSV条数': len(original), '映射': MAPPING, '筛选排除': dict(exclusions),
        '冻结条数': len(chosen), '标签分布': dict(Counter(r['target']['emotion_label'] for r in chosen)),
        '原文件sha256': hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        '冻结文件sha256': hashlib.sha256((args.output/'inputs_targets.jsonl').read_bytes()).hexdigest(),
        '规则': '每类最多50条，按固定哈希顺序，稀少类别先选；同一TV/对话最多一条，全批末轮文本唯一',
        '限制': '影视对话外部域诊断，不是陪伴自然对话分布；未覆盖care等6类；仅文本可能缺少视听情境。预训练污染未知，不称绝对未见。',
        '用途': '仅评价，禁止混入训练或据此调整本轮冻结候选参数；不重新分发原CSV'}
    (args.output/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False))


if __name__ == '__main__':
    main()
