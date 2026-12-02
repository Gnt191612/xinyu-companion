"""从CPED官方训练分区准备兼容情感标签的增补；严格排除保留集文本及对话重合。"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from prepare_cped_external_probe import MAPPING


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))


def key(text):return ''.join(text.split())


def group(row):return (row['TV_ID'],row['Dialogue_ID'])


def main():
    parser=argparse.ArgumentParser()
    for name in ['cped','project-train','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    original=csv_rows(args.cped/'train_split.csv')
    heldout=csv_rows(args.cped/'valid_split.csv')+csv_rows(args.cped/'test_split.csv')
    forbidden_texts={key(row['Utterance']) for row in heldout}
    forbidden_groups={group(row) for row in heldout}
    for line in args.project_train.read_text(encoding='utf-8-sig').splitlines():
        row=json.loads(line)
        forbidden_texts.update(key(t['content']) for t in row['input']['history'] if t['role']=='user')
    label_sets=defaultdict(set)
    for row in original:
        if row['Emotion'] in MAPPING:label_sets[key(row['Utterance'])].add(row['Emotion'])
    pools=defaultdict(list)
    exclusions=Counter()
    for row in original:
        text=key(row['Utterance'])
        if row['Emotion'] not in MAPPING:exclusions['标签无明确对应']+=1;continue
        if not text:exclusions['空文本']+=1;continue
        if group(row) in forbidden_groups:exclusions['官方分区对话重合']+=1;continue
        if text in forbidden_texts:exclusions['与保留集或原项目用户文本精确重复']+=1;continue
        if len(label_sets[text])>1:exclusions['相同末轮文本多标签，缺少上下文无法唯一解释']+=1;continue
        pools[row['Emotion']].append(row)
    chosen=[]
    used=set()
    used_groups=Counter()
    for label in sorted(pools,key=lambda k:(len(pools[k]),k)):
        count=0
        for row in sorted(pools[label],key=lambda r:hashlib.sha256(('20261202|'+r['TV_ID']+'|'+r['Dialogue_ID']+'|'+r['Utterance_ID']).encode()).hexdigest()):
            text=key(row['Utterance'])
            if text in used or used_groups[group(row)]>=3:continue
            used.add(text);used_groups[group(row)]+=1
            chosen.append({'id':f'cped_train_supplement_{len(chosen):05d}',
                'history':[{'role':'user','content':row['Utterance'].strip()}],
                'emotion_label':MAPPING[label], 'source_label':label,
                'source_group':f"cped_{row['TV_ID']}_{row['Dialogue_ID']}",
                'source_key':[row['TV_ID'],row['Dialogue_ID'],row['Utterance_ID']],
                'source':'CPED官方训练分区，作者标注，非本助手生成；影视对话域',
                'training_scope':['emotion_label']})
            count+=1
            if count==500:break
    assert len({key(r['history'][0]['content']) for r in chosen})==len(chosen)
    (args.output/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in chosen),encoding='utf-8')
    report={'来源':'https://github.com/scutcyr/CPED','许可记录':'原仓库Apache-2.0，原文快照保留本机；本仓库不重新分发源CSV',
        '原训练行数':len(original),'排除':dict(exclusions),'新增行数':len(chosen),
        '情感分布':dict(Counter(r['emotion_label'] for r in chosen)),
        '规则':'每类最多500条；固定哈希选取；同一对话最多3条；每个末轮文本唯一；不使用验证/测试标签训练',
        'sha256':hashlib.sha256((args.output/'train.jsonl').read_bytes()).hexdigest(),
        '局限':'只适用于10个兼容类，没有care等6类；单轮文本丢失语境；多标签文本排除并不表示原标注错误；与原项目有域差异。'}
    (args.output/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
