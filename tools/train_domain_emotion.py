"""CPU受控跨域增补：原项目训练分区+CPED训练增补；外部验证只评价，不改训练。"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from threadpoolctl import threadpool_limits
from prepare_cped_external_probe import MAPPING


def read(path):return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def main():
    parser=argparse.ArgumentParser()
    for key in ['data','split','supplement','external-validation','output']:
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--domain-only',action='store_true',help='只训练CPED十类专用头，不能作为项目十六类替代')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    by_id={r['input']['id']:r for r in read(args.data)}
    split=json.loads(args.split.read_text(encoding='utf-8'))
    latest=lambda history:next(t['content'].strip() for t in reversed(history) if t['role']=='user')
    train=[by_id[k] for k in split['train']];dev=[by_id[k] for k in split['dev']]
    xtexts=[latest(r['input']['history']) for r in train];y=[r['target']['emotion_label'] for r in train]
    dtexts=[latest(r['input']['history']) for r in dev];dy=[r['target']['emotion_label'] for r in dev]
    extra=read(args.supplement)
    ex=[latest(r['history']) for r in extra];ey=[r['emotion_label'] for r in extra]
    with args.external_validation.open(encoding='utf-8-sig',newline='') as handle:external=list(csv.DictReader(handle))
    external=[r for r in external if r['Emotion'] in MAPPING and r['Utterance'].strip()]
    etexts=[r['Utterance'].strip() for r in external];etruth=[MAPPING[r['Emotion']] for r in external]
    assert not {''.join(t.split()) for t in ex}&{''.join(t.split()) for t in dtexts+etexts},'训练增补与保留文本重合'
    report={'说明':'端到端数据增补对照：每方案在各自训练文本拟合词表、按各自训练标签算balanced权重；这两项随增补一起变化，不宣称单一因素因果。只训练两次，不按外部结果改参数。',
        '原训练数':len(train),'增补数':len(extra),'原开发数':len(dev),'CPED验证数':len(external),
        '增补分布':dict(Counter(ey)),'增补sha256':hashlib.sha256(args.supplement.read_bytes()).hexdigest(),'runs':{}}
    with threadpool_limits(limits=1):
        variants=[('cped_only',ex,ey)] if args.domain_only else [('original',xtexts,y),('cped_augmented',xtexts+ex,y+ey)]
        report['domain_only']=args.domain_only
        for name,texts,labels in variants:
            started=time.monotonic()
            vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=3,max_features=60000,sublinear_tf=True,dtype=np.float32)
            features=vectorizer.fit_transform(texts)
            model=LogisticRegression(C=4,class_weight='balanced',max_iter=400,solver='lbfgs',random_state=42)
            model.fit(features,labels)
            scores={}
            for part,part_text,truth,order in [('project_dev',dtexts,dy,sorted(set(y))),('cped_validation',etexts,etruth,sorted(set(etruth)))]:
                pred=model.predict(vectorizer.transform(part_text))
                scores[part]={'samples':len(truth),'accuracy':accuracy_score(truth,pred),
                    'macro_f1':f1_score(truth,pred,labels=order,average='macro',zero_division=0),
                    '每类':classification_report(truth,pred,labels=order,output_dict=True,zero_division=0),
                    '未覆盖类别预测数':sum(p not in order for p in pred)}
                (args.output/f'{name}_{part}_predictions.json').write_text(json.dumps([
                    {'index':i,'truth':t,'prediction':str(p)} for i,(t,p) in enumerate(zip(truth,pred))],ensure_ascii=False),encoding='utf-8')
            report['runs'][name]={'scores':scores,'seconds':time.monotonic()-started,'iterations':model.n_iter_.tolist(),
                'trained_classes':model.classes_.tolist(),'training_samples':len(labels)}
            joblib.dump({'vectorizer':vectorizer,'emotion':model,'mode':'latest'},args.output/f'{name}.joblib',compress=3)
            (args.output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            print(name,{k:v['macro_f1'] for k,v in scores.items()},flush=True)


if __name__=='__main__':main()
