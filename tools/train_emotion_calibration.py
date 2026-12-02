"""CPU温度校准：校准分区来自训练内部的独立会话，不以开发集拟合温度。"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    for key in ['data', 'split', 'output']:
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {r['input']['id']: r for r in [json.loads(s) for s in args.data.read_text(encoding='utf-8-sig').splitlines() if s.strip()]}
    outer = json.loads(args.split.read_text(encoding='utf-8'))
    training = [rows[k] for k in outer['train']]
    dev = [rows[k] for k in outer['dev']]
    text = lambda r: next(t['content'].strip() for t in reversed(r['input']['history']) if t['role'] == 'user')
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=20261205).split(training,
        groups=[r['input']['conversation_id'] for r in training]))
    calibration_texts = {text(training[i]) for i in b}
    fit = [training[i] for i in a if text(training[i]) not in calibration_texts]
    calibration = [training[i] for i in b]
    report = {'说明': '训练内部按会话另留20%校准；词表与分类器只拟合剩余训练数据，温度只拟合校准数据。原开发集不用于拟合。此模型训练量不同于先前全训练子集，不作直接归因比较。',
        '训练数':len(fit),'校准数':len(calibration),'开发数':len(dev),'runs':{}}
    with threadpool_limits(limits=1):
        vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=3,max_features=60000,sublinear_tf=True,dtype=np.float32)
        x=vectorizer.fit_transform([text(r) for r in fit])
        model=LogisticRegression(C=4,class_weight='balanced',max_iter=400,random_state=42,solver='lbfgs')
        started=time.monotonic()
        model.fit(x,[r['target']['emotion_label'] for r in fit])
        mapping={k:i for i,k in enumerate(model.classes_)}
        cy=np.array([mapping[r['target']['emotion_label']] for r in calibration])
        dy=np.array([mapping[r['target']['emotion_label']] for r in dev])
        cl=model.decision_function(vectorizer.transform([text(r) for r in calibration]))
        dl=model.decision_function(vectorizer.transform([text(r) for r in dev]))
        def nll(prob,y):
            return float(-np.log(np.maximum(prob[np.arange(len(y)),y],1e-12)).mean())
        result=minimize_scalar(lambda log_t:nll(softmax(cl/np.exp(log_t),axis=1),cy),bounds=(-2,2),method='bounded')
        assert result.success
        temperature=float(np.exp(result.x))
        for name,t in [('raw',1.0),('calibrated',temperature)]:
            prob=softmax(dl/t,axis=1)
            pred=prob.argmax(axis=1)
            confidence=prob.max(axis=1)
            correct=pred==dy
            ece=0.0
            for low in np.linspace(0,0.9,10):
                mask=(confidence>=low)&(confidence<low+0.1 if low<0.9 else confidence<=1.0)
                if mask.any():ece+=float(mask.mean()*abs(correct[mask].mean()-confidence[mask].mean()))
            report['runs'][name]={'accuracy':accuracy_score(dy,pred),'macro_f1':f1_score(dy,pred,labels=list(range(len(mapping))),average='macro',zero_division=0),
                'nll':nll(prob,dy),'brier':float(((prob-np.eye(len(mapping))[dy])**2).sum(axis=1).mean()),'ece_10bins':ece,'selective':{}}
            for threshold in [.6,.8]:
                mask=confidence>=threshold
                report['runs'][name]['selective'][str(threshold)]={'保留数':int(mask.sum()),'覆盖率':float(mask.mean()),
                    '保留样本准确率':float(correct[mask].mean()) if mask.any() else None,'高置信错判数':int((mask&~correct).sum())}
        assert np.array_equal(softmax(dl,axis=1).argmax(1),softmax(dl/temperature,axis=1).argmax(1))
        report.update(temperature=temperature,训练校准秒=time.monotonic()-started,数据sha256=hashlib.sha256(args.data.read_bytes()).hexdigest())
        joblib.dump({'vectorizer':vectorizer,'emotion':model,'temperature':temperature,'mode':'latest'},args.output/'calibrated.joblib',compress=3)
        (args.output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        (args.output/'划分.json').write_text(json.dumps({'fit':[r['input']['id'] for r in fit],
            'calibration':[r['input']['id'] for r in calibration],'dev':outer['dev']},ensure_ascii=False),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
