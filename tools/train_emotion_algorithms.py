"""单线程CPU分类器对照，不使用官方验证集，不改部署。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.sparse import vstack
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def latest(history):
    return next(t['content'].strip() for t in reversed(history) if t['role'] == 'user')


def main():
    parser = argparse.ArgumentParser()
    for name in ['data', 'split', 'supplement', 'baseline', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {r['input']['id']: r for r in read(args.data)}
    split = json.loads(args.split.read_text(encoding='utf-8'))
    train, dev = [[rows[k] for k in split[part]] for part in ['train', 'dev']]
    extra = read(args.supplement)
    base = joblib.load(args.baseline)
    vectorizer = base['vectorizer']
    y = np.array([r['target']['emotion_label'] for r in train])
    truth = [r['target']['emotion_label'] for r in dev]
    ey = np.array([r['emotion_label'] for r in extra])
    counts = Counter(y)
    weights = {k: len(y) / (len(counts) * v) for k, v in counts.items()}
    report = {'说明': '固定原训练词表及既有会话级开发划分。开发集已用于多轮比较，不能称最终独立评价；不读取官方验证集。',
              '参数方案': '固定LinearSVC C=1与ComplementNB alpha=1，无网格搜索；另比较SVM增补80条。', 'runs': {}}
    with threadpool_limits(limits=1):
        x = vectorizer.transform([latest(r['input']['history']) for r in train])
        dx = vectorizer.transform([latest(r['input']['history']) for r in dev])
        ex = vectorizer.transform([latest(r['history']) for r in extra])
        variants = [('logistic_reference', base['emotion'], x, y),
            ('linear_svm', LinearSVC(C=1, class_weight=weights, random_state=42, dual='auto', max_iter=4000), x, y),
            ('linear_svm_augmented', LinearSVC(C=1, class_weight=weights, random_state=42, dual='auto', max_iter=4000),
             vstack([x, ex]).tocsr(), np.concatenate([y, ey])),
            ('complement_nb', ComplementNB(alpha=1), x, y)]
        for name, model, features, labels in variants:
            started = time.monotonic()
            if name != 'logistic_reference':
                model.fit(features, labels)
            pred = model.predict(dx)
            report['runs'][name] = {'accuracy': accuracy_score(truth, pred),
                'macro_f1': f1_score(truth, pred, labels=sorted(counts), average='macro', zero_division=0),
                '每类': classification_report(truth, pred, labels=sorted(counts), output_dict=True, zero_division=0),
                '样本数': len(dev), '训练样本数': len(labels), '秒': time.monotonic() - started,
                '有概率输出': hasattr(model, 'predict_proba')}
            joblib.dump({'vectorizer': vectorizer, 'emotion': model, 'mode': 'latest'}, args.output / f'{name}.joblib', compress=3)
            (args.output / f'{name}_predictions.json').write_text(json.dumps([
                {'id': r['input']['id'], 'truth': t, 'prediction': str(p)} for r, t, p in zip(dev, truth, pred)], ensure_ascii=False), encoding='utf-8')
            (args.output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print(name, report['runs'][name]['macro_f1'], flush=True)


if __name__ == '__main__':
    main()
