"""CPU配对实验：固定划分、词表、类别权重，检验合成增补的实际收益。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from threadpoolctl import threadpool_limits


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def latest(row):
    return next(t['content'].strip() for t in reversed(row['history']) if t['role'] == 'user')


def main():
    parser = argparse.ArgumentParser()
    for name in ['data', 'split', 'supplement', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {r['input']['id']: r for r in read(args.data)}
    split = json.loads(args.split.read_text(encoding='utf-8'))
    train, dev = [[rows[k] for k in split[part]] for part in ['train', 'dev']]
    extra = read(args.supplement)
    old_texts = {''.join(latest(r['input']).split()) for r in rows.values()}
    assert all(''.join(latest(r).split()) not in old_texts for r in extra), '补充文本与旧数据精确重复'
    xtexts, dtexts = [[latest(r['input']) for r in part] for part in [train, dev]]
    y = np.array([r['target']['emotion_label'] for r in train])
    dy = [r['target']['emotion_label'] for r in dev]
    ey = np.array([r['emotion_label'] for r in extra])
    counts = Counter(y)
    weights = {k: len(y) / (len(counts) * v) for k, v in counts.items()}
    assert set(ey).issubset(counts)
    report = {'说明': 'CPU单线程；固定既有开发划分、训练词表和原训练类别权重；只添加合成训练行，不读取官方验证或测试。开发集已反复使用，非最终独立验收。',
        '训练数': len(train), '开发数': len(dev), '增补数': len(extra),
        '增补sha256': hashlib.sha256(args.supplement.read_bytes()).hexdigest(), 'runs': {}}
    with threadpool_limits(limits=1):
        vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), min_df=3,
            max_features=60000, sublinear_tf=True, dtype=np.float32)
        x = vectorizer.fit_transform(xtexts)
        dx = vectorizer.transform(dtexts)
        ex = vectorizer.transform([latest(r) for r in extra])
        for name, features, labels in [('baseline', x, y), ('augmented', vstack([x, ex]).tocsr(), np.concatenate([y, ey]))]:
            started = time.monotonic()
            model = LogisticRegression(C=4, max_iter=400, random_state=42, solver='lbfgs', class_weight=weights)
            model.fit(features, labels)
            predictions = model.predict(dx)
            report['runs'][name] = {'accuracy': accuracy_score(dy, predictions),
                'macro_f1': f1_score(dy, predictions, labels=sorted(counts), average='macro', zero_division=0),
                '每类': classification_report(dy, predictions, labels=sorted(counts), output_dict=True, zero_division=0),
                '秒': time.monotonic() - started, '迭代次数': model.n_iter_.tolist()}
            joblib.dump({'vectorizer': vectorizer, 'emotion': model, 'mode': 'latest'}, args.output / f'{name}.joblib', compress=3)
            (args.output / f'{name}_predictions.json').write_text(json.dumps([
                {'id': r['input']['id'], 'truth': truth, 'prediction': str(pred)}
                for r, truth, pred in zip(dev, dy, predictions)], ensure_ascii=False), encoding='utf-8')
            (args.output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print(name, report['runs'][name]['macro_f1'], flush=True)


if __name__ == '__main__':
    main()
