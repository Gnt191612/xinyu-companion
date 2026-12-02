"""CPU融合对照：检验冻结语义特征能否补充字符特征，不读取官方验证集。"""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    for key in ['data', 'features', 'split', 'baseline', 'output']:
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(s) for s in args.data.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    ids = json.loads((args.features / 'ids.json').read_text(encoding='utf-8'))
    assert ids == [r['input']['id'] for r in rows]
    assert np.load(args.features / 'completed.npy').all()
    embedding = np.load(args.features / 'features.npy', mmap_mode='r')
    lookup = {k: i for i, k in enumerate(ids)}
    split = json.loads(args.split.read_text(encoding='utf-8'))
    train, dev = [[lookup[k] for k in split[part]] for part in ['train', 'dev']]
    labels = np.array([r['target']['emotion_label'] for r in rows])
    counts = Counter(labels[train])
    weights = {k: len(train) / (len(counts) * v) for k, v in counts.items()}
    texts = [next(t['content'].strip() for t in reversed(r['input']['history']) if t['role'] == 'user') for r in rows]
    baseline = joblib.load(args.baseline)
    vectorizer = baseline['vectorizer']
    report = {'说明': '固定原训练词表、同一会话划分和完整类别权重，C=4。语义块先按行归一化，再给0.5权重；未搜索融合权重。开发集非新盲测。', 'runs': {}}
    with threadpool_limits(limits=1):
        x = vectorizer.transform([texts[i] for i in train])
        dx = vectorizer.transform([texts[i] for i in dev])
        for name in ['raw_semantic', 'standardized_semantic']:
            started = time.monotonic()
            ex, edx = embedding[train], embedding[dev]
            scaler = None
            if name == 'standardized_semantic':
                scaler = StandardScaler()
                ex = scaler.fit_transform(ex)
                edx = scaler.transform(edx)
            combined = hstack([x, csr_matrix(normalize(ex) * 0.5)]).tocsr()
            dev_combined = hstack([dx, csr_matrix(normalize(edx) * 0.5)]).tocsr()
            del ex, edx
            model = LogisticRegression(C=4, class_weight=weights, max_iter=400, random_state=42, solver='lbfgs')
            model.fit(combined, labels[train])
            pred = model.predict(dev_combined)
            report['runs'][name] = {'accuracy': accuracy_score(labels[dev], pred),
                'macro_f1': f1_score(labels[dev], pred, labels=sorted(counts), average='macro', zero_division=0),
                '每类': classification_report(labels[dev], pred, labels=sorted(counts), output_dict=True, zero_division=0),
                '秒': time.monotonic() - started, '迭代次数': model.n_iter_.tolist()}
            joblib.dump({'vectorizer': vectorizer, 'scaler': scaler, 'semantic_weight': 0.5, 'classifier': model,
                'feature_metadata': json.loads((args.features / 'metadata.json').read_text(encoding='utf-8'))}, args.output / f'{name}.joblib', compress=3)
            (args.output / f'{name}_predictions.json').write_text(json.dumps([
                {'id': ids[i], 'truth': labels[i], 'prediction': str(value)} for i, value in zip(dev, pred)], ensure_ascii=False), encoding='utf-8')
            (args.output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print(name, report['runs'][name]['macro_f1'], flush=True)
            del combined, dev_combined, model
            gc.collect()


if __name__ == '__main__':
    main()
