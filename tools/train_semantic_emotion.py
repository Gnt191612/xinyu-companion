"""在冻结语义特征上训练CPU分类头，复用既有会话划分，不读取官方验证集。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    for key in ['data', 'features', 'split', 'output']:
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--standardize', action='store_true')
    parser.add_argument('--pooling', nargs='+', choices=['mean', 'last', 'mean_last'], default=['mean', 'last', 'mean_last'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(s) for s in args.data.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    metadata = json.loads((args.features / 'metadata.json').read_text(encoding='utf-8'))
    assert metadata['data_sha256'] == hashlib.sha256(args.data.read_bytes()).hexdigest(), '特征与数据版本不同'
    ids = json.loads((args.features / 'ids.json').read_text(encoding='utf-8'))
    assert ids == [r['input']['id'] for r in rows]
    assert np.load(args.features / 'completed.npy').all(), '特征提取未全量完成'
    embeddings = np.load(args.features / 'features.npy', mmap_mode='r')
    assert np.isfinite(embeddings).all()
    split = json.loads(args.split.read_text(encoding='utf-8'))
    lookup = {v: i for i, v in enumerate(ids)}
    train, dev = [[lookup[v] for v in split[k]] for k in ['train', 'dev']]
    labels = np.array([r['target']['emotion_label'] for r in rows])
    counts = Counter(labels[train])
    weights = {k: len(train) / (len(counts) * v) for k, v in counts.items()}
    half = embeddings.shape[1] // 2
    report = {'说明': '冻结已有NF4基座，不训练大模型参数；只在原训练子集拟合CPU分类头。开发集已用于历史选型，不是新盲测。',
        '训练数': len(train), '开发数': len(dev), '特征维数': embeddings.shape[1], '标准化': args.standardize, 'runs': {}}
    with threadpool_limits(limits=1):
        for name, columns in [('mean', slice(0, half)), ('last', slice(half, None)), ('mean_last', slice(None))]:
            if name not in args.pooling:
                continue
            started = time.monotonic()
            train_x, dev_x = embeddings[train, columns], embeddings[dev, columns]
            scaler = None
            if args.standardize:
                scaler = StandardScaler()
                train_x = scaler.fit_transform(train_x)
                dev_x = scaler.transform(dev_x)
            model = LogisticRegression(C=1, class_weight=weights, max_iter=500, random_state=42, solver='lbfgs')
            model.fit(train_x, labels[train])
            predictions = model.predict(dev_x)
            report['runs'][name] = {'accuracy': accuracy_score(labels[dev], predictions),
                'macro_f1': f1_score(labels[dev], predictions, labels=sorted(counts), average='macro', zero_division=0),
                '每类': classification_report(labels[dev], predictions, labels=sorted(counts), output_dict=True, zero_division=0),
                '秒': time.monotonic() - started, '迭代次数': model.n_iter_.tolist()}
            joblib.dump({'classifier': model, 'pooling': name, 'scaler': scaler, 'metadata': json.loads((args.features / 'metadata.json').read_text(encoding='utf-8'))},
                args.output / f'{name}.joblib', compress=3)
            (args.output / f'{name}_predictions.json').write_text(json.dumps([
                {'id': ids[i], 'truth': labels[i], 'prediction': str(pred)} for i, pred in zip(dev, predictions)], ensure_ascii=False), encoding='utf-8')
            (args.output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print(name, report['runs'][name]['macro_f1'], flush=True)


if __name__ == '__main__':
    main()
