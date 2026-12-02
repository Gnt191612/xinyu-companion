"""仅用 CPU 比较情感分类配比；不读取官方验证集，不替换部署分类器。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--balanced', action='store_true', help='固定比较平方根加权与完整类别平衡')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(x) for x in args.data.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    texts = [next(t['content'] for t in reversed(r['input']['history']) if t['role'] == 'user').strip() for r in rows]
    labels = np.array([r['target']['emotion_label'] for r in rows])
    groups = [r['input']['conversation_id'] for r in rows]
    train, dev = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=20261202).split(texts, labels, groups))
    dev_texts = {texts[i] for i in dev}
    filtered = [i for i in train if texts[i] not in dev_texts]
    report = {'说明': '仅官方训练数据内部按会话分组划分开发集；两种方案固定比较，未使用官方验证或测试集，不自动部署。',
              '数据sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(), '种子': 20261202,
              '训练数': len(filtered), '开发数': len(dev), '跨集相同末轮文本排除数': len(train) - len(filtered),
              '完整分布': dict(Counter(labels)), '训练分布': dict(Counter(labels[filtered])),
              '开发分布': dict(Counter(labels[dev])), 'runs': {}}
    (args.output / '划分.json').write_text(json.dumps({'train': [rows[i]['input']['id'] for i in filtered],
        'dev': [rows[i]['input']['id'] for i in dev]}, ensure_ascii=False), encoding='utf-8')
    with threadpool_limits(limits=1):
        vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), min_df=3,
                                    max_features=60000, sublinear_tf=True, dtype=np.float32)
        x = vectorizer.fit_transform([texts[i] for i in filtered])
        dx = vectorizer.transform([texts[i] for i in dev])
        counts = Counter(labels[filtered])
        weights = {k: min(5.0, np.sqrt(len(filtered) / (len(counts) * v))) for k, v in counts.items()}
        order = sorted(set(labels))
        variants = [('sqrt_weight', weights), ('balanced', 'balanced')] if args.balanced else [('baseline', None), ('sqrt_weight', weights)]
        for name, weight in variants:
            started = time.monotonic()
            model = LogisticRegression(C=4, max_iter=400, random_state=42, solver='lbfgs', class_weight=weight)
            model.fit(x, labels[filtered])
            pred = model.predict(dx)
            report['runs'][name] = {'accuracy': accuracy_score(labels[dev], pred),
                'macro_f1': f1_score(labels[dev], pred, labels=order, average='macro', zero_division=0),
                '每类': classification_report(labels[dev], pred, labels=order, output_dict=True, zero_division=0),
                '混淆矩阵类别顺序': order, '混淆矩阵': confusion_matrix(labels[dev], pred, labels=order).tolist(),
                '类别权重': weight, '迭代次数': model.n_iter_.tolist(), '秒': time.monotonic() - started}
            joblib.dump({'vectorizer': vectorizer, 'emotion': model, 'mode': 'latest'}, args.output / f'{name}.joblib', compress=3)
            (args.output / f'{name}_predictions.json').write_text(json.dumps([
                {'id': rows[i]['input']['id'], 'truth': labels[i], 'prediction': str(value)}
                for i, value in zip(dev, pred)], ensure_ascii=False), encoding='utf-8')
            (args.output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print(name, report['runs'][name]['macro_f1'], flush=True)


if __name__ == '__main__':
    main()
