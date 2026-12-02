"""仅用 CPU 比较情感分类配比；不读取官方验证集，不替换部署分类器。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.sparse import hstack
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
    parser.add_argument('--context-turns', type=int, default=1, choices=[1, 3], help='仅末轮或最近三个用户轮次')
    parser.add_argument('--separate-context', action='store_true', help='末轮与上下文分块，前文权重0.25')
    args = parser.parse_args()
    if args.separate_context and args.context_turns != 3:
        parser.error('分块上下文需同时指定 --context-turns 3')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(x) for x in args.data.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    texts = [next(t['content'] for t in reversed(r['input']['history']) if t['role'] == 'user').strip() for r in rows]
    latest_texts = list(texts)
    if args.context_turns > 1:
        texts = ['\n'.join([t['content'].strip() for t in r['input']['history'] if t['role'] == 'user'][-args.context_turns:]) for r in rows]
    labels = np.array([r['target']['emotion_label'] for r in rows])
    groups = [r['input']['conversation_id'] for r in rows]
    train, dev = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=20261202).split(texts, labels, groups))
    dev_texts = {latest_texts[i] for i in dev}
    filtered = [i for i in train if latest_texts[i] not in dev_texts]
    report = {'说明': '仅官方训练数据内部按会话分组划分开发集；两种方案固定比较，未使用官方验证或测试集，不自动部署。',
              '数据sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(), '种子': 20261202,
              '训练数': len(filtered), '开发数': len(dev), '跨集相同末轮文本排除数': len(train) - len(filtered),
              '完整分布': dict(Counter(labels)), '训练分布': dict(Counter(labels[filtered])),
              '开发分布': dict(Counter(labels[dev])), 'context_turns': args.context_turns, 'runs': {}}
    (args.output / '划分.json').write_text(json.dumps({'train': [rows[i]['input']['id'] for i in filtered],
        'dev': [rows[i]['input']['id'] for i in dev]}, ensure_ascii=False), encoding='utf-8')
    with threadpool_limits(limits=1):
        vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), min_df=3,
                                    max_features=60000, sublinear_tf=True, dtype=np.float32)
        feature_texts = latest_texts if args.separate_context else texts
        x = vectorizer.fit_transform([feature_texts[i] for i in filtered])
        dx = vectorizer.transform([feature_texts[i] for i in dev])
        context_vectorizer = None
        if args.separate_context:
            previous = ['\n'.join([t['content'].strip() for t in r['input']['history'] if t['role'] == 'user'][-3:-1]) for r in rows]
            context_vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), min_df=3,
                max_features=30000, sublinear_tf=True, dtype=np.float32)
            x = hstack([x, context_vectorizer.fit_transform([previous[i] for i in filtered]) * 0.25]).tocsr()
            dx = hstack([dx, context_vectorizer.transform([previous[i] for i in dev]) * 0.25]).tocsr()
        report['separate_context'] = args.separate_context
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
            joblib.dump({'vectorizer': vectorizer, 'emotion': model, 'mode': 'latest', 'context_turns': args.context_turns,
                        'context_vectorizer': context_vectorizer, 'context_weight': 0.25}, args.output / f'{name}.joblib', compress=3)
            (args.output / f'{name}_predictions.json').write_text(json.dumps([
                {'id': rows[i]['input']['id'], 'truth': labels[i], 'prediction': str(value)}
                for i, value in zip(dev, pred)], ensure_ascii=False), encoding='utf-8')
            (args.output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print(name, report['runs'][name]['macro_f1'], flush=True)


if __name__ == '__main__':
    main()
