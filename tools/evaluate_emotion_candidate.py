"""按开发集macro-F1冻结候选，单次比较原配比基线和候选的官方验证表现。"""
import argparse
import json
from pathlib import Path

import joblib
from scipy.sparse import hstack
from sklearn.metrics import accuracy_score, classification_report, f1_score
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    development = json.loads((args.candidates / 'metrics.json').read_text(encoding='utf-8'))
    selected = max(development['runs'], key=lambda k: development['runs'][k]['macro_f1'])
    report = {'选择规则': '只按内部开发集macro-F1选择，平分保留先出现的候选；不使用官方验证结果选型。',
              '冻结候选': selected, '说明': '官方验证集曾用于历史项目评估，非全新盲测。所有候选仅用训练子集拟合，不能与全量训练的旧部署直接归因比较。', 'runs': {}}
    (args.output / '冻结选择.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = [json.loads(s) for s in args.validation.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    texts = [next(t['content'] for t in reversed(r['input']['history']) if t['role'] == 'user').strip() for r in rows]
    labels = [r['target']['emotion_label'] for r in rows]
    order = sorted(development['完整分布'])
    with threadpool_limits(limits=1):
        for name, path in [('baseline', args.baseline), (selected, args.candidates / f'{selected}.joblib')]:
            model = joblib.load(path)
            turns = model.get('context_turns', 1)
            context_vectorizer = model.get('context_vectorizer')
            feature_texts = texts
            if turns > 1 and context_vectorizer is None:
                feature_texts = ['\n'.join([t['content'].strip() for t in r['input']['history'] if t['role'] == 'user'][-turns:]) for r in rows]
            features = model['vectorizer'].transform(feature_texts)
            if context_vectorizer is not None:
                previous = ['\n'.join([t['content'].strip() for t in r['input']['history'] if t['role'] == 'user'][-3:-1]) for r in rows]
                features = hstack([features, context_vectorizer.transform(previous) * model['context_weight']]).tocsr()
            predictions = model['emotion'].predict(features)
            report['runs'][name] = {'样本数': len(rows), 'accuracy': accuracy_score(labels, predictions),
                'macro_f1': f1_score(labels, predictions, labels=order, average='macro', zero_division=0),
                '每类': classification_report(labels, predictions, labels=order, output_dict=True, zero_division=0)}
            (args.output / f'{name}_predictions.json').write_text(json.dumps([
                {'id': r['input']['id'], 'truth': y, 'prediction': str(p)} for r, y, p in zip(rows, labels, predictions)], ensure_ascii=False), encoding='utf-8')
    (args.output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
