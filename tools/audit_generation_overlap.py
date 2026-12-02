"""检查原生训练与诊断的末轮精确重合和字符相似度；不改训练或评价题。"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def text(row):
    return re.sub(r'\s+', '', row['history'][-1]['content'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--probe', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    training = read(args.train)
    texts = [text(r) for r in training]
    lookup = {}
    for row, value in zip(training, texts):
        lookup.setdefault(value, []).append(row['id'])
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 3))
    matrix = vectorizer.fit_transform(texts)
    report = {'说明': '字符相似度仅为近重复线索，不是语义污染判定；阈值不参与筛题或训练。相似模板不能冒充独立场景。',
              '训练sha256': hashlib.sha256(args.train.read_bytes()).hexdigest(), '训练数': len(training), '诊断': []}
    for path in args.probe:
        probes = read(path)
        similarities = (vectorizer.transform([text(r) for r in probes]) @ matrix.T).toarray()
        nearest = similarities.argmax(axis=1)
        maxima = similarities.max(axis=1)
        exact = [{'id': r['id'], 'training_ids': lookup[text(r)]} for r in probes if text(r) in lookup]
        report['诊断'].append({'文件名': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            '条数': len(probes), '精确重合': exact, '最大相似度': float(maxima.max()),
            '相似度中位数': float(np.median(maxima)), '相似度不小于0.7的条数': int((maxima >= 0.7).sum()),
            '最近邻': [{'id': r['id'], 'training_id': training[int(j)]['id'], 'similarity': float(v)}
                       for r, j, v in zip(probes, nearest, maxima)]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps([{k:v for k,v in r.items() if k != '最近邻'} for r in report['诊断']], ensure_ascii=False))


if __name__ == '__main__':
    main()
