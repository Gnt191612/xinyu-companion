"""冻结外部域情感诊断，不训练、不限制预测类别以抬高得分。"""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--model', action='append', required=True, help='名称=本机joblib路径')
    parser.add_argument('--semantic-features', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(s) for s in args.inputs.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    truth = [r['target']['emotion_label'] for r in rows]
    texts = [r['input']['history'][-1]['content'].strip() for r in rows]
    classes = sorted(set(truth))
    report = {'说明': 'CPED外部域10类诊断；保留模型原16类预测，预测到未覆盖类仍算错，不强制改成10类。不是项目16类整体得分，非完全排除预训练污染。',
              '样本数': len(rows), '评价类别': classes, '数据sha256': hashlib.sha256(args.inputs.read_bytes()).hexdigest(), 'runs': {}}
    embedding = None
    if args.semantic_features:
        assert np.load(args.semantic_features / 'completed.npy').all()
        assert json.loads((args.semantic_features / 'ids.json').read_text(encoding='utf-8')) == [r['input']['id'] for r in rows]
        embedding = np.load(args.semantic_features / 'features.npy')
    with threadpool_limits(limits=1):
        for specification in args.model:
            name, path = specification.split('=', 1)
            model = joblib.load(path)
            features = model['vectorizer'].transform(texts)
            if 'semantic_weight' in model:
                assert embedding is not None, '融合模型必须提供匹配的外部语义特征'
                values = model['scaler'].transform(embedding) if model['scaler'] is not None else embedding
                features = hstack([features, csr_matrix(normalize(values) * model['semantic_weight'])]).tocsr()
            estimator = model.get('emotion', model.get('classifier'))
            predictions = estimator.predict(features)
            report['runs'][name] = {'accuracy': accuracy_score(truth, predictions),
                'macro_f1': f1_score(truth, predictions, labels=classes, average='macro', zero_division=0),
                '未覆盖类预测数': sum(p not in classes for p in predictions),
                '每类': classification_report(truth, predictions, labels=classes, output_dict=True, zero_division=0),
                '模型sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}
            (args.output / f'{name}_predictions.json').write_text(json.dumps([
                {'id': row['input']['id'], 'truth': t, 'prediction': str(p)} for row, t, p in zip(rows, truth, predictions)], ensure_ascii=False), encoding='utf-8')
            print(name, report['runs'][name]['macro_f1'], flush=True)
    (args.output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
