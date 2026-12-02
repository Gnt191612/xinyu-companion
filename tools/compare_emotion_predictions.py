"""按相同样本ID比较分类预测，保留正确变错误及各类差异，不输出原始对话。"""
import argparse
from collections import Counter
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, f1_score


def read(path):
    content = path.read_text(encoding='utf-8-sig')
    rows = json.loads(content) if content.lstrip().startswith('[') else [json.loads(s) for s in content.splitlines() if s.strip()]
    values = {r['id']: r for r in rows}
    assert len(values) == len(rows), '预测ID重复'
    return values


def main():
    parser = argparse.ArgumentParser()
    for name in ['reference', 'candidate', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    reference, candidate = read(args.reference), read(args.candidate)
    assert reference.keys() == candidate.keys(), '必须比较完全相同的样本，不取有利交集'
    identities = sorted(reference)
    assert all(reference[k]['truth'] == candidate[k]['truth'] for k in identities), '真实标签不一致'
    truth = [reference[k]['truth'] for k in identities]
    labels = sorted(set(truth))
    reports = {}
    for name, source in [('reference', reference), ('candidate', candidate)]:
        predicted = [source[k]['prediction'] for k in identities]
        reports[name] = {'accuracy': accuracy_score(truth, predicted),
            'macro_f1': f1_score(truth, predicted, labels=labels, average='macro', zero_division=0),
            '每类': classification_report(truth, predicted, labels=labels, output_dict=True, zero_division=0)}
    transitions = Counter()
    changed = []
    errors = Counter()
    for k in identities:
        a, b, target = reference[k]['prediction'], candidate[k]['prediction'], reference[k]['truth']
        state = ('正确' if a == target else '错误') + '到' + ('正确' if b == target else '错误')
        transitions[state] += 1
        if a != b:
            changed.append({'id': k, 'truth': target, 'reference': a, 'candidate': b, 'transition': state})
        if b != target:
            errors[(target, b)] += 1
    result = {'说明': '同ID配对诊断，开发集已参与多方案评价，不作为新盲测或因果归因。',
        '样本数': len(identities), '指标': reports, '正确性转移': dict(transitions),
        '各类F1差': {k: reports['candidate']['每类'][k]['f1-score'] - reports['reference']['每类'][k]['f1-score'] for k in labels},
        '候选高频混淆': [{'truth': a, 'prediction': b, 'count': n} for (a,b),n in errors.most_common(20)],
        '变化项': changed}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['变化项','指标']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
