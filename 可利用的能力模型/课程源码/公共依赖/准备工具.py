"""实验三至八的离线数据准备与评测工具；不加载模型、不调用网络、不启动训练。"""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import random
import re
import string


def read_rows(path):
    path = Path(path)
    if path.suffix == '.parquet':
        import pandas as pd
        return pd.read_parquet(path).to_dict('records')
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, list):
        raise ValueError('输入JSON必须是记录列表')
    return data


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def clean(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('文本必须是非空字符串')
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', text))).strip()


def fingerprint(text):
    return hashlib.sha256(clean(text).encode()).hexdigest()


def split_rows(rows, key='text'):
    """按商品ID或清洗后文本成组划分；同组不会跨集合。"""
    groups = {}
    seen = set()
    for row in rows:
        signature = json.dumps(row, ensure_ascii=False, sort_keys=True)
        if signature in seen:
            continue
        seen.add(signature)
        group = str(row.get('product_id') or fingerprint(row[key]))
        groups.setdefault(group, []).append(row)
    keys = sorted(groups)
    random.Random(42).shuffle(keys)
    if len(keys) < 3:
        raise ValueError('至少需要3个独立文本或商品组，才能形成训练、验证、测试三集')
    nval = max(1, len(keys) // 10)
    partitions = [keys[2*nval:], keys[:nval], keys[nval:2*nval]]
    return {name: [row for group in part for row in groups[group]]
            for name, part in zip(['train', 'validation', 'test'], partitions)}


def prepare(kind, rows):
    output = []
    for index, row in enumerate(rows):
        if kind == 'imdb':
            label = row['label']
            if isinstance(label, bool) or label not in (0, 1):
                raise ValueError(f'第{index}条IMDB标签不是0/1')
            text = clean(row['text'])
            instruction, target = '请判断影评情感，仅输出正向或负向。', ['负向', '正向'][int(label)]
        elif kind == 'xhs':
            if 'repo_name' not in row:
                raise ValueError('文案源数据缺少repo_name，不能未经筛选冒充小红书子集')
            if row['repo_name'] != 'xhs/xhs':
                continue
            text, instruction, target = '', clean(row['instruction']), clean(row['output'])
        elif kind == 'platform':
            for key in ['product_id', 'platform', 'instruction', 'text', 'target']:
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f'多平台记录缺少有效字段：{key}')
            text, instruction, target = clean(row['text']), clean(row['instruction']), clean(row['target'])
        else:
            for key in ['source', 'language', 'task', 'instruction', 'target']:
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f'多任务记录缺少有效字段：{key}')
            if row['language'] not in ['zh', 'en'] or row['task'] not in ['qa', 'summary', 'sentiment', 'reasoning']:
                raise ValueError('语言使用zh/en，任务使用qa/summary/sentiment/reasoning')
            text, instruction, target = row.get('text', ''), clean(row['instruction']), clean(row['target'])
        prompt = instruction + ('\n' + text if text else '')
        item = {'sample_id': str(row.get('sample_id', index)), 'text': prompt, 'target': target,
                'meta_prompt': [], 'data': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': target}]}
        for key in ['product_id', 'platform', 'source', 'language', 'task']:
            if key in row:
                item[key] = row[key]
        output.append(item)
    if not output:
        raise ValueError('筛选后没有正式样本')
    return output


def normalize_answer(text):
    text = ''.join(ch for ch in text.lower() if ch not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def answer_scores(prediction, answer):
    p, g = normalize_answer(prediction), normalize_answer(answer)
    em = float(p == g)
    if (p in ['yes', 'no', 'noanswer'] or g in ['yes', 'no', 'noanswer']) and p != g:
        return em, 0.0
    common = sum((Counter(p.split()) & Counter(g.split())).values())
    return em, 2 * common / (len(p.split()) + len(g.split())) if common else 0.0


def final_text(raw):
    """保留原始输出另存；未闭合的思考段不能当作最终答案。"""
    if '[unused16]' in raw and '[unused17]' not in raw:
        raise ValueError('思考段未结束，输出可能被截断')
    return raw.rsplit('[unused17]', 1)[-1].split('[unused10]', 1)[0].strip()


def generation_metrics(text, keywords=(), lower=300, upper=450):
    text = final_text(text)
    length = len(re.sub(r'\s', '', text))
    result = {'字符数': length, '长度合规': lower <= length <= upper,
              '关键词覆盖率': sum(word in text for word in keywords) / len(keywords) if keywords else None}
    for n in [2, 3]:
        chars = re.sub(r'\s', '', text)
        grams = [chars[i:i+n] for i in range(max(0, len(chars)-n+1))]
        result[f'字符{n}元重复率'] = (len(grams)-len(set(grams))) / len(grams) if grams else 0.0
    return result


def multilabel_scores(golds, predictions, vocabulary):
    if not golds or len(golds) != len(predictions):
        raise ValueError('多标签评测需要非空且等长的标准与预测列表')
    vocabulary = set(vocabulary)
    if not vocabulary or any(not set(row) <= vocabulary for row in golds + predictions):
        raise ValueError('发现词表外标签或空标签词表')
    tp = fp = fn = exact = 0
    per_label = {label: [0, 0, 0] for label in vocabulary}
    for gold, pred in zip(golds, predictions):
        g, p = set(gold), set(pred)
        exact += g == p
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
        for label in vocabulary:
            per_label[label][0] += label in g & p
            per_label[label][1] += label in p - g
            per_label[label][2] += label in g - p
    f1 = lambda t, f, n: 2*t/(2*t+f+n) if 2*t+f+n else 0.0
    return {'子集准确率': exact/len(golds), 'micro_F1': f1(tp, fp, fn),
            'macro_F1': sum(f1(*counts) for counts in per_label.values()) / len(vocabulary),
            'Hamming损失': (fp+fn)/(len(golds)*len(vocabulary))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare', help='准备SFT数据；IMDB输入必须是官方训练集')
    p.add_argument('--kind', choices=['imdb', 'xhs', 'platform', 'multitask'], required=True)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p = commands.add_parser('hotpot', help='准备固定的10/100题，不运行模型或搜索')
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p = commands.add_parser('sizes', help='从已划分的多任务训练集生成嵌套规模数据')
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p = commands.add_parser('thucnews', help='将已解压的THUCNews类别目录转为独立三集')
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'thucnews':
        rows = []
        categories = sorted(p for p in Path(args.input).iterdir() if p.is_dir())
        if len(categories) < 2:
            raise ValueError('请指向含至少两个主题类别子目录的THUCNews目录')
        seen = {}
        for category in categories:
            for path in sorted(category.glob('*.txt')):
                text = clean(path.read_text(encoding='utf-8-sig'))
                identity = fingerprint(text)
                if identity in seen:
                    if seen[identity] != category.name:
                        raise ValueError('同一新闻出现冲突类别，需先核查数据')
                    continue
                seen[identity] = category.name
                rows.append({'sample_id': identity, 'text': text, 'target': category.name,
                    'meta_prompt': [], 'data': [{'role': 'user', 'content': '请判断以下新闻的主题类别，仅输出类别名称：\n'+text},
                                                {'role': 'assistant', 'content': category.name}]})
        if not rows:
            raise ValueError('没有找到可读取的新闻txt文件')
    else:
        rows = read_rows(args.input)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.command in ['prepare', 'thucnews']:
        data = rows if args.command == 'thucnews' else prepare(args.kind, rows)
        parts = split_rows(data)
        for name, values in parts.items():
            write_rows(out / f'{name}.jsonl', values)
        report = {'种子': 42, '原始条数': len(rows), '有效去重条数': sum(map(len, parts.values())),
                  '划分': {name: len(values) for name, values in parts.items()},
                  '说明': '训练格式为课程meta_prompt/data；验证测试独立保存，不自动建立MindSpeed缓存。IMDB此处test为训练来源内部留出集，正式评测另用官方test。'}
    elif args.command == 'hotpot':
        data = []
        for row in rows:
            sid = row.get('_id', row.get('id'))
            if sid is None or not all(isinstance(row.get(k), str) and row[k].strip() for k in ['question', 'answer']):
                raise ValueError('HotpotQA缺少id/question/answer')
            data.append({'_id': str(sid), 'question': row['question'], 'answer': row['answer']})
        if len({row['_id'] for row in data}) != len(data) or len(data) < 100:
            raise ValueError('HotpotQA样本ID重复或不足100题')
        data.sort(key=lambda row: row['_id'])
        random.Random(42).shuffle(data)
        for n in [10, 100]:
            write_rows(out / f'gold_{n}.jsonl', data[:n])
            write_rows(out / f'questions_{n}.jsonl', [{k: row[k] for k in ['_id', 'question']} for row in data[:n]])
        report = {'种子': 42, '原始题数': len(data), '说明': '10题是100题前缀；不按答案长度或问题长度挑题，gold文件不得进入检索器。'}
    else:
        if any(not row.get('language') or not row.get('task') for row in rows):
            raise ValueError('多任务训练集缺少language/task')
        random.Random(42).shuffle(rows)
        if len(rows) < 1000000:
            raise ValueError(f'独立训练样本只有{len(rows)}条，不足100万；不重复扩充冒充规模')
        for n in [10000, 100000, 500000, 1000000]:
            write_rows(out / f'train_{n}.jsonl', rows[:n])
        report = {'种子': 42, '说明': '只输入已划分训练集；四个规模互为前缀，均匀/加权采样与token/任务loss归一化需训练框架另外实现和记录。'}
    if Path(args.input).is_file():
        report['输入SHA256'] = hashlib.sha256(Path(args.input).read_bytes()).hexdigest()
    else:
        report['原始文本清单'] = [{'sample_id': row['sample_id'], 'target': row['target']} for row in rows]
    (out / '准备记录.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
