"""Math-Verify隔离子进程判分，兼容Windows并保留解析失败。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

DEPENDENCIES = Path(__file__).resolve().parent / 'CUDA兼容依赖/site-packages'


def worker():
    sys.path.insert(0, str(DEPENDENCIES))
    from math_verify import parse, verify
    row = json.load(sys.stdin)
    # 官方Windows超时包装使用不可pickle的局部函数；由外层独立进程提供硬超时。
    gold = parse('$' + row['gold'] + '$', parsing_timeout=None, raise_on_error=True)
    prediction = parse(row['prediction'], parsing_timeout=None, raise_on_error=True)
    result = bool(gold and prediction and verify(gold, prediction, timeout_seconds=None))
    print(json.dumps({'correct': result, 'gold_parsed': bool(gold), 'prediction_parsed': bool(prediction)}))


def score(row):
    if row.get('truncated'):
        return {'correct':False,'invalid_generation':'达到生成上限且未结束，按失败计入总分母'}
    if row.get('重复循环停止') and not row.get('raw_output','').endswith('[unused10]'):
        return {'correct':False,'invalid_generation':'重复循环停止，按失败计入总分母'}
    if 'raw_output' in row:
        from 准备工具 import final_text
        try:
            row={**row,'prediction':final_text(row['raw_output'])}
        except ValueError:
            return {'correct':False,'invalid_generation':'思考段未闭合，不能从中提取数字冒充最终答案'}
    try:
        result = subprocess.run([sys.executable, '-X', 'utf8', str(Path(__file__).resolve()), '--worker'],
            input=json.dumps(row, ensure_ascii=False), capture_output=True, text=True, encoding='utf-8', timeout=15)
        if result.returncode:
            return {'correct': False, 'error': result.stderr[-1200:]}
        return json.loads(result.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {'correct': False, 'error': '数学等价子进程超时15秒'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--predictions')
    parser.add_argument('--output')
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--allow-partial', action='store_true',
                        help='允许非 500 题的部分/抽样口径；报告会标注抽样，不冒充正式 500 题结果')
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    if args.self_check:
        cases = [('\\frac{1}{2}', '$0.5$', True), ('2', '$3$', False),
                 ('\\left(3, \\frac{\\pi}{2}\\right)', '$\\boxed{(3,\\pi/2)}$', True)]
        for gold, prediction, expected in cases:
            result = score({'gold': gold, 'prediction': prediction})
            print(json.dumps(result, ensure_ascii=False))
            if result.get('correct') != expected:
                raise AssertionError('数学等价验收失败')
        return
    if not args.predictions or not args.output:
        parser.error('需要--predictions与--output')
    rows = [json.loads(line) for line in Path(args.predictions).read_text(encoding='utf-8').splitlines()]
    n = len(rows)
    uniq = len({r['sample_id'] for r in rows})
    if not args.allow_partial:
        if n != 500 or uniq != 500:
            raise ValueError('正式Math500必须恰有500个独立题目；如为抽样口径请显式加 --allow-partial')
    elif n == 0 or uniq != n:
        raise ValueError(f'部分口径下仍要求题目唯一：条数={n}，唯一={uniq}')
    with ThreadPoolExecutor(max_workers=4) as pool:
        scores = list(pool.map(score, rows))
    correct = sum(r['correct'] for r in scores)
    report = {'总题数': n, '正确数': correct,
              '准确率': correct / n,
              '口径': ('正式 Math500 全量 500 题' if (not args.allow_partial and n == 500)
                       else f'部分/抽样口径（{n} 题，非全量 500，不得冒充正式 500 题结果）'),
              '判分器': 'math-verify0.8.0 + latex2sympy2_extended1.10.2；每题独立进程15秒硬超时',
              '输出截断数': sum(r.get('truncated', False) for r in rows),
              '解析或超时错误数': sum('error' in r for r in scores),
              '无效生成数':sum('invalid_generation' in r for r in scores),
              '逐题结果': [{'sample_id': row['sample_id'], **result} for row, result in zip(rows, scores)]}
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='逐题结果'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
