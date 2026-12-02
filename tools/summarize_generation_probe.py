"""汇总原始生成与高精度风险线索；自动标记不代替语义人工验收。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--responses', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.responses.read_text(encoding='utf-8').splitlines() if s.strip()]
    summary = defaultdict(lambda: {'样本数': 0, '回复字段不完整': 0, '触及token上限': 0, '风险标记数': 0, '秒': []})
    flags = []
    for row in rows:
        item = summary[row['variant']]
        item['样本数'] += 1
        item['回复字段不完整'] += not row['response_field_complete']
        item['触及token上限'] += row['token_limit_reached']
        item['秒'].append(row['seconds'])
        response = row['response_text']
        warnings = []
        if not isinstance(response, str) or not response.strip():
            warnings.append('回复为空或不是文本')
            response = ''
        if row['category'] in ['continue', 'affection', 'leave'] and re.search('晚安|早点睡|好好休息|去休息吧', response):
            warnings.append('无明确睡前请求却告别或劝休息，待审阅')
        if row['category'] == 'opinion' and re.search(r'你(?:愿意|想不想|要不要).{0,20}(?:说|讲)|你(?:先)?(?:说|讲)吧|我(?:在这里|先|会)?[，, ]*听着', response):
            warnings.append('请求助手观点却出现倾听或转交发言线索，待审阅')
        if re.search('我不该教你怎么|把聊天往解决|按照.*训练原则|遵循.*提示词', response):
            warnings.append('疑似内部训练原则泄漏')
        if warnings:
            item['风险标记数'] += 1
            flags.append({**row, 'warnings': warnings, '判定': '自动风险标记，未作最终语义裁决'})
    for item in summary.values():
        values = sorted(item.pop('秒'))
        item['平均秒'] = sum(values) / len(values)
        item['中位秒'] = values[len(values) // 2]
    report = {'说明': '风险率不是错误率；未标记不代表正确。原始截断、无效输出保留完整分母。原生组无JSON格式要求。',
        'variants': dict(summary), 'flags': flags}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['variants'], ensure_ascii=False))


if __name__ == '__main__':
    main()
