"""导出本轮聚合结果及文件哈希，不发布原始对话或模型权重。"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


GENERATION_RUNS = {
    '生成四路基线_20261202':128, '原生对话候选诊断_20261202':64,
    '原生角色扩展诊断_20261202':32, '角色压力对照_20261202':320,
    '能力事实对照_20261202':64, '单次修订对照_20261202':32,
    '短任务摘要对照_20261202':96, '基座能力事实对照_20261202':32,
    '基座角色压力对照_20261202':160, '训练提示诊断对照_20261202':64,
    '训练提示角色对照_20261202':320,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    experiment = args.project/'实验'
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'说明':'完整分母核验后的聚合。开发集重复用于方案比较，合成诊断有模板相关性；不是独立人工验收，不宣布部署通过。', '生成对照': {}}
    for name, expected in GENERATION_RUNS.items():
        path = experiment/name/'responses.jsonl'
        rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
        assert len(rows) == expected, f'{name}未完成：{len(rows)}/{expected}'
        assert len({(r['variant'],r['id']) for r in rows}) == expected, '重复输出ID'
        groups = defaultdict(list)
        for row in rows:
            groups[row['variant']].append(row)
        summary = {}
        for variant, subset in groups.items():
            values = sorted(r['seconds'] for r in subset)
            item = {'条数':len(subset), '平均生成秒':sum(values)/len(values), '中位生成秒':values[len(values)//2],
                '触及回复token上限':sum(r['token_limit_reached'] for r in subset),
                '回复字段无效':sum(not r['response_field_complete'] for r in subset)}
            if 'plan_raw' in subset[0]:
                item.update(摘要可解析=sum(r['plan_parsed'] is not None for r in subset),
                    摘要触及上限=sum(r['plan_token_limit_reached'] for r in subset),
                    两阶段热启动平均秒=sum(r['warm_two_stage_seconds'] for r in subset)/len(subset))
            if 'draft_text' in subset[0]:
                item.update(修订改变条数=sum(r['draft_text']!=r['response_text'] for r in subset),
                    分阶段实测秒之和平均=sum(r['measured_stage_seconds_sum'] for r in subset)/len(subset))
            summary[variant] = item
        report['生成对照'][name] = {'文件sha256':hashlib.sha256(path.read_bytes()).hexdigest(), '分组':summary}
    report['总生成输出数'] = sum(GENERATION_RUNS.values())
    (args.output/'generation_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    copies = {
        'neural_metrics.json':'神经情感可续跑候选_20261202/metrics.json',
        'neural_training_status.json':'神经情感可续跑候选_20261202/status.json',
        'neural_external_metrics.json':'神经情感CPED诊断_20261202/metrics.json',
        'hybrid_external_metrics.json':'融合情感CPED诊断_20261202/metrics.json',
        'role_native_training_status.json':'原生角色扩展候选_20261202/status.json',
        'adapter_capacity.json':'连续优化会话_20261202/适配器容量对照.json',
        'generation_overlap.json':'连续优化会话_20261202/生成数据重合审计.json',
    }
    for target, source in copies.items():
        value = json.loads((experiment/source).read_text(encoding='utf-8'))
        if target == 'generation_overlap.json':
            for part in value['诊断']:
                part['文件名'] = Path(part['文件名']).parent.name+'/inputs.jsonl'
        (args.output/target).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    paired = json.loads((experiment/'神经情感可续跑候选_20261202/与融合头配对.json').read_text(encoding='utf-8'))
    paired.pop('变化项')
    (args.output/'neural_hybrid_paired.json').write_text(json.dumps(paired,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'完整输出数':report['总生成输出数'],'聚合结果目录':str(args.output)},ensure_ascii=False))


if __name__ == '__main__':
    main()
