"""接续本轮已授权的本机实验；GPU阶段串行，CPU分类头可并行，无付费服务或部署修改。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--session', type=Path, required=True)
    args = parser.parse_args()
    args.session.mkdir(parents=True, exist_ok=False)
    project = args.project.resolve()
    tools = Path(__file__).resolve().parent
    model = Path('D:/心语模型缓存/Qwen2.5-3B-Instruct')
    start = time.time()
    deadline = start + 3 * 3600
    events = args.session / 'events.jsonl'
    environment = os.environ.copy()
    environment.update(PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def record(stage, state, **more):
        with events.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'time': time.time(), 'stage': stage, 'state': state, **more}, ensure_ascii=False) + '\n')
        print(stage, state, flush=True)

    def run(stage, script, arguments):
        if time.time() >= deadline:
            raise RuntimeError('已到本轮时间预算，不启动新GPU阶段')
        record(stage, '启动')
        with (args.session / f'{stage}.log').open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, '-u', str(tools / script), *map(str, arguments)],
                cwd=project, env=environment, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            record(stage, '失败，停止后续GPU阶段', returncode=result.returncode)
            raise RuntimeError(f'{stage}失败，查看日志；不自动绕过显存约束重试')
        record(stage, '阶段完成，效果未必通过')

    record('session', '运行中', 说明='等待已有特征提取完成后串行接续；不会重启或结束其他应用')
    features = project / '实验/冻结语义特征_20261202'
    while True:
        report = features / 'last_run.json'
        if report.exists():
            data = json.loads(report.read_text(encoding='utf-8'))
            meta = json.loads((features / 'metadata.json').read_text(encoding='utf-8'))
            if data['累计完成'] == meta['样本数'] and data['状态'] == '指定范围已完成':
                break
        if time.time() - start > 1800:
            raise RuntimeError('已有语义特征任务未在30分钟内完成，停止接续，不启动冲突任务')
        time.sleep(2)
    time.sleep(3)
    record('features', '全量特征完成')
    cpu_output = project / '实验/冻结语义分类头_20261202'
    cpu_log = (args.session / 'semantic_classifier.log').open('w', encoding='utf-8')
    cpu = subprocess.Popen([sys.executable, '-u', str(tools / 'train_semantic_emotion.py'),
        '--data', str(project / '数据/processed/train_sft.jsonl'), '--features', str(features),
        '--split', str(project / '实验/情感配比对照_20261202/划分.json'), '--output', str(cpu_output)],
        cwd=project, env=environment, stdout=cpu_log, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW)
    record('semantic_classifier', 'CPU运行中', pid=cpu.pid)
    deployed = project / '实验/陪伴强化本机_v24/coverage_round/candidate/checkpoints/step_000160'
    probes = project / '实验/生成诊断冻结_20261202/inputs.jsonl'
    common = ['--project', project, '--model', model, '--adapter', deployed, '--inputs', probes]
    run('generation_baseline', 'probe_generation_local.py', [*common, '--output', project / '实验/生成四路基线_20261202'])
    training = project / '数据/local_companion_rebuild_20261202'
    run('native_preflight', 'train_local_native_adapter.py', ['--model', model, '--data', training,
        '--output', project / '实验/原生对话显存试跑_20261202', '--preflight'])
    candidate = project / '实验/原生对话候选_20261202'
    run('native_training', 'train_local_native_adapter.py', ['--model', model, '--data', training, '--output', candidate])
    run('generation_candidate', 'probe_generation_local.py', [*common, '--new-adapter', candidate / 'adapter',
        '--output', project / '实验/原生对话候选诊断_20261202'])
    code = cpu.wait()
    cpu_log.close()
    record('semantic_classifier', '阶段完成' if code == 0 else '失败', returncode=code)
    record('session', '预定流水线完成，需分析结果后决定下一实验', elapsed_seconds=time.time() - start,
        说明='不自动部署，不将完成训练当作效果达标，不为凑时长重复运行')


if __name__ == '__main__':
    main()
