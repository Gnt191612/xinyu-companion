"""本次连续优化的后续串行GPU任务；无付费服务、无自动部署，阶段失败即保留证据停止。"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--no-new-stage-after',required=True,help='UTC时间，例如2026-12-02T18:45:00+00:00')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    deadline=datetime.fromisoformat(args.no_new_stage_after).timestamp()
    p=args.project.resolve();tools=Path(__file__).resolve().parent
    model=Path('D:/心语模型缓存/Qwen2.5-3B-Instruct')
    deployed=p/'实验/陪伴强化本机_v24/coverage_round/candidate/checkpoints/step_000160'
    neural=p/'实验/神经情感可续跑候选_20261202'
    probe=p/'实验/生成诊断冻结_20261202/inputs.jsonl'
    facts=p/'实验/生成诊断冻结_20261202/本地能力事实.txt'
    environment=os.environ.copy();environment.update(PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')

    def record(stage,state,**details):
        with (args.output/'events.jsonl').open('a',encoding='utf-8') as log:
            log.write(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'stage':stage,'state':state,**details},ensure_ascii=False)+'\n')
        print(stage,state,flush=True)

    def run(stage,script,options):
        if time.time()>=deadline:
            record(stage,'到时间预算，未启动新阶段')
            return False
        record(stage,'启动')
        with (args.output/f'{stage}.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-u',str(tools/script),*map(str,options)],cwd=p,env=environment,
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            record(stage,'失败，保留日志，停止接续',returncode=result.returncode)
            raise RuntimeError(stage+'失败，不绕过显存约束重试')
        record(stage,'阶段结束，效果未必通过')
        return True

    record('session','等待情感训练完成，GPU后续串行，不启动冲突任务')
    while not (neural/'status.json').exists():
        if time.time()>=deadline:record('session','到时间预算，未启动后续');return
        time.sleep(2)
    status=json.loads((neural/'status.json').read_text(encoding='utf-8'))
    if status['状态']!='训练及开发评价完成，部署未验收':
        raise RuntimeError('情感主训练未完整完成，后续暂停，不假定已释放资源')
    time.sleep(3)
    if not run('neural_external','evaluate_neural_emotion.py',['--model',model,'--candidate',neural,
        '--inputs',p/'实验/CPED外部冻结_20261202/inputs_targets.jsonl','--output',p/'实验/神经情感CPED诊断_20261202']):return
    if not run('external_features','extract_emotion_features.py',['--model',model,
        '--data',p/'实验/CPED外部冻结_20261202/inputs_targets.jsonl','--output',p/'实验/CPED冻结语义特征_20261202']):return
    if not run('hybrid_external','evaluate_external_emotion.py',['--inputs',p/'实验/CPED外部冻结_20261202/inputs_targets.jsonl',
        '--model','hybrid='+str(p/'实验/字符语义融合_20261202/standardized_semantic.joblib'),
        '--semantic-features',p/'实验/CPED冻结语义特征_20261202','--output',p/'实验/融合情感CPED诊断_20261202']):return
    data=p/'数据/local_companion_role_grounded_20261202'
    candidate=p/'实验/原生角色扩展候选_20261202'
    if not run('role_preflight','train_local_native_adapter.py',['--model',model,'--data',data,
        '--output',p/'实验/原生角色扩展显存试跑_20261202','--preflight']):return
    if not run('role_training','train_local_native_adapter.py',['--model',model,'--data',data,'--output',candidate]):return
    common=['--project',p,'--model',model,'--adapter',deployed,'--new-adapter',candidate/'adapter']
    if not run('role_probe','probe_generation_local.py',[*common,'--inputs',probe,'--variants','candidate_native',
        '--output',p/'实验/原生角色扩展诊断_20261202']):return
    if not run('role_stress','probe_generation_local.py',[*common,'--inputs',p/'实验/角色压力冻结_20261202/inputs.jsonl',
        '--variants','deployed_native','candidate_native','--output',p/'实验/角色压力对照_20261202']):return
    if not run('capability_grounding','probe_generation_local.py',[*common,'--inputs',probe,
        '--native-capabilities',facts,'--variants','deployed_native','candidate_native',
        '--output',p/'实验/能力事实对照_20261202']):return
    if not run('self_refine','probe_generation_local.py',[*common,'--inputs',probe,'--variants','deployed_native',
        '--refine-from',p/'实验/生成四路基线_20261202/responses.jsonl','--output',p/'实验/单次修订对照_20261202']):return
    if not run('task_plan','probe_generation_local.py',[*common,'--inputs',probe,'--variants','base_native','deployed_native','candidate_native',
        '--native-capabilities',facts,'--task-plan','--output',p/'实验/短任务摘要对照_20261202']):return
    record('session','预设后续完成，必须审阅原始结果后才能决定部署')


if __name__=='__main__':main()
