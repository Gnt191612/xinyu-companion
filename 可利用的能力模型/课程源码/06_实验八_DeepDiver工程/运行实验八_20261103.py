# -*- coding: utf-8 -*-
"""实验八 步骤4：批量跑 BrowseComp-ZH 并断点续跑。

流程（每一题）：
  1. 用 DeepDiver 的 PlannerAgent.execute_task(question) 跑完整多智能体流程
  2. 从返回结果里取出最终答案
  3. 追加写入 predictions.jsonl（单条 flush，可断点续跑）

前置条件（缺一不可，脚本启动时会逐项检查）：
  * 模型服务已起：MODEL_REQUEST_URL 指向 模型服务_20261103.py
  * MCP 工具服务已起：MCP_SERVER_URL
  * 官方仓库在 PYTHONPATH 上（--repo 指定 deepdiver_v2 目录）

用法：
  python 运行实验八_20261103.py --repo D:\\...\\deepdiver_v2 --start 0 --limit 5
  python 运行实验八_20261103.py --check          # 只做前置自检
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / '数据' / 'BrowseComp_ZH_解密.jsonl'
OUT = HERE / '运行结果'
PRED = OUT / 'predictions.jsonl'


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'run.log').open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_questions():
    rows = []
    for line in DATA.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def done_ids():
    if not PRED.exists():
        return set()
    ids = set()
    for line in PRED.read_text(encoding='utf-8').splitlines():
        if line.strip():
            try:
                ids.add(json.loads(line)['id'])
            except Exception:
                pass
    return ids


def extract_answer(resp):
    """从 AgentResponse 里尽量取出最终答案文本。"""
    if resp is None:
        return ''
    for attr in ('answer', 'content', 'result', 'final_answer', 'text'):
        v = getattr(resp, attr, None)
        if isinstance(v, str) and v.strip():
            return v.strip()
    if isinstance(resp, dict):
        for k in ('answer', 'content', 'result', 'final_answer'):
            if isinstance(resp.get(k), str) and resp[k].strip():
                return resp[k].strip()
        return json.dumps(resp, ensure_ascii=False)[:4000]
    return str(resp)[:4000]


def check_env(args):
    problems = []
    repo = Path(args.repo)
    if not (repo / 'src' / 'agents' / 'planner_agent.py').is_file():
        problems.append(f'仓库路径不对，找不到 {repo}/src/agents/planner_agent.py')
    if not DATA.is_file():
        problems.append(f'数据缺失：{DATA}')
    if not os.environ.get('MODEL_REQUEST_URL'):
        problems.append('未设置 MODEL_REQUEST_URL（先起 模型服务_20261103.py）')
    if not os.environ.get('MCP_SERVER_URL'):
        problems.append('未设置 MCP_SERVER_URL（先起官方 mcp_server_standard.py）')
    return problems


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    problems = check_env(args)
    if problems:
        print('前置检查未通过：')
        for p in problems:
            print('  -', p)
        return 2
    print('前置检查通过')

    repo = str(Path(args.repo).resolve())
    sys.path.insert(0, repo)
    sys.path.insert(0, str(HERE))
    os.chdir(repo)

    # 装免费搜索/抓取适配器（不改官方源码）
    spec = importlib.util.spec_from_file_location(
        'free_adapters', HERE / '免费搜索抓取适配_20261103.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.install_adapters()

    from src.agents.planner_agent import create_planner_agent   # noqa: E402

    model = os.environ.get('MODEL_NAME', 'pangu_auto')
    planner = create_planner_agent(
        model=model,
        max_iterations=int(os.environ.get('PLANNER_MAX_ITERATION', '40')),
        sub_agent_configs={
            'information_seeker': {
                'model': model,
                'max_iterations': int(os.environ.get('INFORMATION_SEEKER_MAX_ITERATION', '30')),
            },
            'writer': {
                'model': model,
                'max_iterations': int(os.environ.get('WRITER_MAX_ITERATION', '40')),
            },
        })
    log('PlannerAgent 已创建')

    rows = load_questions()
    skip = done_ids()
    todo = [r for r in rows if r['id'] not in skip]
    if args.start:
        todo = todo[args.start:]
    if args.limit:
        todo = todo[:args.limit]
    log(f'题库 {len(rows)} 题，已完成 {len(skip)} 题，本次待跑 {len(todo)} 题')

    t_all = time.time()
    for i, r in enumerate(todo, 1):
        t0 = time.time()
        rec = {'id': r['id'], 'Topic': r.get('Topic', ''),
               'Question': r['Question'], 'Answer': r['Answer']}
        try:
            resp = planner.execute_task(r['Question'])
            rec['prediction'] = extract_answer(resp)
            rec['状态'] = 'ok'
        except Exception as e:
            rec['prediction'] = ''
            rec['状态'] = f'异常 {type(e).__name__}: {e}'
            traceback.print_exc()
        rec['耗时秒'] = round(time.time() - t0, 1)
        rec['时间'] = time.strftime('%Y-%m-%d %H:%M:%S')
        with PRED.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
        log(f'[{i}/{len(todo)}] {r["id"]} {rec["耗时秒"]}s 状态={rec["状态"]} '
            f'累计 {(time.time()-t_all)/3600:.2f}h')

    log('本轮结束')
    return 0


def main():
    ap = argparse.ArgumentParser(description='批量跑 BrowseComp-ZH（断点续跑）')
    ap.add_argument('--repo', default=os.path.join(
        r'D:\Homework_Archive\共享资源\repos',
        'openPangu-Embedded-7B-DeepDiver', 'deepdiver_v2'))
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--check', action='store_true', help='只做前置自检')
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding='utf-8')
    if args.check:
        problems = check_env(args)
        print('前置检查：' + ('通过' if not problems else '未通过'))
        for p in problems:
            print('  -', p)
        rows = load_questions() if DATA.is_file() else []
        print(f'题库 {len(rows)} 题，已完成 {len(done_ids())} 题')
        return 0 if not problems else 1
    return run(args)


if __name__ == '__main__':
    sys.exit(main())
