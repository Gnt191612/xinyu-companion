# -*- coding: utf-8 -*-
"""实验八 步骤5：判分。

官方 BrowseComp-ZH 的判分方式（源码 run.py + prompt.py）是：把
[question] / [response] / [correct_answer] 填进 JUDGE_PROMPT_CN，
交给一个**外部大模型裁判**（官方支持 GPT-4o / DeepSeek / Qwen / Claude / Gemini），
由裁判输出 extracted_final_answer / reasoning / correct / confidence。

问题：这些裁判全部需要付费 API，本机没有任何密钥。
因此本脚本提供两种口径，必须在报告里写清用的是哪一种：

  --judge rule   规则判分（默认）
      从预测里抽 "Exact Answer:"，抽不到就用归一化后的整段做包含匹配。
      优点：可复现、零成本；缺点：**不是官方口径**，对等价表述、
      数值误差、同义写法会误判为错。

  --judge local  本地模型裁判
      把官方 JUDGE_PROMPT_CN 原样发给本地模型服务（模型服务_20261103.py），
      解析它输出的 correct: yes/no。
      优点：协议与官方一致；缺点：裁判与被测是同一个模型，存在自评偏差。

两种口径都会同时输出，便于对比。
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / '运行结果'
PRED = OUT / 'predictions.jsonl'
OFFICIAL_PROMPT = Path(r'D:\Homework_Archive\共享资源\BrowseComp-ZH官方\源码\prompt.py')

JUDGE_PROMPT_CN = """根据以下精确且明确的[response]，判断以下对[question]的[correct_answer]是否正确。

[question]:  {question}

[response]:  {response}

您的判断必须符合以下指定的格式和标准：

extracted_final_answer: 从[response]中提取的最终准确答案。如果无法从答案中提取出准确的最终答案，则将提取的答案填写为"None"。

[correct_answer]: {correct_answer}

reasoning: 根据[correct_answer]解释提取的最终答案正确或错误的原因， 仅关注[correct_answer]和提取的最终答案之间是否存在有意义的差异。请勿评论问题的任何背景，请勿尝试解决问题，请勿争论任何与[correct_answer]不同的答案，仅关注答案是否匹配。

correct: 如果提取的最终答案与上面给出的[correct_answer]相符，或者在数值问题的误差范围内，则回答"yes"。否则，例如，如果存在任何不一致、歧义、不等同，或者提取的答案不正确，则回答"no"。

confidence: 从[response]中提取的置信度分数，介于0% 到100% 之间。如果没有可用的置信度分数，则填写100%。
"""


def load_official_prompt():
    """尽量用官方 prompt.py 里的原文，保证判分提示词与官方一致。"""
    if not OFFICIAL_PROMPT.is_file():
        return JUDGE_PROMPT_CN, '内置副本'
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location('bc_prompt', OFFICIAL_PROMPT)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        txt = getattr(m, 'JUDGE_PROMPT_CN', None)
        if txt and '{question}' in txt:
            return txt, '官方 prompt.py'
    except Exception:
        pass
    return JUDGE_PROMPT_CN, '内置副本'


def extract_exact(text):
    """从模型回答里抽 Exact Answer（官方要求模型输出的格式）。"""
    if not text:
        return ''
    m = re.search(r'Exact Answer\s*[:：]\s*(.+)', text, re.I)
    if m:
        ans = m.group(1).strip()
        ans = re.split(r'\n|Confidence\s*[:：]', ans, maxsplit=1)[0].strip()
        return ans.strip(' 。.\t"\'')
    m = re.search(r'(?:最终答案|答案)\s*[:：]\s*(.+)', text)
    if m:
        return m.group(1).split('\n')[0].strip(' 。.\t"\'')
    return ''


def norm(s):
    s = (s or '').lower()
    s = re.sub(r'\s+', '', s)
    s = re.sub(r'[，。、；：""''（）【】,.;:()\[\]%]', '', s)
    return s


def rule_judge(pred, gold):
    ex = extract_exact(pred)
    cand = ex or pred
    a, b = norm(cand), norm(gold)
    if not a or not b:
        return False, ex
    if a == b:
        return True, ex
    # 允许「答案被包含在较长回答里」这一种宽松情形（仍属非官方口径）
    if len(b) >= 2 and b in a:
        return True, ex
    return False, ex


def call_model(url, payload, timeout=180):
    body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def local_judge(url, question, response, gold):
    tpl, _ = load_official_prompt()
    prompt = tpl.format(question=question, response=response, correct_answer=gold)
    try:
        out = call_model(url, {
            'model': os.environ.get('MODEL_NAME', 'pangu_auto'),
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0.0,
            'max_tokens': 1024,
        })
        text = out['choices'][0]['message']['content']
        m = re.search(r'correct\s*[:：]\s*(yes|no)', text, re.I)
        ex = re.search(r'extracted_final_answer\s*[:：]\s*(.+)', text)
        return (bool(m and m.group(1).lower() == 'yes'),
                ex.group(1).strip() if ex else '', text)
    except Exception as e:
        return None, '', f'裁判调用失败 {type(e).__name__}: {e}'


def main():
    ap = argparse.ArgumentParser(description='BrowseComp-ZH 判分')
    ap.add_argument('--judge', choices=['rule', 'local', 'both'], default='rule')
    ap.add_argument('--model-url', default='http://127.0.0.1:8000/v1/chat/completions')
    ap.add_argument('--pred', default=str(PRED))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')

    pred_path = Path(args.pred)
    if not pred_path.is_file():
        print(f'找不到预测文件：{pred_path}')
        return 1
    rows = [json.loads(l) for l in pred_path.read_text(encoding='utf-8').splitlines()
            if l.strip()]
    print(f'待判分 {len(rows)} 条')

    tpl_src = load_official_prompt()[1]
    detail = []
    n_rule = n_local = n_local_done = 0
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        ok_rule, ex_rule = rule_judge(r.get('prediction', ''), r.get('Answer', ''))
        item = {'id': r['id'], 'Question': r.get('Question', ''),
                'gold': r.get('Answer', ''), 'prediction': r.get('prediction', ''),
                'rule_correct': ok_rule, 'rule_extracted': ex_rule}
        if ok_rule:
            n_rule += 1

        if args.judge in ('local', 'both'):
            ok_local, ex_local, raw = local_judge(
                args.model_url, r.get('Question', ''),
                r.get('prediction', ''), r.get('Answer', ''))
            item['local_correct'] = ok_local
            item['local_extracted'] = ex_local
            item['local_raw'] = raw[:2000]
            if ok_local is not None:
                n_local_done += 1
                if ok_local:
                    n_local += 1

        detail.append(item)
        if i % 10 == 0 or i == len(rows):
            print(f'  {i}/{len(rows)}  规则 {n_rule}  '
                  f'本地裁判 {n_local}/{n_local_done}  {time.time()-t0:.0f}s')

    total = len(rows)
    summary = {
        '样本数': total,
        '判分提示词来源': tpl_src,
        '规则口径': {
            '正确数': n_rule,
            '准确率': round(n_rule / total, 4) if total else 0,
            '说明': '非官方口径：抽 Exact Answer 后归一化比对或包含匹配',
        },
    }
    if args.judge in ('local', 'both'):
        summary['本地裁判口径'] = {
            '已判数': n_local_done,
            '正确数': n_local,
            '准确率': round(n_local / n_local_done, 4) if n_local_done else None,
            '说明': '提示词与官方 JUDGE_PROMPT_CN 一致，但裁判模型与被测模型相同，存在自评偏差；非官方裁判',
        }
    summary['官方目标'] = 'BrowseComp-zh = 18（官方 README 表 2 报告值）'
    summary['结论'] = ('本结果使用替代裁判口径，不能与官方 18 直接比较'
                    if args.judge != 'local' else '裁判为本地模型，不能与官方 18 直接比较')

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / '判分明细.json').write_text(
        json.dumps(detail, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT / '判分汇总.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
