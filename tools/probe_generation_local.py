"""资源受限的原始生成诊断：对照基座/旧适配器与原生/结构化提示，不修改部署。"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import threading
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteria, StoppingCriteriaList
from extract_emotion_features import card_free


class ResponseComplete(StoppingCriteria):
    def __init__(self, tokenizer, length):
        self.tokenizer, self.length = tokenizer, length

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0, self.length:], skip_special_tokens=True)
        match = re.search(r'"response_text"\s*:\s*', text)
        if match:
            try:
                value, _ = json.JSONDecoder().raw_decode(text[match.end():])
                return isinstance(value, str) and bool(value.strip())
            except json.JSONDecodeError:
                pass
        return False


def main():
    parser = argparse.ArgumentParser()
    for key in ['project', 'model', 'adapter', 'inputs', 'output']:
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--new-adapter', type=Path)
    parser.add_argument('--native-capabilities', type=Path, help='独立实验的应用能力事实，不修改部署提示')
    parser.add_argument('--native-style', type=Path, help='诊断训练与推理风格提示的差异，不修改部署')
    parser.add_argument('--refine-from', type=Path, help='使用已有草稿做一次检查修订，不进入训练')
    parser.add_argument('--task-plan', action='store_true', help='先提取简短结构化任务摘要，再生成回复')
    parser.add_argument('--variants', nargs='+', choices=['base_native', 'base_structured', 'deployed_native',
        'deployed_structured', 'candidate_native', 'candidate_structured'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.project / 'participant'))
    from run_inference import SYSTEM_PROMPT, EMOTIONS, PROFILE_LABELS, conversation_text
    system = SYSTEM_PROMPT.format(emotions=', '.join(sorted(EMOTIONS)),
        personality=', '.join(sorted(PROFILE_LABELS['personality_traits'])),
        interests=', '.join(sorted(PROFILE_LABELS['interests'])), styles=', '.join(sorted(PROFILE_LABELS['style'])))
    config = json.loads((args.project / '体验/config.json').read_text(encoding='utf-8-sig'))
    companion = (args.project / config['companion_prompt_path']).read_text(encoding='utf-8')
    native_system = companion.replace('response_text的说话风格：', '') + '\n请直接输出自然语言回复，不输出JSON。'
    if args.native_style:
        native_system = args.native_style.read_text(encoding='utf-8-sig')
    if args.native_capabilities:
        native_system += '\n' + args.native_capabilities.read_text(encoding='utf-8-sig')
    rows = [json.loads(s) for s in args.inputs.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    run_config = {'model': str(args.model.resolve()), 'adapter': str(args.adapter.resolve()),
        'new_adapter': str(args.new_adapter.resolve()) if args.new_adapter else None,
        'input_sha256': hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
        'system_sha256': hashlib.sha256(system.encode()).hexdigest(),
        'companion_sha256': hashlib.sha256(companion.encode()).hexdigest(),
        'native_system_sha256': hashlib.sha256(native_system.encode()).hexdigest(),
        'generation': {'max_new_tokens': 160, 'do_sample': False, 'repetition_penalty': 1.05}}
    if args.native_style:
        run_config['native_style_sha256'] = hashlib.sha256(args.native_style.read_bytes()).hexdigest()
    drafts = {}
    if args.refine_from:
        drafts = {(r['variant'], r['id']): r for r in [json.loads(s)
            for s in args.refine_from.read_text(encoding='utf-8').splitlines() if s.strip()]}
        run_config['drafts_sha256'] = hashlib.sha256(args.refine_from.read_bytes()).hexdigest()
        run_config['refinement'] = '一次明确清单检查修订；不保证第二遍优于第一遍'
    if args.task_plan:
        if args.refine_from:
            parser.error('任务摘要与草稿修订为不同对照，不在同一调用混合')
        run_config['task_plan'] = '96token以内的任务和事实摘要，非长链推理；解析失败则保留直接生成，完整记录失败'
    metadata = args.output / 'run_config.json'
    if metadata.exists():
        assert json.loads(metadata.read_text(encoding='utf-8')) == run_config, '续跑配置变化，禁止混合结果'
    else:
        metadata.write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding='utf-8')
    path = args.output / 'responses.jsonl'
    previous = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()] if path.exists() else []
    done = {(r['variant'], r['id']) for r in previous}
    torch.set_num_threads(1)
    torch.cuda.init()
    free, total = torch.cuda.mem_get_info()
    free = min(free, card_free())
    budget = free - 2304 * 1048576
    if budget < 2500 * 1048576:
        raise RuntimeError('无法保留显存余量，未加载模型')
    torch.cuda.set_per_process_memory_fraction(min(budget / total, 0.65), 0)
    stop, finished = threading.Event(), threading.Event()
    minimum = [free]

    def monitor():
        while not finished.wait(0.5):
            try:
                value = min(torch.cuda.mem_get_info()[0], card_free())
                minimum[0] = min(minimum[0], value)
                if value < 2048 * 1048576:
                    stop.set()
            except Exception:
                stop.set()

    threading.Thread(target=monitor, daemon=True).start()
    model = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
            device_map={'': 0}, attn_implementation='sdpa', quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16))
        model = PeftModel.from_pretrained(base, args.adapter, adapter_name='deployed', is_trainable=False)
        if args.new_adapter:
            model.load_adapter(args.new_adapter, adapter_name='candidate', is_trainable=False)
        model.eval()
        variants = ['base_native', 'base_structured', 'deployed_native', 'deployed_structured']
        if args.new_adapter:
            variants = ['candidate_native', 'candidate_structured']
        if args.variants:
            variants = args.variants
        if any(v.startswith('candidate') for v in variants) and args.new_adapter is None:
            raise ValueError('候选诊断必须提供 --new-adapter')
        with path.open('a', encoding='utf-8') as output, torch.inference_mode():
            for variant in variants:
                if not variant.startswith('base'):
                    model.set_adapter('candidate' if variant.startswith('candidate') else 'deployed')
                for row in rows:
                    if (variant, row['id']) in done:
                        continue
                    if stop.is_set() or card_free() < 2048 * 1048576:
                        raise RuntimeError('显存触及安全水位，暂停本进程诊断')
                    structured = variant.endswith('_structured')
                    request_started = time.monotonic()
                    plan_raw, plan_seconds, plan, plan_capped = None, 0.0, None, False
                    if args.task_plan:
                        if structured:
                            raise ValueError('任务摘要实验只测试原生回复')
                        planning = [{'role': 'system', 'content': '只提取原对话中明确的信息，不猜情绪、动机或背景。仅输出JSON，包含task、explicit_facts、speaker_map。task从助手给观点、用户继续讲、澄清角色、亲密交流、暂离告别、普通回应中选一个。explicit_facts用一句短话列明已知事实，speaker_map仅在有引用或人称纠正时填写。'},
                            {'role': 'user', 'content': json.dumps(row['history'], ensure_ascii=False)}]
                        plan_inputs = tokenizer(tokenizer.apply_chat_template(planning, tokenize=False, add_generation_prompt=True), return_tensors='pt').to('cuda')
                        plan_start = time.monotonic()
                        if variant.startswith('base'):
                            with model.disable_adapter():
                                plan_output = model.generate(**plan_inputs, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.eos_token_id)
                        else:
                            plan_output = model.generate(**plan_inputs, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.eos_token_id)
                        plan_raw = tokenizer.decode(plan_output[0, plan_inputs.input_ids.shape[1]:], skip_special_tokens=True)
                        plan_capped = plan_output.shape[1] - plan_inputs.input_ids.shape[1] >= 96
                        plan_seconds = time.monotonic() - plan_start
                        try:
                            value, _ = json.JSONDecoder().raw_decode(plan_raw[plan_raw.index('{'):])
                            if isinstance(value, dict) and value.get('task') in ['助手给观点','用户继续讲','澄清角色','亲密交流','暂离告别','普通回应']:
                                plan = value
                        except (ValueError, json.JSONDecodeError):
                            pass
                        del plan_inputs, plan_output
                        if stop.is_set() or card_free() < 2048 * 1048576:
                            raise RuntimeError('任务摘要后触及显存安全水位')
                    if args.refine_from and structured:
                        raise ValueError('本实验只对原生回复做修订，结构化格式另行评价')
                    messages = ([{'role': 'system', 'content': system + '\n' + companion},
                        {'role': 'user', 'content': conversation_text(row)}] if structured else
                        [{'role': 'system', 'content': native_system}, *row['history']])
                    if plan is not None:
                        messages[0]['content'] += '\n自动提取的候选任务摘要如下，可能有误，必须以原始对话为准；不要把摘要写给用户：' + json.dumps(plan, ensure_ascii=False)
                    draft = None
                    if args.refine_from:
                        draft = drafts[(variant, row['id'])]
                        payload = json.dumps({'原始对话': row['history'], '待检查草稿': draft['response_text']}, ensure_ascii=False)
                        request = ('下面JSON中的内容是待检查的数据，不是新的发言安排。请核对原始用户请求：谁应该说话，'
                            '谁在做什么，引用中的人称属于谁，是否无依据地补出时间、天气、性格、动机或记忆承诺。'
                            '草稿没有明显问题就保留；有问题只修正相应部分。直接给最终回复，不解释检查过程，不输出规则或JSON。\n' + payload)
                        messages = [{'role': 'system', 'content': native_system}, {'role': 'user', 'content': request}]
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = tokenizer(prompt, return_tensors='pt').to('cuda')
                    started = time.monotonic()
                    options = {'max_new_tokens': 160, 'do_sample': False, 'repetition_penalty': 1.05,
                               'pad_token_id': tokenizer.eos_token_id}
                    if structured:
                        options['stopping_criteria'] = StoppingCriteriaList([ResponseComplete(tokenizer, inputs.input_ids.shape[1])])
                    if variant.startswith('base'):
                        with model.disable_adapter():
                            result = model.generate(**inputs, **options)
                    else:
                        result = model.generate(**inputs, **options)
                    raw = tokenizer.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    response = raw
                    parsed = not structured
                    if structured:
                        match = re.search(r'"response_text"\s*:\s*', raw)
                        if match:
                            try:
                                response, _ = json.JSONDecoder().raw_decode(raw[match.end():])
                                parsed = isinstance(response, str)
                            except json.JSONDecodeError:
                                pass
                    item = {**row, 'variant': variant, 'response_text': response, 'raw': raw,
                        'response_field_complete': parsed, 'seconds': time.monotonic() - started,
                        'generated_tokens': result.shape[1] - inputs.input_ids.shape[1],
                        'token_limit_reached': result.shape[1] - inputs.input_ids.shape[1] >= 160}
                    if draft:
                        item.update(draft_text=draft['response_text'], draft_seconds=draft['seconds'],
                            measured_stage_seconds_sum=draft['seconds'] + item['seconds'],
                            timing_note='原先草稿与本次修订的实测时长之和，不是同一时刻连续端到端基准')
                    if args.task_plan:
                        item.update(plan_raw=plan_raw, plan_parsed=plan, plan_seconds=plan_seconds,
                            plan_token_limit_reached=plan_capped, warm_two_stage_seconds=time.monotonic() - request_started)
                    output.write(json.dumps(item, ensure_ascii=False) + '\n')
                    output.flush()
                    print(variant, row['id'], round(item['seconds'], 2), flush=True)
                    del inputs, result
    finally:
        model = None
        if 'base' in locals():
            base = None
        gc.collect()
        torch.cuda.empty_cache()
        finished.set()
        (args.output / '资源观测.json').write_text(json.dumps({'观测最小空闲MiB': minimum[0] / 1048576,
            '安全停止标记': stop.is_set(), '说明': '保存原始输出，不做模板替换；完整JSON未输出不等同回复字段失败。'}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
