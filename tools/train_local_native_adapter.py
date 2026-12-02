"""本机低显存原生回复QLoRA候选；不合并基座、不替换部署、不训练虚构画像。"""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import threading
import time

import torch
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from extract_emotion_features import card_free


def checkpointed_head_loss(head, selected, targets):
    def part(values, truth):
        return torch.nn.functional.cross_entropy(head(values).float(), truth, reduction='sum')

    losses = [checkpoint(part, selected[i:i+32], targets[i:i+32], use_reentrant=False)
              for i in range(0, len(targets), 32)]
    return torch.stack(losses).sum() / len(targets)


def reply_loss(model, ids, labels):
    backbone = model.get_base_model()
    inputs = torch.tensor([ids], device='cuda')
    targets = torch.tensor([labels], device='cuda')[:, 1:]
    hidden = backbone.model(input_ids=inputs, use_cache=False).last_hidden_state[:, :-1]
    mask = targets != -100
    return checkpointed_head_loss(backbone.get_output_embeddings(), hidden[mask], targets[mask])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    random.seed(20261202)
    torch.manual_seed(20261202)
    torch.cuda.init()
    free, total = torch.cuda.mem_get_info()
    free = min(free, card_free())
    budget = free - 2304 * 1048576
    if budget < 2700 * 1048576:
        raise RuntimeError('无法保留2GiB安全水位，未加载训练模型')
    torch.cuda.set_per_process_memory_fraction(min(budget / total, 0.65), 0)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    style = (args.data / 'style.txt').read_text(encoding='utf-8')
    rows = [json.loads(x) for x in (args.data / 'train.jsonl').read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    examples = []
    for row in rows:
        prompt = tokenizer.apply_chat_template([{'role': 'system', 'content': style}, *row['history']],
            tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        answer = tokenizer.encode(row['response_text'] + tokenizer.eos_token, add_special_tokens=False)
        assert len(ids) + len(answer) <= 768, '样本长度不一致，禁止静默截断'
        examples.append((row, ids + answer, [-100] * len(ids) + answer))
    random.shuffle(examples)
    if args.preflight:
        examples = sorted(examples, key=lambda x: len(x[1]), reverse=True)[:8]
    steps = math.ceil(len(examples) / 2)
    config = {'seed': 20261202, 'base': str(args.model), 'initial_adapter': None,
        'data_sha256': hashlib.sha256((args.data / 'train.jsonl').read_bytes()).hexdigest(),
        '格式': '原生聊天，只监督真实回复token', 'rank': 8, 'alpha': 16, 'target_modules': ['q_proj', 'v_proj'],
        'learning_rate': 0.00005, 'micro_batch': 1, 'accumulation': 2, 'epochs': 1,
        'samples': len(examples), 'steps': steps, 'max_length': 768, 'preflight': args.preflight,
        'allocator_budget_MiB': budget / 1048576, 'loss实现': '仅监督回复token，32token分块交叉熵与非重入检查点重计算', '可部署': False}
    (args.output / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    stop, finished = threading.Event(), threading.Event()
    minimum = [free]
    monitor_errors = []

    def monitor():
        while not finished.wait(0.5):
            try:
                value = min(torch.cuda.mem_get_info()[0], card_free())
                minimum[0] = min(minimum[0], value)
                if value < 2048 * 1048576:
                    stop.set()
            except Exception as exc:
                monitor_errors.append(str(exc))
                stop.set()

    threading.Thread(target=monitor, daemon=True).start()
    model, optimizer = None, None
    completed_steps = 0
    status = '未完成'
    started = time.monotonic()
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
            device_map={'': 0}, attn_implementation='sdpa', quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16))
        model = prepare_model_for_kbit_training(model)
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.00005)
        model.train()
        with (args.output / 'train_log.jsonl').open('w', encoding='utf-8') as log:
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                chunk = examples[step * 2:(step + 1) * 2]
                losses = []
                for row, ids, labels in chunk:
                    current = min(torch.cuda.mem_get_info()[0], card_free())
                    minimum[0] = min(minimum[0], current)
                    if stop.is_set() or current < 2048 * 1048576:
                        raise RuntimeError('整卡空闲低于2GiB安全水位，停止本训练，不结束其他应用')
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = reply_loss(model, ids, labels)
                    if not torch.isfinite(loss):
                        raise RuntimeError('loss非有限值，停止')
                    (loss / len(chunk)).backward()
                    losses.append(float(loss.detach()))
                    del loss
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError('梯度非有限值，停止')
                optimizer.step()
                completed_steps += 1
                item = {'step': completed_steps, 'loss': sum(losses) / len(losses),
                    'ids': [r[0]['id'] for r in chunk], 'sources': [r[0]['source'] for r in chunk],
                    'tokens': [len(r[1]) for r in chunk], 'supervised_tokens': [sum(v != -100 for v in r[2]) for r in chunk],
                    'seconds': time.monotonic() - started, 'min_free_MiB': minimum[0] / 1048576,
                    'torch_peak_allocated_MiB': torch.cuda.max_memory_allocated() / 1048576}
                log.write(json.dumps(item, ensure_ascii=False) + '\n')
                log.flush()
                if completed_steps % 10 == 0 or completed_steps == steps:
                    print(json.dumps(item, ensure_ascii=False), flush=True)
        if stop.is_set():
            raise RuntimeError('监测触发安全停止，候选不作为完整训练')
        if not args.preflight:
            model.save_pretrained(args.output / 'adapter')
        status = '显存试跑完成' if args.preflight else '训练完成，效果待验收'
    finally:
        optimizer, model = None, None
        gc.collect()
        torch.cuda.empty_cache()
        finished.set()
        (args.output / 'status.json').write_text(json.dumps({'状态': status, 'completed_steps': completed_steps,
            '观测最低空闲MiB': minimum[0] / 1048576, '监测错误': monitor_errors,
            'seconds': time.monotonic() - started, '可部署': False,
            '限制': '轮询和分配上限不能保证其他应用突发分配时绝无瞬时峰值；预留2GiB安全水位及额外分配缓冲。'}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
