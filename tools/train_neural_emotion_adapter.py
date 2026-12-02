"""本机训练情感专用QLoRA编码器与分类头；与聊天适配器隔离，保留显存余量。"""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import random
import threading
import time

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from extract_emotion_features import card_free


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def main():
    parser = argparse.ArgumentParser()
    for key in ['model', 'data', 'split', 'output']:
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--supplement', type=Path)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--max-steps', type=int, default=0, help='总优化步数预算；0为完整一轮')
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
        raise RuntimeError('保留2GiB安全余量后预算不足，未加载模型')
    torch.cuda.set_per_process_memory_fraction(min(budget / total, 0.65), 0)
    source = read(args.data)
    by_id = {r['input']['id']: r for r in source}
    split = json.loads(args.split.read_text(encoding='utf-8'))
    train = [{'id': k, 'history': by_id[k]['input']['history'], 'emotion_label': by_id[k]['target']['emotion_label']} for k in split['train']]
    dev = [{'id': k, 'history': by_id[k]['input']['history'], 'emotion_label': by_id[k]['target']['emotion_label']} for k in split['dev']]
    if args.supplement:
        extra = read(args.supplement)
        old = {''.join(next(t['content'] for t in reversed(r['input']['history']) if t['role'] == 'user').split()) for r in source}
        assert all(''.join(r['history'][-1]['content'].split()) not in old for r in extra), '补充与原文本精确重复'
        train.extend(extra)
    classes = sorted({r['emotion_label'] for r in train})
    mapping = {k: i for i, k in enumerate(classes)}
    counts = Counter(r['emotion_label'] for r in train)
    weights = {k: min(5.0, (len(train) / (len(classes) * v)) ** 0.5) for k, v in counts.items()}
    mean_weight = sum(counts[k] * weights[k] for k in counts) / len(train)
    weights = {k: v / mean_weight for k, v in weights.items()}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    truncated = Counter()

    def encode(rows, part):
        result = []
        for row in rows:
            text = next(t['content'] for t in reversed(row['history']) if t['role'] == 'user')
            ids = tokenizer.encode(text, add_special_tokens=True)
            assert ids
            truncated[part] += len(ids) > 256
            result.append((row['id'], ids[-256:], mapping[row['emotion_label']], weights[row['emotion_label']]))
        return result

    training, development = encode(train, 'train'), encode(dev, 'dev')
    random.shuffle(training)
    if args.preflight:
        training = sorted(training, key=lambda r: len(r[1]), reverse=True)[:16]
    config = {'classes': classes, 'source_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'split_sha256': hashlib.sha256(args.split.read_bytes()).hexdigest(),
        'supplement_sha256': hashlib.sha256(args.supplement.read_bytes()).hexdigest() if args.supplement else None,
        '训练数': len(training), '开发数': len(development), '原训练类别分布': dict(counts), '权重': weights,
        '监督': '末轮用户情感，分类头交叉熵；不训练聊天或画像', 'rank': 8, 'alpha': 16,
        'max_length': 256, '截断数': dict(truncated), 'lora_lr': 0.0001, 'head_lr': 0.0005,
        '梯度累积': 8, 'epochs': 1, 'preflight': args.preflight, 'max_steps': args.max_steps,
        'training_order_sha256': hashlib.sha256('|'.join(r[0] for r in training).encode()).hexdigest(),
        'resume': str(args.resume) if args.resume else None, '可部署': False}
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
    model, head, optimizer = None, None, None
    status = '未完成'
    started = time.monotonic()
    completed = 0
    next_offset = 0

    def safety():
        value = min(torch.cuda.mem_get_info()[0], card_free())
        minimum[0] = min(minimum[0], value)
        if stop.is_set() or value < 2048 * 1048576:
            raise RuntimeError('触及2GiB显存安全水位，停止本实验')

    def save_checkpoint(name):
        folder = args.output / 'checkpoints' / name
        folder.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(folder / 'adapter')
        torch.save({'head': head.state_dict(), 'optimizer': optimizer.state_dict(),
            'completed_steps': completed, 'next_offset': next_offset, 'config': config,
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(),
            'python_rng': random.getstate()}, folder / 'training_state.pt')
        (folder / 'checkpoint.json').write_text(json.dumps({'step': completed, 'next_offset': next_offset,
            '说明': '仅本实验适配器、分类头、优化器与随机状态，不复制基座；未完成效果验收。'}, ensure_ascii=False, indent=2), encoding='utf-8')
        print('checkpoint', name, next_offset, flush=True)

    try:
        model = AutoModel.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
            device_map={'': 0}, attn_implementation='sdpa', quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16))
        model = prepare_model_for_kbit_training(model)
        model.config.use_cache = False
        if args.resume:
            model = PeftModel.from_pretrained(model, args.resume / 'adapter', is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                target_modules=['q_proj', 'v_proj'], task_type='FEATURE_EXTRACTION'))
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        head = torch.nn.Linear(model.config.hidden_size, len(classes), dtype=torch.float32, device='cuda')
        optimizer = torch.optim.AdamW([
            {'params': [p for p in model.parameters() if p.requires_grad], 'lr': 0.0001},
            {'params': head.parameters(), 'lr': 0.0005}], weight_decay=0.01)
        if args.resume:
            state = torch.load(args.resume / 'training_state.pt', map_location='cpu', weights_only=True)
            for key in ['source_sha256', 'split_sha256', 'supplement_sha256', 'training_order_sha256', 'classes', 'preflight']:
                assert state['config'][key] == config[key], f'恢复条件不一致：{key}'
            head.load_state_dict(state['head'])
            optimizer.load_state_dict(state['optimizer'])
            completed, next_offset = state['completed_steps'], state['next_offset']
            torch.set_rng_state(state['torch_rng'])
            torch.cuda.set_rng_state(state['cuda_rng'])
            random.setstate(state['python_rng'])
            del state
            print('resumed', completed, next_offset, flush=True)
        model.train()
        head.train()
        with (args.output / 'train_log.jsonl').open('w', encoding='utf-8') as log:
            for start in range(next_offset, len(training), 8):
                if args.max_steps and completed >= args.max_steps:
                    break
                chunk = training[start:start+8]
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for identity, ids, label, weight in chunk:
                    safety()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        hidden = model(input_ids=torch.tensor([ids], device='cuda'), use_cache=False).last_hidden_state[0, -1]
                        logits = head(hidden.float())
                        # 单样本mean形式的加权交叉熵会抵消类别权重，故显式乘权重再累积。
                        loss = torch.nn.functional.cross_entropy(logits.float().unsqueeze(0), torch.tensor([label], device='cuda'), reduction='sum') * weight
                    if not torch.isfinite(loss):
                        raise RuntimeError('分类loss非有限值')
                    (loss / len(chunk)).backward()
                    losses.append(float(loss.detach()))
                    del hidden, logits, loss
                norm = torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group['params']], 1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError('分类梯度非有限值')
                optimizer.step()
                completed += 1
                next_offset = start + len(chunk)
                item = {'step': completed, 'seen': start+len(chunk), 'total': len(training),
                    'loss': sum(losses)/len(losses), 'seconds': time.monotonic()-started,
                    'min_free_MiB': minimum[0]/1048576, 'peak_allocated_MiB': torch.cuda.max_memory_allocated()/1048576}
                log.write(json.dumps(item)+'\n')
                log.flush()
                if completed % 20 == 0 or start+len(chunk) == len(training):
                    print(json.dumps(item), flush=True)
                if completed % 200 == 0:
                    save_checkpoint(f'step_{completed:06d}')
        safety()
        save_checkpoint(f'final_step_{completed:06d}')
        complete_data = next_offset == len(training)
        if not args.preflight and complete_data:
            model.save_pretrained(args.output/'adapter')
            torch.save(head.state_dict(), args.output/'classification_head.pt')
            status = '训练完成，正在开发评价'
            model.eval()
            head.eval()
            predictions = []
            with torch.inference_mode(), (args.output/'dev_predictions.jsonl').open('w',encoding='utf-8') as log:
                for index, (identity, ids, label, weight) in enumerate(development):
                    safety()
                    hidden = model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False).last_hidden_state[0,-1]
                    probabilities = torch.softmax(head(hidden.float()).float(),dim=-1)
                    prediction = int(probabilities.argmax())
                    predictions.append(prediction)
                    log.write(json.dumps({'id':identity,'truth':classes[label],'prediction':classes[prediction],
                        'confidence':float(probabilities[prediction])})+'\n')
                    del hidden, probabilities
                    if (index+1)%250 == 0:
                        log.flush()
                        print('dev',index+1,len(development),flush=True)
            truth=[row[2] for row in development]
            metrics={'说明':'既有开发集评价，不是新盲测；没有使用官方验证集选型。','样本数':len(truth),
                'accuracy':accuracy_score(truth,predictions),'macro_f1':f1_score(truth,predictions,labels=list(range(len(classes))),average='macro',zero_division=0),
                '每类':classification_report(truth,predictions,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0)}
            (args.output/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps(metrics,ensure_ascii=False),flush=True)
        status = ('显存试跑完成' if args.preflight else '训练及开发评价完成，部署未验收') if complete_data else '达到步数预算，未完整遍历训练集'
    except BaseException:
        if model is not None and head is not None and optimizer is not None and completed > 0:
            try:
                save_checkpoint(f'interrupted_step_{completed:06d}')
            except Exception as exc:
                print('中断快照保存失败', str(exc), flush=True)
        raise
    finally:
        optimizer, head, model = None, None, None
        gc.collect()
        torch.cuda.empty_cache()
        finished.set()
        (args.output/'status.json').write_text(json.dumps({'状态':status,'steps':completed,
            'seconds':time.monotonic()-started,'观测最小空闲MiB':minimum[0]/1048576,
            '监测错误':monitor_errors,'可部署':False},ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
