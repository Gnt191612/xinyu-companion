"""利用已有3B冻结基座提取语义特征；可续跑，限制本进程显存并监测整卡余量。"""
import argparse
import gc
import hashlib
import json
import os
import subprocess
from pathlib import Path
import threading
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig


def card_free():
    result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, check=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
    return int(result.stdout.strip()) * 1048576


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--max-length', type=int, default=256)
    args = parser.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    torch.set_num_threads(1)
    torch.cuda.init()
    free, total = torch.cuda.mem_get_info()
    free = min(free, card_free())
    reserve = 2048 * 1048576
    budget = free - reserve - 256 * 1048576
    if budget < 2500 * 1048576:
        raise RuntimeError('保留2GiB余量后预算不足，未启动模型加载，不关闭其他应用。')
    torch.cuda.set_per_process_memory_fraction(min(budget / total, 0.65), 0)
    rows = [json.loads(x) for x in args.data.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    identity = {'data_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'model': str(args.model.resolve()), 'config_sha256': hashlib.sha256((args.model / 'config.json').read_bytes()).hexdigest(),
        'max_length': args.max_length, 'representation': '最后层token平均池化和末token拼接，各自L2归一化；用户末轮文本；NF4冻结基座',
        '样本数': len(rows), '显存安全水位MiB': 2048, '本次分配预算MiB': round(budget / 1048576)}
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = args.output / 'metadata.json'
    if metadata.exists():
        old = json.loads(metadata.read_text(encoding='utf-8'))
        for key in ['data_sha256', 'model', 'config_sha256', 'max_length', 'representation', '样本数']:
            assert old[key] == identity[key], f'续跑配置不一致：{key}'
    else:
        metadata.write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding='utf-8')
        (args.output / 'ids.json').write_text(json.dumps([r['input']['id'] for r in rows]), encoding='utf-8')
    done_path = args.output / 'completed.npy'
    if done_path.exists():
        done = np.load(done_path)
    else:
        done = np.zeros(len(rows), dtype=bool)
    limit = min(args.limit or len(rows), len(rows))
    if done[:limit].all():
        print('指定范围已经提取，无需加载模型。', flush=True)
        return
    stop = threading.Event()
    finished = threading.Event()
    minimum_free = [free]
    monitor_error = []

    def monitor():
        while not finished.wait(0.5):
            try:
                current, _ = torch.cuda.mem_get_info()
                current = min(current, card_free())
                minimum_free[0] = min(minimum_free[0], current)
                if current < reserve:
                    stop.set()
            except Exception as exc:
                monitor_error.append(str(exc))
                stop.set()

    threading.Thread(target=monitor, daemon=True).start()
    started = time.monotonic()
    model = None
    features = None
    truncations = 0
    status = '未完成'
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, truncation_side='left')
        model = AutoModel.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
            device_map={'': 0}, attn_implementation='sdpa', quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16))
        model.eval()
        dim = model.config.hidden_size * 2
        feature_path = args.output / 'features.npy'
        features = np.lib.format.open_memmap(feature_path, mode='r+' if feature_path.exists() else 'w+',
            dtype=np.float32, shape=(len(rows), dim))
        with (args.output / 'progress.jsonl').open('a', encoding='utf-8') as log, torch.inference_mode():
            for index in range(limit):
                if done[index]:
                    continue
                current, _ = torch.cuda.mem_get_info()
                minimum_free[0] = min(minimum_free[0], current)
                if stop.is_set() or current < reserve:
                    raise RuntimeError('整卡余量低于2GiB安全水位，停止本进程特征提取；其他应用保留。')
                text = next(t['content'] for t in reversed(rows[index]['input']['history']) if t['role'] == 'user')
                ids = tokenizer.encode(text, add_special_tokens=True)
                truncated = len(ids) > args.max_length
                truncations += truncated
                inputs = torch.tensor([ids[-args.max_length:]], device='cuda')
                hidden = model(input_ids=inputs, use_cache=False).last_hidden_state[0].float()
                mean, last = hidden.mean(0), hidden[-1]
                vector = torch.cat([torch.nn.functional.normalize(mean, dim=0), torch.nn.functional.normalize(last, dim=0)])
                features[index] = vector.cpu().numpy()
                done[index] = True
                log.write(json.dumps({'index': index, 'id': rows[index]['input']['id'],
                    'original_tokens': len(ids), 'truncated': truncated}) + '\n')
                del inputs, hidden, mean, last, vector
                if index % 50 == 0 or index + 1 == limit:
                    features.flush()
                    np.save(done_path, done)
                    log.flush()
                    print(json.dumps({'completed': int(done.sum()), 'total': len(rows),
                        'seconds': round(time.monotonic() - started, 1),
                        'min_free_MiB': round(minimum_free[0] / 1048576)}), flush=True)
        status = '指定范围已完成'
    finally:
        if features is not None:
            features.flush()
        np.save(done_path, done)
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        finished.set()
        report = {'状态': status, '累计完成': int(done.sum()), '本次截断数': truncations,
            '本次秒': time.monotonic() - started, '观测最小空闲MiB': minimum_free[0] / 1048576,
            '监测错误': monitor_error, '限制': '分配上限及轮询不能绝对阻止其他应用引发的瞬时峰值；2GiB安全水位高于用户1.5GiB要求。'}
        (args.output / 'last_run.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
