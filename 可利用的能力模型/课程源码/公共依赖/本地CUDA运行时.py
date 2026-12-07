"""独立CUDA兼容副本；权重不变，原始昇腾模型目录不改动。"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '准备工作/CUDA兼容依赖/site-packages'))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['USE_TF'] = '0'
os.environ['HF_MODULES_CACHE'] = str(ROOT / '准备工作/CUDA兼容依赖/模型代码缓存')


def prepare_model(size='1b'):
    if size not in ['1b','7b','deepdiver']:raise ValueError('未知本机模型规模或类型')
    source = (ROOT / '实验三/models/openPangu-Embedded-1B-V1.1' if size == '1b' else
              Path(r'D:\c语言\C++作业\高级人工智能资源')/('openPangu-Embedded-7B-DeepDiver' if size=='deepdiver' else 'openPangu-Embedded-7B-V1.1'))
    target = (ROOT / '共享资源/models/openPangu-1B-CUDA兼容' if size == '1b' else
              source.parent / ('openPangu-DeepDiver-CUDA兼容' if size=='deepdiver' else 'openPangu-7B-CUDA兼容'))
    target.mkdir(parents=True, exist_ok=True)
    if size == '1b':
        weight = source / 'model.safetensors'
        expected = '65e70c8ed758083a0735a5e1c8d82be3ebcaa71436fc9d02ea5593640e68896c'
        with weight.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != expected or weight.stat().st_size != 2783034328:
            raise ValueError('原始1B权重校验失败')
    else:
        checks = json.loads((source / '四分片下载验收.json').read_text(encoding='utf-8'))
        official = json.loads((source / '官方仓库元数据.json').read_text(encoding='utf-8'))
        files = {r['rfilename']: r for r in official['siblings']}
        if len(checks) != 4:
            raise ValueError('7B缺少完整的四分片官方验收')
        for row in checks:
            item = files[row['文件']]
            if row['SHA256'] != item['lfs']['sha256'] or (source / row['文件']).stat().st_size != item['size']:
                raise ValueError('7B分片与官方验收不符')
        digest = {row['文件']: row['SHA256'] for row in checks}
    for item in source.iterdir():
        if not item.is_file():
            continue
        if item.name.endswith(('.下载日志.txt', '.校验.json')):
            continue
        dest = target / item.name
        if item.suffix == '.safetensors':
            if not dest.exists():
                os.link(item, dest)
        elif item.name not in ['modeling_openpangu_dense.py', 'tokenization_openpangu.py']:
            if not dest.exists():
                shutil.copy2(item, dest)
    code = (source / 'modeling_openpangu_dense.py').read_text(encoding='utf-8')
    start = code.index('import torch_npu\n')
    end = code.index('\nfrom transformers.activations', start)
    original = code[start:end]
    if 'NPU_ATTN_INFR = False' not in original or original.count('import torch_npu') != 1:
        raise ValueError('官方模型结构变化，不能自动适配')
    replacement = '# CUDA兼容：使用下方原生PyTorch注意力分支，不导入昇腾扩展。\nNPU_ATTN_INFR = False\n'
    adapted = code[:start] + replacement + code[end:]
    dest = target / 'modeling_openpangu_dense.py'
    if dest.exists() and dest.read_text(encoding='utf-8') != adapted:
        raise ValueError('兼容副本已有不同修改，请先审查')
    dest.write_text(adapted, encoding='utf-8')
    tokenizer_code = (source / 'tokenization_openpangu.py').read_text(encoding='utf-8')
    if tokenizer_code.count('self.sp_model.Load(vocab_file)') != 2:
        raise ValueError('分词器加载结构变化，请重新审查')
    tokenizer_adapted = tokenizer_code.replace('self.sp_model.Load(vocab_file)',
        'self.sp_model.LoadFromSerializedProto(__import__("pathlib").Path(vocab_file).read_bytes())')
    (target / 'tokenization_openpangu.py').write_text(tokenizer_adapted, encoding='utf-8')
    record = {'权重SHA256': digest, '权重变化': False, '原始目录': str(source),
              '兼容目录': str(target), '修改': '替换无条件torch_npu初始化块；SentencePiece由读取路径改为读取相同文件字节，兼容Windows中文路径',
              '原代码SHA256': hashlib.sha256(code.encode()).hexdigest(),
              '兼容代码SHA256': hashlib.sha256(adapted.encode()).hexdigest(),
              '平台限制': 'CUDA实测不能冒充昇腾910B或MindSpeed验证'}
    (target / '兼容说明.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    return target


class LocalModel:
    def __init__(self, size='1b', quantize=False, untie=False, attention='eager', checkpoint=None, adapter=None):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if transformers.__version__ != '4.53.2' or not torch.cuda.is_available():
            raise RuntimeError('需要隔离的transformers4.53.2和可用CUDA')
        self.torch = torch
        self.path = prepare_model(size)
        torch.set_num_threads(8)
        torch.manual_seed(42)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True, local_files_only=True)
        kwargs = {}
        if untie:
            kwargs['tie_word_embeddings'] = False
        if quantize:
            from transformers import BitsAndBytesConfig
            kwargs.update({'device_map': {'': 0}, 'quantization_config': BitsAndBytesConfig(load_in_4bit=True,
                bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)})
        self.model = AutoModelForCausalLM.from_pretrained(checkpoint or self.path, trust_remote_code=True,
            local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation=attention, **kwargs)
        if not quantize:
            self.model = self.model.to('cuda')
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model,adapter,is_trainable=False)
        self.model.eval()
        self.metadata = {'平台': '本机CUDA补充实验', '设备': torch.cuda.get_device_name(0),
                         'torch': torch.__version__, 'transformers': transformers.__version__,
                         '权重目录': str(self.path), '精度': 'bfloat16', '注意力': attention,
                         '模型参数数': self.model.num_parameters(),
                         'CUDA版本': torch.version.cuda, '模型规模': size,
                         '量化': 'NF4 4位双重量化' if quantize else '无',
                         '输入输出共享权重': self.model.config.tie_word_embeddings,
                         '显式关闭共享': untie,'训练检查点':str(checkpoint) if checkpoint else None,
                         'LoRA适配器':str(adapter) if adapter else None}

    def generate(self, prompt, max_new_tokens=256, max_input_tokens=8192, truncate=False):
        torch = self.torch
        messages = [{'role': 'system', 'content': ''}, {'role': 'user', 'content': prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        full = self.tokenizer(text, return_tensors='pt')
        original_count = full['input_ids'].shape[1]
        if original_count > max_input_tokens and not truncate:
            raise ValueError(f'输入{original_count}token超过上限{max_input_tokens}，拒绝静默截断')
        inputs = {k: v[:, :max_input_tokens].to('cuda') for k, v in full.items()}
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id, logits_to_keep=1)
        torch.cuda.synchronize()
        tokens = generated[0][inputs['input_ids'].shape[1]:]
        ended = len(tokens) > 0 and int(tokens[-1]) == self.tokenizer.eos_token_id
        return {'raw_output': self.tokenizer.decode(tokens, skip_special_tokens=False),
                'prediction': self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                '输入token数': inputs['input_ids'].shape[1], '原始输入token数': original_count,
                '输入截断': original_count > max_input_tokens, '输出token数': len(tokens),
                'truncated': len(tokens) >= max_new_tokens and not ended,
                '耗时秒': time.perf_counter() - start}

    def generate_batch(self, prompts, max_new_tokens=256, max_input_tokens=8192, truncate=False, stop_repetition=False):
        torch = self.torch
        texts = [self.tokenizer.apply_chat_template([{'role':'system','content':''},
                 {'role':'user','content':prompt}], tokenize=False, add_generation_prompt=True) for prompt in prompts]
        original_counts = [len(ids) for ids in self.tokenizer(texts)['input_ids']]
        if max(original_counts) > max_input_tokens and not truncate:
            raise ValueError('批次存在超长输入，拒绝静默截断')
        old_padding = self.tokenizer.padding_side
        self.tokenizer.padding_side = 'left'
        try:
            inputs = self.tokenizer(texts, return_tensors='pt', padding=True,
                truncation=truncate, max_length=max_input_tokens if truncate else None).to('cuda')
        finally:
            self.tokenizer.padding_side = old_padding
        torch.cuda.synchronize()
        start = time.perf_counter()
        stopped = {}
        extra = {}
        if stop_repetition:
            from transformers import StoppingCriteria, StoppingCriteriaList
            width = inputs['input_ids'].shape[1]
            eos_id = self.tokenizer.eos_token_id

            class RepeatedBlockStop(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    count = input_ids.shape[1] - width
                    result = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
                    if count >= 64:
                        blocks = input_ids[:, -64:].reshape(input_ids.shape[0], 4, 16)
                        result = (blocks[:, 1:, :] == blocks[:, :1, :]).all(dim=2).all(dim=1)
                        result &= ~(input_ids[:, width:] == eos_id).any(dim=1)
                        for index in result.nonzero().flatten().tolist():
                            stopped.setdefault(index, count)
                    return result

            extra['stopping_criteria'] = StoppingCriteriaList([RepeatedBlockStop()])
        with torch.inference_mode():
            generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id, logits_to_keep=1, **extra)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        results = []
        for index, sequence in enumerate(generated):
            tokens = sequence[inputs['input_ids'].shape[1]:].tolist()
            if index in stopped:
                tokens = tokens[:stopped[index]]
            ended = self.tokenizer.eos_token_id in tokens
            if ended:
                tokens = tokens[:tokens.index(self.tokenizer.eos_token_id) + 1]
            results.append({'raw_output': self.tokenizer.decode(tokens, skip_special_tokens=False),
                'prediction': self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                '输入token数': int(inputs['attention_mask'][index].sum()), '原始输入token数': original_counts[index],
                '输入截断': original_counts[index] > max_input_tokens, '输出token数': len(tokens),
                'truncated': len(tokens) >= max_new_tokens and not ended,
                '耗时秒': elapsed / len(prompts), '批次耗时秒': elapsed, '批量大小': len(prompts),
                '重复循环停止': index in stopped and not ended,
                '耗时口径': '批次墙钟时间按本批样本数均摊'})
        return results

    def generate_choices(self, prompt, choices):
        """只约束输出语法，候选之间仍由模型逐token选择。"""
        torch=self.torch
        text=self.tokenizer.apply_chat_template([{'role':'system','content':''},
            {'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
        inputs=self.tokenizer(text,return_tensors='pt').to('cuda')
        width=inputs['input_ids'].shape[1]
        candidates=[self.tokenizer.encode(s,add_special_tokens=False)+[self.tokenizer.eos_token_id] for s in choices]

        def allowed(batch_id, token_ids):
            suffix=token_ids[width:].tolist()
            return sorted({row[len(suffix)] for row in candidates if len(row)>len(suffix) and row[:len(suffix)]==suffix})

        torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            output=self.model.generate(**inputs,do_sample=False,max_new_tokens=max(map(len,candidates)),
                prefix_allowed_tokens_fn=allowed,pad_token_id=self.tokenizer.eos_token_id,logits_to_keep=1)
        torch.cuda.synchronize()
        tokens=output[0][width:]
        answer=self.tokenizer.decode(tokens,skip_special_tokens=True).strip()
        if answer not in choices:raise ValueError('约束解码没有生成合法候选')
        return {'raw_output':self.tokenizer.decode(tokens,skip_special_tokens=False),'prediction':answer,
                'truncated':False,'耗时秒':time.perf_counter()-start,'候选空间':choices,
                '说明':'只限制格式，未强制选择某个决策'}


if __name__ == '__main__':
    runtime = LocalModel()
    print(json.dumps(runtime.metadata, ensure_ascii=False), flush=True)
    result = runtime.generate('请只回答一个数字：1加1等于几？', max_new_tokens=32)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    out = ROOT / '实验三/CUDA运行/加载与生成验收.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'环境': runtime.metadata, '真实生成': result}, ensure_ascii=False, indent=2), encoding='utf-8')
