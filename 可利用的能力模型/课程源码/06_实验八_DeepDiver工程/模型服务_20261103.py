# -*- coding: utf-8 -*-
"""实验八 步骤3：OpenAI 兼容的本地模型服务（替代 vllm_ascend）。

为什么需要它
------------
官方 DeepDiver 通过 `MODEL_REQUEST_URL` 调用一个 OpenAI 风格的
`/v1/chat/completions` 接口，官方部署方式是 docker + vllm-ascend。
本机没有 docker，也没有昇腾卡，因此这里用 transformers 直接起一个
**同协议**的最小服务：只要请求/返回结构一致，DeepDiver 代码一行都不用改。

官方实际发来的请求体（见 planner_agent.py:981）除了常规字段，还带了
  * `chat_template`：一段 Jinja 模板字符串，模板里用 [unused9]~[unused17] 这些
    特殊 token 拼出「系统/用户/助手/工具」的角色标记
  * `spaces_between_special_tokens`: False
所以本服务必须**优先使用请求里给的 chat_template**，否则模型看到的格式
和它训练时不一致，输出会明显变差。

接口
----
  POST /v1/chat/completions   OpenAI 兼容
  GET  /v1/models /health     探活

用法
----
  python 模型服务_20261103.py --model D:\\...\\openPangu-Embedded-7B-DeepDiver --port 8000 --quant 4bit
  然后设 MODEL_REQUEST_URL=http://127.0.0.1:8000/v1/chat/completions

注意
----
* 这是**单请求串行**的最小实现，没有 batching，吞吐远低于 vllm。
* 4bit 量化只为「能在 8GB 显存上跑起来」，会降低精度；报告中须写明。
"""
import argparse
import json
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {
    'model': None,
    'tokenizer': None,
    'lock': threading.Lock(),
    'args': None,
    'stats': {'请求数': 0, '生成token数': 0, '总耗时秒': 0.0},
}


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log(f'加载分词器 {args.model}')
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True,
                                        trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.padding_side != 'left':
        tok.padding_side = 'left'

    kwargs = dict(local_files_only=True, trust_remote_code=True,
                  low_cpu_mem_usage=True)
    if args.attn:
        kwargs['attn_implementation'] = args.attn

    if args.quant == '4bit':
        from transformers import BitsAndBytesConfig
        import torch as _t
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=_t.bfloat16)
        kwargs['device_map'] = {'': 0}
    elif args.quant == '8bit':
        from transformers import BitsAndBytesConfig
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs['device_map'] = {'': 0}
    else:
        kwargs['dtype'] = torch.bfloat16
        kwargs['device_map'] = 'auto'

    log(f'加载模型（量化={args.quant}，注意力={args.attn}）')
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval()
    log('模型就绪')
    STATE['model'] = model
    STATE['tokenizer'] = tok


DEFAULT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}{{ '<s>[unused9]系统：' + message['content'] + '[unused10]' }}{% endif %}"
    "{% if message['role'] == 'assistant' %}{{ '[unused9]助手：' + message['content'] + '[unused10]' }}{% endif %}"
    "{% if message['role'] == 'tool' %}{{ '[unused9]工具：' + message['content'] + '[unused10]' }}{% endif %}"
    "{% if message['role'] == 'function' %}{{ '[unused9]方法：' + message['content'] + '[unused10]' }}{% endif %}"
    "{% if message['role'] == 'user' %}{{ '[unused9]用户：' + message['content'] + '[unused10]' }}{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '[unused9]助手：' }}{% endif %}"
)


def build_prompt(messages, chat_template=None):
    """优先用请求里给的 chat_template（官方就是这么发的）。"""
    tok = STATE['tokenizer']
    tpl = chat_template or DEFAULT_TEMPLATE
    # 模板里可能出现 loop.first / messages[0] 之类，用官方同款接口渲染
    return tok.apply_chat_template(
        messages, chat_template=tpl, tokenize=False,
        add_generation_prompt=True)


def generate(messages, chat_template, temperature, max_tokens, top_p):
    import torch

    tok, model = STATE['tokenizer'], STATE['model']
    prompt = build_prompt(messages, chat_template)
    enc = tok(prompt, return_tensors='pt', truncation=True,
              max_length=STATE['args'].max_input).to(model.device)

    greedy = (temperature is None) or (temperature <= 1e-5)
    kw = dict(max_new_tokens=int(max_tokens or STATE['args'].max_new),
              pad_token_id=tok.eos_token_id,
              do_sample=not greedy)
    if not greedy:
        kw.update(temperature=float(temperature), top_p=float(top_p or 0.95))
    if tok.eos_token_id is not None:
        kw['eos_token_id'] = tok.eos_token_id

    t0 = time.time()
    with STATE['lock'], torch.inference_mode():
        out = model.generate(**enc, **kw)
    el = time.time() - t0

    new_tokens = out[0][enc['input_ids'].shape[1]:]
    text = tok.decode(new_tokens, skip_special_tokens=True)
    STATE['stats']['请求数'] += 1
    STATE['stats']['生成token数'] += int(new_tokens.shape[0])
    STATE['stats']['总耗时秒'] += el

    finish = 'stop'
    if new_tokens.shape[0] >= int(max_tokens or STATE['args'].max_new):
        finish = 'length'
    return text, int(new_tokens.shape[0]), finish, el


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith('/health'):
            self._send(200, {'status': 'ok', 'model_loaded': STATE['model'] is not None,
                             'stats': STATE['stats']})
        elif self.path.startswith('/v1/models'):
            self._send(200, {'object': 'list', 'data': [
                {'id': STATE['args'].served_name, 'object': 'model',
                 'owned_by': 'local-transformers'}]})
        else:
            self._send(404, {'error': 'not found'})

    def do_POST(self):
        if not self.path.startswith('/v1/chat/completions'):
            self._send(404, {'error': 'not found'})
            return
        try:
            n = int(self.headers.get('Content-Length', '0'))
            body = json.loads(self.rfile.read(n).decode('utf-8'))
        except Exception as e:
            self._send(400, {'error': f'请求体解析失败: {e}'})
            return

        if STATE['model'] is None:
            self._send(503, {'error': '模型尚未加载完成'})
            return

        try:
            messages = body.get('messages') or []
            text, ntok, finish, el = generate(
                messages,
                body.get('chat_template'),
                body.get('temperature'),
                body.get('max_tokens'),
                body.get('top_p'))
            self._send(200, {
                'id': 'chatcmpl-' + uuid.uuid4().hex[:16],
                'object': 'chat.completion',
                'created': int(time.time()),
                'model': body.get('model') or STATE['args'].served_name,
                'choices': [{
                    'index': 0,
                    'message': {'role': 'assistant', 'content': text},
                    'finish_reason': finish,
                }],
                'usage': {'completion_tokens': ntok,
                          'total_tokens': ntok,
                          'elapsed_seconds': round(el, 2)},
            })
            log(f'生成 {ntok} token，{el:.1f}s，finish={finish}')
        except Exception as e:
            traceback.print_exc()
            self._send(500, {'error': f'{type(e).__name__}: {e}'})


def main():
    ap = argparse.ArgumentParser(description='本地 OpenAI 兼容模型服务（替代 vllm_ascend）')
    ap.add_argument('--model', required=False,
                    default=r'D:\c语言\C++作业\高级人工智能资源\openPangu-Embedded-7B-DeepDiver')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--quant', choices=['4bit', '8bit', 'none'], default='4bit')
    ap.add_argument('--attn', default='sdpa', help='sdpa / eager / flash_attention_2')
    ap.add_argument('--max-input', type=int, default=16384)
    ap.add_argument('--max-new', type=int, default=4096)
    ap.add_argument('--served-name', default='pangu_auto')
    ap.add_argument('--no-load', action='store_true',
                    help='只起 HTTP 服务不加载权重，用于接口联调')
    args = ap.parse_args()
    STATE['args'] = args

    if not args.no_load:
        load_model(args)
    else:
        log('已跳过模型加载（--no-load），仅用于接口联调')

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    log(f'服务已启动 http://{args.host}:{args.port}/v1/chat/completions')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        log('收到中断，退出')
        srv.shutdown()


if __name__ == '__main__':
    main()
