#!/usr/bin/env bash
# 按步骤运行；默认只核验，不自动安装环境或启动计费资源。
set -euo pipefail
COURSE_ROOT="${COURSE_ROOT:-/home/ma-user/work/course_20242081650}"
MODEL_1B="${MODEL_1B:-/home/ma-user/work/lab3/models/openPangu-Embedded-1B-V1.1}"
CODE_ROOT="$COURSE_ROOT/共享资源/训练工程/MindSpeed-LLM"
RUN_ROOT="$COURSE_ROOT/实验五/运行"
SEQ_LENGTH="${SEQ_LENGTH:-2048}"
GBS="${GBS:-8}"
LR="${LR:-2e-5}"
mkdir -p "$RUN_ROOT/logs"
export COURSE_ROOT MODEL_1B RUN_ROOT SEQ_LENGTH GBS
export ASCEND_RT_VISIBLE_DEVICES=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
cd "$CODE_ROOT"
export PYTHONPATH="$CODE_ROOT/MindSpeed:$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-check}" in
  check)
    python - <<'PY'
import hashlib, importlib, json, os, shutil
from pathlib import Path
model = Path(os.environ['MODEL_1B'])
weight = model / 'model.safetensors'
assert weight.stat().st_size == 2783034328, '模型权重未完整传入'
digest = hashlib.file_digest(weight.open('rb'), 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else None
if digest is None:
    h = hashlib.sha256()
    with weight.open('rb') as f:
        for block in iter(lambda: f.read(8388608), b''): h.update(block)
    digest = h.hexdigest()
assert digest == '65e70c8ed758083a0735a5e1c8d82be3ebcaa71436fc9d02ea5593640e68896c', '模型哈希不符'
versions = {}
for name in ['torch', 'torch_npu', 'transformers', 'apex', 'mindspeed', 'datasets', 'sentencepiece']:
    module = importlib.import_module(name)
    versions[name] = getattr(module, '__version__', '已导入，无版本字段')
import torch, transformers
assert torch.npu.is_available(), 'NPU不可用'
assert transformers.__version__ == '4.53.2', 'Transformers版本不符'
assert shutil.disk_usage(os.environ['RUN_ROOT']).free >= 7 * 1024**3, '至少预留7GiB供转换权重、最终权重和缓存；本方案不保存优化器'
source = Path(os.environ['COURSE_ROOT']) / '实验五/准备/正式IMDB划分/train.jsonl'
assert source.is_file(), '正式训练集缺失'
record = {'版本': versions, '权重SHA256': digest, '状态': '环境导入通过；不等于算子编译、转换或训练通过'}
(Path(os.environ['RUN_ROOT']) / '环境核验.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(record, ensure_ascii=False, indent=2))
PY
    ;;
  cache)
    mkdir -p "$RUN_ROOT/input_train" "$RUN_ROOT/cache"
    cp "$COURSE_ROOT/实验五/准备/正式IMDB划分/train.jsonl" "$RUN_ROOT/input_train/train.jsonl"
    python preprocess_data.py --input "$RUN_ROOT/input_train" \
      --tokenizer-name-or-path "$MODEL_1B" --output-prefix "$RUN_ROOT/cache/sft" \
      --workers 4 --tokenizer-type PretrainedFromHF --handler-name PanguInstructionHandler \
      --seq-length "$SEQ_LENGTH" --pack 2>&1 | tee "$RUN_ROOT/logs/cache.log"
    ;;
  convert)
    test ! -e "$RUN_ROOT/mcore_base/latest_checkpointed_iteration.txt"
    python convert_ckpt.py --model-type GPT --load-model-type hf --save-model-type mg \
      --load-dir "$MODEL_1B" --save-dir "$RUN_ROOT/mcore_base" --tokenizer-model "$MODEL_1B" \
      --add-qkv-bias --add-dense-bias --target-tensor-parallel-size 1 \
      --target-pipeline-parallel-size 1 --params-dtype bf16 --use-mcore-models \
      2>&1 | tee "$RUN_ROOT/logs/convert.log"
    ;;
  smoke|train)
    test -f "$RUN_ROOT/环境核验.json"
    test -f "$RUN_ROOT/mcore_base/latest_checkpointed_iteration.txt"
    test -f "$RUN_ROOT/cache/sft_packed_input_ids_document.idx"
    ITERS="$(python - <<'PY'
import math, os
from megatron.core.datasets.indexed_dataset import IndexedDataset
data = IndexedDataset(os.environ['RUN_ROOT'] + '/cache/sft_packed_input_ids_document')
assert len(data) > 0
print(math.ceil(len(data) / int(os.environ['GBS'])))
PY
)"
    STAGE="$1"
    if [[ "$STAGE" == train ]]; then test -f "$RUN_ROOT/全训练样本缓存通过"; fi
    if [[ "$STAGE" == smoke ]]; then ITERS=2; fi
    WARMUP=$((ITERS / 20))
    SAVE_DIR="$RUN_ROOT/checkpoints_${STAGE}_lr${LR}_gbs${GBS}"
    test ! -e "$SAVE_DIR/latest_checkpointed_iteration.txt"
    printf '阶段=%s 打包后单轮步数=%s 序列上限=%s 全局批量=%s 学习率=%s\n' "$STAGE" "$ITERS" "$SEQ_LENGTH" "$GBS" "$LR" | tee "$RUN_ROOT/logs/${STAGE}_参数.txt"
    timeout --signal=INT 1400s torchrun --nproc_per_node 1 --master_port 6035 posttrain_gpt.py \
      --stage sft --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
      --use-mcore-models --micro-batch-size 1 --global-batch-size "$GBS" \
      --use-flash-attn --use-rotary-position-embeddings --tokenizer-type PretrainedFromHF \
      --tokenizer-name-or-path "$MODEL_1B" --tokenizer-not-use-fast \
      --num-layers 26 --hidden-size 1536 --ffn-hidden-size 6144 --num-attention-heads 12 \
      --group-query-attention --num-query-groups 6 --seq-length "$SEQ_LENGTH" \
      --max-position-embeddings 32768 --make-vocab-size-divisible-by 1 --padded-vocab-size 153376 \
      --disable-bias-linear --add-qkv-bias --add-dense-bias --attention-dropout 0.0 \
      --hidden-dropout 0.0 --init-method-std 0.02 --position-embedding-type rope \
      --rotary-base 4000000.0 --normalization RMSNorm --norm-epsilon 1e-5 --swiglu \
      --untie-embeddings-and-output-weights --no-masked-softmax-fusion --attention-softmax-in-fp32 --finetune --is-instruction-dataset \
      --recompute-granularity full --recompute-method block --recompute-num-layers 26 --no-gradient-accumulation-fusion --no-load-optim --no-load-rng --bf16 --seed 42 \
      --vocab-size 153376 --lr-decay-style cosine --lr "$LR" --min-lr 1e-6 \
      --lr-warmup-iters "$WARMUP" --optimizer adam --weight-decay 0.1 --clip-grad 1.0 \
      --loss-scale 1.0 --adam-beta1 0.9 --adam-beta2 0.95 --train-iters "$ITERS" \
      --data-path "$RUN_ROOT/cache/sft" --split 100,0,0 --eval-iters 0 \
      --log-interval 1 --save-interval 25 --no-save-optim --no-save-rng \
      --load "$RUN_ROOT/mcore_base" --save "$SAVE_DIR" --distributed-backend nccl \
      2>&1 | tee "$RUN_ROOT/logs/${STAGE}_lr${LR}_gbs${GBS}.log"
    test "$(cat "$SAVE_DIR/latest_checkpointed_iteration.txt")" = "$ITERS"
    if [[ "$STAGE" == smoke ]]; then touch "$RUN_ROOT/两步试训通过"; fi
    ;;
  *) echo '可用步骤：check、cache、convert、smoke、train' >&2; exit 2 ;;
esac
