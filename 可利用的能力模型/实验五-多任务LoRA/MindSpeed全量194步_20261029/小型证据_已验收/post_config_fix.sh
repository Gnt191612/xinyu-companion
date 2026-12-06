#!/usr/bin/env bash
# 仅在完整194步正常退出后转换和固定验证，不挑选检查点。
set -euo pipefail
R=/home/ma-user/work/lab5_full_20261029
exec >>"$R/后处理.log" 2>&1
trap 'rc=$?; echo "$rc" > "$R/后处理退出码.txt"' EXIT
while ! test -f "$R/完整一轮训练结束.txt"; do
  test ! -f "$R/监督位置退出码.txt" || exit 1
  test "$(date +%s)" -lt "$(date -d '2026-10-29 15:53:00 +0800' +%s)" || exit 2
  sleep 10
done
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest MAX_JOBS=4 PYTHONUNBUFFERED=1
export COURSE_ROOT=/tmp/lab5_full_course_20261029
export PATH=/tmp/lab5_full_deps/bin:$PATH
export PYTHONPATH=/tmp/lab5_full_deps:/home/ma-user/work/lab6_20261024/deps:$COURSE_ROOT/共享资源/训练工程/MindSpeed-LLM/MindSpeed:$COURSE_ROOT/共享资源/训练工程/MindSpeed-LLM
echo '复用已持久化且验收的无损检查点，补齐导出根目录模板'
cd "$COURSE_ROOT/共享资源/训练工程/MindSpeed-LLM"
timeout --signal=INT --kill-after=20s 300s python convert_ckpt.py --model-type GPT --load-model-type mg --save-model-type hf --load-dir "$COURSE_ROOT/实验五/运行/checkpoints_train_lr2e-5_gbs8" --save-dir /tmp/lab5_full_export_20261029 --add-qkv-bias --add-dense-bias --params-dtype bf16 --use-mcore-models
python - <<'PY'
from pathlib import Path
from safetensors.torch import load_file
import torch,json,shutil
r=Path('/home/ma-user/work/lab5_full_20261029');s=Path('/tmp/lab5_full_effective_20261029');d=Path('/tmp/lab5_full_export_20261029/mg2hf')
a=load_file(str(s/'model.safetensors'));b={}
for p in d.glob('*.safetensors'):b.update(load_file(str(p)))
assert a.keys()==b.keys()
changed=0
for k,v in a.items():
    assert v.shape==b[k].shape and torch.isfinite(b[k]).all(),k
    changed+=int(not torch.equal(v,b[k]))
assert changed>0
for p in s.iterdir():
    if p.is_file() and p.suffix!='.safetensors':shutil.copy2(p,d/p.name)
(r/'全量回HF验收.json').write_text(json.dumps({'张量数':len(b),'更新张量数':changed,'有限及shape通过':True,'不是效果验收':True},ensure_ascii=False))
PY
timeout --signal=INT --kill-after=20s 300s python "$R/eval64.py"
date -Is > "$R/全量评价结束.txt"
