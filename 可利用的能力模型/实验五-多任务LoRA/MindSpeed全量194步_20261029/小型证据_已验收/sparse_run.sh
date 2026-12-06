#!/usr/bin/env bash
# 根据已定位的大词表损失显存峰值修复；不缩短样本、不改训练目标。
set -euo pipefail
R=/home/ma-user/work/lab5_full_20261029
exec >>"$R/监督位置投影执行.log" 2>&1
trap 'rc=$?; echo "$rc" > "$R/监督位置退出码.txt"; date -Is > "$R/监督位置退出时间.txt"' EXIT
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest MAX_JOBS=4 PYTHONUNBUFFERED=1
export COURSE_ROOT=/tmp/lab5_full_course_20261029 MODEL_1B=/tmp/lab5_full_effective_20261029 SEQ_LENGTH=4096 GBS=8
export PATH=/tmp/lab5_full_deps/bin:$PATH
export PYTHONPATH=/tmp/lab5_full_deps:/home/ma-user/work/lab6_20261024/deps:$COURSE_ROOT/共享资源/训练工程/MindSpeed-LLM/MindSpeed:$COURSE_ROOT/共享资源/训练工程/MindSpeed-LLM
cp "$COURSE_ROOT/实验五/运行/logs/smoke_lr2e-5_gbs8.log" "$R/首次烟测OOM.log"
python "$R/sparse_patch.py"
export LAB5_SPARSE_SFT=1
ENTRY="$COURSE_ROOT/实验五/准备/本轮全量.sh"
bash "$ENTRY" smoke
python - <<'PY'
from pathlib import Path
import os,re,torch,json,math
r=Path(os.environ['COURSE_ROOT'])/'实验五/运行';log=(r/'logs/smoke_lr2e-5_gbs8.log').read_text()
g=[float(x) for x in re.findall(r'grad norm:\s*([0-9.eE+-]+)',log)]
assert len(g)==2 and all(math.isfinite(x) and x>0 for x in g),g
loss=[float(x) for x in re.findall(r'lm loss:\s*([0-9.eE+-]+)',log)]
assert abs(loss[0]-0.1672084)<0.0002,(loss[0],'应与原完整投影首步一致')
assert abs(g[0]-38.898)<0.15,(g[0],'应与原完整投影首步梯度一致')
a=torch.load(r/'mcore_base/iter_0000001/mp_rank_00/model_optim_rng.pt',map_location='cpu')['model']
b=torch.load(r/'checkpoints_smoke_lr2e-5_gbs8/iter_0000002/mp_rank_00/model_optim_rng.pt',map_location='cpu')['model']
changed=sum(not torch.equal(a[k],v) for k,v in b.items() if torch.is_tensor(v))
assert changed>0 and all(torch.isfinite(v).all() for v in b.values() if torch.is_tensor(v))
Path('/home/ma-user/work/lab5_full_20261029/两步真实门禁.json').write_text(json.dumps({'有限非零梯度':g,'loss':loss,'更新张量数':changed,'与原首步loss及梯度相符':True,'正式训练从原基座另开':True},ensure_ascii=False))
PY
bash "$ENTRY" train
cp -r "$COURSE_ROOT/实验五/运行/logs" "$R/完整日志"
date -Is > "$R/完整一轮训练结束.txt"
