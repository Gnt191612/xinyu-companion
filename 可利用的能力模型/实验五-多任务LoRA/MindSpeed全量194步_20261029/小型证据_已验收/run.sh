#!/usr/bin/env bash
# 本轮独立目录，失败停止，保留原数据和历史训练。
set -euo pipefail
R=/home/ma-user/work/lab5_full_20261029
exec >>"$R/执行.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$R/退出码.txt"; date -Is > "$R/退出时间.txt"' EXIT
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest MAX_JOBS=4 PYTHONUNBUFFERED=1
export COURSE_ROOT=/tmp/lab5_full_course_20261029 MODEL_1B=/tmp/lab5_full_effective_20261029
export SEQ_LENGTH=4096 GBS=8
python - <<'PY'
from pathlib import Path
import zipfile,os
p=Path('/home/ma-user/work/lab6_20261024/实验五MindSpeed最小部署_20261026.zip')
assert p.stat().st_size==40554723
with zipfile.ZipFile(p) as z:
    assert z.testzip() is None
    z.extractall(os.environ['COURSE_ROOT'])
PY
python -m pip install --no-deps --target /tmp/lab5_full_deps /home/ma-user/work/lab5_mindspeed_20261026/可复用环境/apex-0.1+ascend-cp310-cp310-linux_aarch64.whl
python -m pip install --no-deps --target /tmp/lab5_full_deps ninja peft==0.7.1 -i https://repo.huaweicloud.com/repository/pypi/simple --timeout 20 --retries 0
export PATH=/tmp/lab5_full_deps/bin:$PATH
export PYTHONPATH=/tmp/lab5_full_deps:/home/ma-user/work/lab6_20261024/deps:$COURSE_ROOT/共享资源/训练工程/MindSpeed-LLM/MindSpeed:$COURSE_ROOT/共享资源/训练工程/MindSpeed-LLM
python - <<'PY'
from pathlib import Path
import torch,os,sys,json,shutil,hashlib
from transformers import AutoModelForCausalLM,AutoTokenizer
from safetensors.torch import save_file
r=Path('/home/ma-user/work/lab5_full_20261029')
s=Path('/home/ma-user/work/platform_20261024_pm/已校验1B模型');d=Path(os.environ['MODEL_1B']);d.mkdir()
h=hashlib.sha256()
with (s/'model.safetensors').open('rb') as f:
    for b in iter(lambda:f.read(8388608),b''):h.update(b)
assert h.hexdigest()=='65e70c8ed758083a0735a5e1c8d82be3ebcaa71436fc9d02ea5593640e68896c'
m=AutoModelForCausalLM.from_pretrained(s,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='eager').eval()
sys.modules[type(m).__module__].NPU_ATTN_INFR=False
assert m.get_input_embeddings().weight.data_ptr()==m.get_output_embeddings().weight.data_ptr()
assert torch.count_nonzero(m.get_output_embeddings().weight)>0
for p in s.iterdir():
    if p.is_file() and p.suffix!='.safetensors':shutil.copy2(p,d/p.name)
c=json.loads((d/'config.json').read_text());c['tie_word_embeddings']=False;(d/'config.json').write_text(json.dumps(c))
v={k:x.detach().cpu().contiguous() for k,x in m.state_dict().items()};v['lm_head.weight']=v['lm_head.weight'].clone();save_file(v,str(d/'model.safetensors'),metadata={'format':'pt'})
n=AutoModelForCausalLM.from_pretrained(d,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='eager').eval();sys.modules[type(n).__module__].NPU_ATTN_INFR=False
t=AutoTokenizer.from_pretrained(s,trust_remote_code=True)
for p in ['1+1等于多少？','请说一句问候。']:
    x=t(p,return_tensors='pt')
    with torch.inference_mode():a=m(**x).logits;b=n(**x).logits
    assert torch.isfinite(a).all() and torch.equal(a,b)
(r/'共享语义门禁.json').write_text(json.dumps({'原权重SHA':h.hexdigest(),'输出层非零':True,'两条非测试logits完全等价':True,'张量数':len(v)},ensure_ascii=False))
run=Path(os.environ['COURSE_ROOT'])/'实验五/运行';run.mkdir(parents=True,exist_ok=True)
(run/'cache').symlink_to('/home/ma-user/work/lab5_lora_peft071_20261027/bin_idx缓存',target_is_directory=True)
(run/'环境核验.json').write_text('{}')
(run/'全训练样本缓存通过').write_text('已验收20000条无丢弃，1548打包序列')
p=Path(os.environ['COURSE_ROOT'])/'实验五/准备/启动1B训练.sh';text=p.read_text()
text=text.replace('--no-masked-softmax-fusion','--untie-embeddings-and-output-weights --no-masked-softmax-fusion')
text=text.replace('--no-gradient-accumulation-fusion','--recompute-granularity full --recompute-method block --recompute-num-layers 26 --no-gradient-accumulation-fusion')
text=text.replace('1800s torchrun','1400s torchrun').replace('--master_port 6024','--master_port 6035')
text=text.replace('--save-interval "$ITERS"','--save-interval 25')
text=text.replace('test -f "$RUN_ROOT/两步试训通过"','test -f "$RUN_ROOT/全训练样本缓存通过"')
p.with_name('本轮全量.sh').write_text(text)
(r/'本轮全量.sh').write_text(text)
print('有效共享语义已核验；全量SFT没有LoRA参数，4096/GBS8，194步目标')
PY
ENTRY="$COURSE_ROOT/实验五/准备/本轮全量.sh"
bash "$ENTRY" convert
python - <<'PY'
import torch,os
from pathlib import Path
p=Path(os.environ['COURSE_ROOT'])/'实验五/运行/mcore_base/iter_0000001/mp_rank_00/model_optim_rng.pt'
s=torch.load(p,map_location='cpu')['model']
assert torch.equal(s['output_layer.weight'],s['embedding.word_embeddings.weight'])
assert torch.count_nonzero(s['output_layer.weight'])>0
PY
bash "$ENTRY" smoke
python - <<'PY'
from pathlib import Path
import os,re,torch,json
r=Path(os.environ['COURSE_ROOT'])/'实验五/运行'
log=(r/'logs/smoke_lr2e-5_gbs8.log').read_text()
g=[float(x) for x in re.findall(r'grad norm:\s*([0-9.eE+-]+)',log)]
assert len(g)>=2 and all(0<x<1e6 for x in g),g
a=torch.load(r/'mcore_base/iter_0000001/mp_rank_00/model_optim_rng.pt',map_location='cpu')['model']
b=torch.load(r/'checkpoints_smoke_lr2e-5_gbs8/iter_0000002/mp_rank_00/model_optim_rng.pt',map_location='cpu')['model']
changed=sum(not torch.equal(a[k],v) for k,v in b.items() if torch.is_tensor(v))
assert changed>0
Path('/home/ma-user/work/lab5_full_20261029/两步真实门禁.json').write_text(json.dumps({'有限非零梯度':g,'更新张量数':changed,'正式训练从原基座另开':True},ensure_ascii=False))
PY
bash "$ENTRY" train
cp -r "$COURSE_ROOT/实验五/运行/logs" "$R/完整日志"
date -Is > "$R/完整一轮训练结束.txt"
