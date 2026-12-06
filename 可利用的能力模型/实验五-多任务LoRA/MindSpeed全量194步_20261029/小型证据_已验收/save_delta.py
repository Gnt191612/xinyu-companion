"""相对同轮有效mcore基座保存逐字节XOR；重建逐张量完全一致才交付。"""
from pathlib import Path
import hashlib,io,json,shutil,zipfile
import numpy as np
import torch

torch.set_num_threads(4)
r=Path('/home/ma-user/work/lab5_full_20261029')
run=Path('/tmp/lab5_full_course_20261029/实验五/运行')
folder=run/'checkpoints_train_lr2e-5_gbs8'
step=int((folder/'latest_checkpointed_iteration.txt').read_text())
src=folder/f'iter_{step:07d}/mp_rank_00/model_optim_rng.pt'
base=torch.load(run/'mcore_base/iter_0000001/mp_rank_00/model_optim_rng.pt',map_location='cpu')['model']
state=torch.load(src,map_location='cpu');trained=state.pop('model')
assert state['iteration']==step and base.keys()==trained.keys()
dst=Path('/tmp/lab5_full_delta_20261029.zip');rows=[];other={};changed=0
with zipfile.ZipFile(dst,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for i,(k,v) in enumerate(trained.items()):
        if not torch.is_tensor(v):other[k]=v;continue
        a=base[k];assert a.shape==v.shape and a.dtype==v.dtype and torch.isfinite(v).all(),k
        aa=a.contiguous().view(torch.uint8).reshape(-1).numpy();bb=v.contiguous().view(torch.uint8).reshape(-1).numpy()
        delta=np.bitwise_xor(aa,bb);entry=f'tensors/{i:04d}.xor'
        z.writestr(entry,delta.tobytes())
        assert np.array_equal(np.bitwise_xor(aa,np.frombuffer(z.read(entry),dtype=np.uint8)),bb),k
        ch=bool(np.any(delta));changed+=int(ch)
        rows.append({'key':k,'shape':list(v.shape),'dtype':str(v.dtype),'entry':entry,'训练后字节SHA256':hashlib.sha256(bb).hexdigest(),'基座字节SHA256':hashlib.sha256(aa).hexdigest(),'更新':ch})
    state['model非张量']=other
    buf=io.BytesIO();torch.save(state,buf);z.writestr('metadata.pt',buf.getvalue())
    record={'实际步数':step,'目标步数':194,'完整一轮':step==194,'张量数':len(rows),'更新张量数':changed,'基座':'本轮有效共享权重HF→mcore，不是原raw零输出层','原HF权重SHA':'65e70c8ed758083a0735a5e1c8d82be3ebcaa71436fc9d02ea5593640e68896c','逐张量XOR重建完全相同':True,'非量化':True,'优化器保存':False,'尚未独立效果验收':True,'tensors':rows}
    z.writestr('manifest.json',json.dumps(record,ensure_ascii=False,indent=2))
assert changed>0
with zipfile.ZipFile(dst) as z:assert z.testzip() is None
summary={k:v for k,v in record.items() if k!='tensors'}
summary.update({'压缩字节':dst.stat().st_size,'SHA256':hashlib.sha256(dst.read_bytes()).hexdigest(),'ZIPCRC':'通过'})
if shutil.disk_usage(r).free>dst.stat().st_size+50*1024**2:
    target=r/'全量最新检查点_无损差分.zip';shutil.copy2(dst,target)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==summary['SHA256']
    summary['持久化']=str(target)
else:summary['持久化']=False
(r/'全量差分验收.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False),flush=True)
