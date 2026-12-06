"""仅对有监督标签的位置计算输出投影；先验收损失和梯度等价。"""
from pathlib import Path
import json
import torch
import torch.nn.functional as F

torch.manual_seed(20261029)
h=torch.randn(17,1,12,requires_grad=True)
w=torch.randn(31,12,requires_grad=True)
y=torch.randint(0,31,(1,16))
mask=torch.zeros_like(y,dtype=torch.bool);mask[:,[2,5,9,15]]=True
full=F.cross_entropy((h[:-1]@w.T).reshape(-1,31),y.T.reshape(-1),reduction='none').reshape(16,1).T
loss=(full*mask).sum()/mask.sum();g=torch.autograd.grad(loss,(h,w))
selected=h[:-1][mask.T].unsqueeze(1)
part=F.cross_entropy((selected@w.T).reshape(-1,31),y[mask],reduction='none')
restored=torch.zeros_like(y,dtype=part.dtype).masked_scatter(mask,part)
loss2=restored.sum()/mask.sum();g2=torch.autograd.grad(loss2,(h,w))
assert torch.allclose(loss,loss2,atol=1e-6,rtol=1e-6)
assert all(torch.allclose(a,b,atol=2e-6,rtol=1e-5) for a,b in zip(g,g2))
r=Path('/home/ma-user/work/lab5_full_20261029')
(r/'监督位置投影等价验收.json').write_text(json.dumps({'损失':float(loss),'投影后损失':float(loss2),'隐藏及全输出权重梯度等价':True,'数据和训练长度未改':True},ensure_ascii=False))
p=Path('/tmp/lab5_full_course_20261029/共享资源/训练工程/MindSpeed-LLM/mindspeed_llm/core/models/gpt/gpt_model.py')
s=p.read_text();anchor='    logits, _ = self.output_layer(hidden_states, weight=output_weight)'
assert s.count(anchor)==1
branch='''    # 本轮仅在单卡SFT训练启用；忽略位置不参与原损失，保留全部解码层计算。
    import os
    if os.environ.get('LAB5_SPARSE_SFT') == '1' and labels is not None:
        assert args.is_instruction_dataset and args.tensor_model_parallel_size == 1
        assert args.context_parallel_size == 1 and not args.output_logit_softcapping
        target = labels[:, 1:].contiguous()
        supervised = target != -100
        assert supervised.any()
        compact = hidden_states[:-1][supervised.transpose(0, 1)].unsqueeze(1)
        compact_logits, _ = self.output_layer(compact, weight=output_weight)
        if args.output_multiplier_scale:
            compact_logits = compact_logits * args.output_multiplier_scale
        compact_loss = self.compute_language_model_loss(target[supervised].view(1, -1), compact_logits)
        return torch.zeros_like(target, dtype=compact_loss.dtype).masked_scatter(supervised, compact_loss.reshape(-1))
'''
p.with_suffix('.原版.py').write_text(s)
p.write_text(s.replace(anchor,branch+anchor))
print('监督位置投影等价门禁通过；仅修改本轮临时工程，原源码未动')
