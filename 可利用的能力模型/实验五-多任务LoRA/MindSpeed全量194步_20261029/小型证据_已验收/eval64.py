"""固定独立验证前64题，保留全部无效输出；不据此再次选择本轮参数。"""
import hashlib,json,os,sys,time
from pathlib import Path
import torch,torch_npu
from transformers import AutoModelForCausalLM,AutoTokenizer
r=Path('/home/ma-user/work/lab5_full_20261029')
source=Path('/tmp/lab5_full_course_20261029/实验五/准备/正式IMDB划分/validation.jsonl')
rows=[json.loads(x) for x in source.read_text().splitlines()][:64]
assert len(rows)==64 and len({str(x['sample_id']) for x in rows})==64
labels=['正向','负向']; results={}
for tag,path in [('全量训练后','/tmp/lab5_full_export_20261029/mg2hf')]:
    out=r/f'独立验证64题_{tag}'
    out.mkdir()
    tokenizer=AutoTokenizer.from_pretrained(path,trust_remote_code=True)
    model=AutoModelForCausalLM.from_pretrained(path,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='eager').to('npu').eval()
    sys.modules[type(model).__module__].NPU_ATTN_INFR=False
    correct=valid=0;start=time.time()
    with (out/'原始预测.jsonl').open('x') as f:
        for row in rows:
            prompt=row['data'][0]['content']
            ids=tokenizer.apply_chat_template([{'role':'system','content':''},{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True)
            assert len(ids)<=4096,'独立验证输入过长，保留现场而不静默改变协议'
            x=torch.tensor([ids],device='npu')
            with torch.inference_mode():y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=16,do_sample=False,pad_token_id=tokenizer.eos_token_id,logits_to_keep=1)
            new=y[0][len(ids):].tolist();answer=tokenizer.decode(new,skip_special_tokens=True).strip()
            ended=bool(new and new[-1]==tokenizer.eos_token_id)
            ok=answer in labels and ended
            gold=row['data'][-1]['content'];valid+=int(ok);correct+=int(ok and answer==gold)
            record={'sample_id':row['sample_id'],'prompt':prompt,'gold':gold,'prediction':answer,'raw_output':tokenizer.decode(new,skip_special_tokens=False),'valid':ok,'截断':not ended}
            f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush()
            print(tag,valid,correct,flush=True)
    result={'样本数':64,'正确':correct,'合法':valid,'准确率':correct/64,'无效截断计错':True,'数据SHA256':hashlib.sha256(source.read_bytes()).hexdigest(),'输入上限':4096,'新增上限':16,'耗时秒':time.time()-start,'用途':'固定配置独立验证，不是最终测试或全部作业验收'}
    (out/'指标.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));results[tag]=result
    del model;torch.npu.empty_cache()
(r/'独立验证对照.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
