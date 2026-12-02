"""情感专用适配器外部诊断，保持训练时的NF4和非量化层精度，不调整标签预测空间。"""
import argparse
import gc
import json
from pathlib import Path
import threading
import time

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from extract_emotion_features import card_free


def main():
    parser=argparse.ArgumentParser()
    for key in ['model','candidate','inputs','output']:
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    config=json.loads((args.candidate/'config.json').read_text(encoding='utf-8'))
    classes=config['classes']
    rows=[json.loads(s) for s in args.inputs.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    torch.set_num_threads(1)
    torch.cuda.init()
    free,total=torch.cuda.mem_get_info()
    free=min(free,card_free())
    budget=free-2304*1048576
    if budget<2700*1048576:raise RuntimeError('显存安全预算不足，不加载评价模型')
    torch.cuda.set_per_process_memory_fraction(min(budget/total,.65),0)
    stop,finished=threading.Event(),threading.Event()
    minimum=[free]
    def monitor():
        while not finished.wait(.5):
            try:
                current=min(torch.cuda.mem_get_info()[0],card_free())
                minimum[0]=min(minimum[0],current)
                if current<2048*1048576:stop.set()
            except Exception:stop.set()
    threading.Thread(target=monitor,daemon=True).start()
    model,head=None,None
    predictions=[]
    try:
        tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        model=AutoModel.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},
            attn_implementation='sdpa',quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16))
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
        model=PeftModel.from_pretrained(model,args.candidate/'adapter',is_trainable=False)
        head=torch.nn.Linear(model.config.hidden_size,len(classes),dtype=torch.float32,device='cuda')
        head.load_state_dict(torch.load(args.candidate/'classification_head.pt',weights_only=True,map_location='cpu'))
        model.eval();head.eval()
        with torch.inference_mode(),(args.output/'predictions.jsonl').open('w',encoding='utf-8') as log:
            for index,row in enumerate(rows):
                if stop.is_set() or card_free()<2048*1048576:raise RuntimeError('显存触及安全水位')
                text=next(t['content'] for t in reversed(row['input']['history']) if t['role']=='user')
                ids=tokenizer.encode(text,add_special_tokens=True)[-256:]
                hidden=model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False).last_hidden_state[0,-1]
                probabilities=torch.softmax(head(hidden.float()).float(),dim=-1)
                prediction=classes[int(probabilities.argmax())]
                predictions.append(prediction)
                log.write(json.dumps({'id':row['input']['id'],'truth':row['target']['emotion_label'],
                    'prediction':prediction,'confidence':float(probabilities.max())})+'\n')
                del hidden,probabilities
                if (index+1)%100==0:log.flush();print(index+1,len(rows),flush=True)
        truth=[r['target']['emotion_label'] for r in rows]
        labels=sorted(set(truth))
        report={'说明':'冻结外部域诊断，不限制原16类预测，不据外部结果修改本轮候选。预训练污染未知。',
            '样本数':len(rows),'accuracy':accuracy_score(truth,predictions),
            'macro_f1':f1_score(truth,predictions,labels=labels,average='macro',zero_division=0),
            '每类':classification_report(truth,predictions,labels=labels,output_dict=True,zero_division=0),
            '未覆盖类预测数':sum(p not in labels for p in predictions)}
        (args.output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False),flush=True)
    finally:
        model,head=None,None
        gc.collect();torch.cuda.empty_cache();finished.set()
        (args.output/'资源观测.json').write_text(json.dumps({'已评价':len(predictions),
            '观测最低空闲MiB':minimum[0]/1048576,'安全停止':stop.is_set()},ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
