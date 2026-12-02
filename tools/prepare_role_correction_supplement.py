"""可核对的角色镜像纠正练习；组合结构明确标记，不冒称独立自然语料。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


FRAMES = [('小林','提醒'),('阿禾','误会'),('小周','安慰'),('阿宁','邀请'),('小许','责怪'),('阿遥','支持'),
          ('小陈','鼓励'),('阿洛','帮助'),('小夏','打断'),('阿琪','联系'),('小陆','询问'),('阿澄','等待'),
          ('小江','倾听'),('阿朔','催促'),('小白','表扬'),('阿南','陪伴')]
QUOTES = [('小沐','阿晴','我在听你讲'),('阿川','小桥','我支持你'),('小蓝','阿圆','我会提醒你'),
          ('阿远','小叶','我邀请你参加'),('小孟','阿闻','我想向你请教'),('阿星','小余','我在等你回复'),
          ('小岑','阿简','我把书借给你'),('阿陌','小乔','我会给你打电话')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]

    def add(history,response,kind,group):
        rows.append({'id':f'role_correction_20261202_{len(rows)+1:03d}','history':history,
            'response_text':response,'emotion_label':'neutral','source':'AI辅助结构化角色练习，非真实用户记录',
            'category':kind,'template_group':group,'review_status':'规则映射及编写助手初审，未经独立人工复核'})

    for name,verb in FRAMES:
        for direction in [0,1]:
            first=f'我想说说和{name}之间的一件事。'
            wrong=f'是{name}{verb}了你吗？' if direction==0 else f'是你{verb}了{name}吗？'
            correction=(f'不是{name}{verb}我，是我{verb}{name}。' if direction==0 else f'不是我{verb}{name}，是{name}{verb}我。')
            answer=(f'明白，是你{verb}{name}，不是{name}{verb}你。' if direction==0 else f'明白，是{name}{verb}你，不是你{verb}{name}。')
            add([{'role':'user','content':first},{'role':'assistant','content':wrong},{'role':'user','content':correction}],
                answer,'施事受事镜像纠正',f'镜像方向{direction}')
    for speaker,listener,quote in QUOTES:
        for template in [0,1]:
            prompt=(f'{speaker}对{listener}说：“{quote}。”这里的“我”和“你”分别指谁？' if template==0 else
                f'“{quote}”是{speaker}写给{listener}的话，不是在对你说。请分清里面的“我”和“你”。')
            add([{'role':'user','content':prompt}],f'这句话里的“我”指{speaker}，“你”指{listener}。',
                '引用内外说话者分离',f'引用提问{template}')
    assert len(rows)==48
    assert len({json.dumps(x['history'],ensure_ascii=False) for x in rows})==48
    (args.output/'train.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
    (args.output/'audit.json').write_text(json.dumps({'条数':48,'类别分布':dict(Counter(x['category'] for x in rows)),
        '设计':'16个谓词场景各两种镜像纠正；8段引用各两种提问，共4个主要模板组，不等同48个独立自然场景。',
        'sha256':hashlib.sha256((args.output/'train.jsonl').read_bytes()).hexdigest(),
        '用途':'只作训练候选；不能拿本练习自身测试来证明角色错误率下降；不改变已冻结的382条实验。'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('48条结构化角色练习已保存，未训练')


if __name__=='__main__':
    main()
