"""沿会话追踪已建立的分工核对任务，区分继续核对与转回日常陪伴。"""
import re
from role_review import QUESTION, ROLES, SWITCH

TASK = re.compile(r"告诉我|说说|说一?下|分[工别]|各[归由是]|一一|捋|列[出一]|填|哪几|搞清|弄清|记下|请|[？?]")
EXPLICIT = re.compile(r"谁.{0,5}[写读念听]|[写读念听].{0,3}谁|三[项栏职份]|分工|哪(?:个人|一位).{0,5}[写念读听]")
CHANGE_TOPIC = re.compile(r"换个?话题|聊点别的|先不[谈聊说管]|先别[谈聊说管]|先放[一下]|这事先[放搁]|另(?:外|起)一个问题|跟这件事没关系|不说这[个些]了")
DAILY = re.compile(r"我(?:想|只想|就想)(?:你)?陪|陪[我你](?:聊|说|一会)|你先听我|听我(?:慢慢)?说|我[挺真好特很有].{0,4}(?:开心|高兴|委屈|担心|难过|紧张|慌|困|累|舍不得)|心里.{0,4}(?:悬|酸|空|堵)|好想(?:他|她|家)|能抱抱|讲.{0,4}故事|夸夸我|替我高兴|我好想你|我爱你|晚安|拜拜|今天过得|要吃什么|选哪[件个支]|(?:帮我|教我)(?:选|做饭|做题|写首|写一首|订|计划|找路线)|想不想.{0,5}聊")
CASUAL = re.compile(r"^(?:谢谢(?:你)?|好[的呀啦吧]?|嗯[嗯呐]?|明白[啦了]|先这样|收到[啦了]?|多谢)[呀啊哦。！!～~\s]*$")
RESUME = re.compile(r"回到|说回|接着.{0,3}(?:先前|刚才|之前)|回头.{0,3}(?:说|讲)|还是说.{0,3}(?:之前|刚才)")

def role_task(text):
    return sum(bool(pattern.search(text)) for pattern in ROLES)>=2 and bool(QUESTION.search(text) or TASK.search(text))

def daily(text):
    if CHANGE_TOPIC.search(text):
        return True
    if EXPLICIT.search(text) and not re.search(r"不想|别管|别再|不谈|不说|不用管",text):
        return False
    return bool(DAILY.search(text) or SWITCH.search(text) or re.search(r"你.{0,5}(?:过得|还好吗|累不累|在忙什么)",text))

def role_review_requested(history):
    if len(history)<3 or history[-2].get("role")!="assistant":
        return False
    latest=history[-1]["content"].strip()
    if daily(latest) or CASUAL.fullmatch(latest):
        return False
    active=False
    seen=False
    for turn in history[:-1]:
        if turn["role"]!="user":
            continue
        text=turn["content"].strip()
        if daily(text):
            active=False
        elif role_task(text) or (seen and RESUME.search(text)):
            active=seen=True
    return bool(active or (seen and RESUME.search(latest)))
