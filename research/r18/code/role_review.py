"""判断多轮对话是否仍在核对同一事件的人员分工。证据的效力交给模型。"""
import re

ROLES = tuple(re.compile(p) for p in (
    r"写|作者|创作|执笔|撰|作词|原稿|署名|起草|主笔",
    r"念|读|诵|出声|开口|播音|播报|广播",
    r"听|收音|听众",
))
QUESTION = re.compile(r"谁|哪[一几位个人项]|分工|三[个件项人份]|分别|怎么|如何|能定|说清|介绍|交代|辨清|请|帮我")
RECHECK = re.compile(r"三项|分工|重说|重讲|重列|重填|重写一遍|之前那|原来的|再[说讲列算填记捋对]|过一遍|这[场篇次份段遍]|这条|那[天次场]|按|核[实对]|补|更正|证[据实]|认错|现在|重新|还是|再确认|捋捋|撤[下销回]|[登记]录|台账|抄|名[册单]|文件|照片|录像|声轨|手稿|那[么呢]|呢[？?]?$")
SWITCH = re.compile(r"换个话题|聊点别的|先不[谈聊说管]|不[再用]管|别再|先放[一放下]|算了[，,]|先[听陪]我|陪我[聊说]|我[只就]想[说聊]|先说说我|我想和你聊|抱抱|我爱你|我心里|有点[慌累委屈难过紧张]|晚安|拜拜|讲个故事|给我讲[一个个]故事")
REVIEW_ASK = re.compile(r"写[、，,和的念读听]{1,7}听|三[项人]|分工|谁.{0,8}(?:写|读|念|听)|(?:写|念|读|听).{0,5}谁")

def role_review_requested(history):
    if len(history) < 3 or history[-2].get("role") != "assistant":
        return False
    latest = history[-1]["content"]
    if SWITCH.search(latest) or not (RECHECK.search(latest) or REVIEW_ASK.search(latest) or sum(bool(p.search(latest)) for p in ROLES) >= 2):
        return False
    for turn in reversed(history[:-1]):
        if turn["role"] != "user":
            continue
        content = turn["content"]
        if SWITCH.search(content):
            return False
        if sum(bool(p.search(content)) for p in ROLES) >= 2 and QUESTION.search(content):
            return True
        if not (RECHECK.search(content) or REVIEW_ASK.search(content)):
            break
    return False
