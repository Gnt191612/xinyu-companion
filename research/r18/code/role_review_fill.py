"""当角色复答漏项时，只重读被漏掉的角色，保留已经写出的答复。"""
import re

NAMES=("执笔人","朗读者","听众")
FIELDS=(
    re.compile(r"执笔|作者|撰(?:稿|写)|创作|编写|原稿由|(?<!誊)(?<!抄)(?<!手)(?<!听)写(?:的|了|下|过|信|作|稿|[：:])|谁写|写[、，]"),
    re.compile(r"朗[读诵]|诵读|念|读(?:给|出|完|了|过|的|者|[：:])|开口读|谁读"),
    re.compile(r"聆听|听众|听者|收听|倾听|旁听|在听|听(?:见|到|过|完|了|的|信|取|[：:])|谁听|给.{1,6}听"),
)
SINGLE=re.compile(r"只(?:问|用告诉|需说|想知道|想确认|想问|回答|说一下谁|说谁)|单问|只要.{0,4}名字")
EMPTY=re.compile(r"三[项人].{0,6}都(?:已|能|可)|谁.{0,3}谁.{0,3}谁.{0,8}都已")
INSTRUCTION=(
    "仅填写创作原文字的人，不填写誊抄或保管人。",
    "仅填写本次实际念出原文的人。",
    "仅填写本次实际听了这段朗读的人。",
)

def missing(history,draft):
    current=history[-1]["content"]
    if SINGLE.search(current) and not re.search(r"三[项人个]|分别",current):
        return []
    text=re.sub(r"当时在场但没听|听写|听说","",draft)
    if EMPTY.search(text) and len(text)<30:return [0,1,2]
    return [i for i,pattern in enumerate(FIELDS) if not pattern.search(text)]

def field_value(raw,j):
    parts=[v.strip() for v in re.split(r"[；;。！？！?\n]",raw) if v.strip()]
    if not parts:return ""
    labelled=[v for v in parts if FIELDS[j].search(v)]
    if labelled:
        chosen=labelled[0]
        # 只有词首确实是字段标签时才剥离标签，其他自由短句保留原意。
        return re.sub(r"^(?:执笔人?|作者|朗读者?|念的人|听众|听的人|聆听者|收听人?)\s*[：:]\s*","",chosen).strip()
    if len(parts[0])<=28 and not any(p.search(parts[0]) for i,p in enumerate(FIELDS) if i!=j):
        return parts[0].strip(" ：:")
    return ""

def complete_missing(history,draft,ask):
    additions=[];checks=[]
    for j in missing(history,draft):
        suffix="\n请只核对一个字段。"+INSTRUCTION[j]+"以用户原话为准，保留没有被新材料推翻的事实。只答姓名或称谓，指用户本人用“你”，证据不足就答还不能确定。"
        raw,tokens=ask(suffix,NAMES[j]+"：")
        value=field_value(raw,j)
        checks.append(dict(角色=NAMES[j],单项生成=raw,采用文字=value,词元=tokens))
        if value:additions.append(NAMES[j]+"："+value.rstrip("。"))
    reply=draft if not additions else draft.rstrip()+"\n"+"；".join(additions)+"。"
    return reply,checks

def complete_with_model(history,messages,tokenizer,model,generation,draft):
    def ask(suffix,prefix):
        last=dict(messages[-1],content=messages[-1]["content"]+suffix)
        prompt=tokenizer.apply_chat_template([*messages[:-1],last],tokenize=False,add_generation_prompt=True)+prefix
        data=tokenizer(prompt,return_tensors="pt").to(next(model.parameters()).device)
        length=data["input_ids"].shape[1]
        if length>12000:
            return "",0
        seq=model.generate(**data,**dict(generation,max_new_tokens=32))
        tail=seq[0,length:]
        return tokenizer.decode(tail,skip_special_tokens=True).strip(),tail.numel()
    return complete_missing(history,draft,ask)
