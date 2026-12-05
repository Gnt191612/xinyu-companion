"""仅根据用户提供的材料逐项复核，日常发言留给原版。"""
import re

import joblib
from role_review import QUESTION, ROLES, SWITCH
from role_review_context import CASUAL, CHANGE_TOPIC, RESUME
from role_review_fill import NAMES, INSTRUCTION, SINGLE, field_value


def roster(text):
    count=sum(bool(p.search(text)) for p in ROLES)
    return count==3 or (count==2 and bool(QUESTION.search(text)))


class EvidenceReviewer:
    def __init__(self,path):
        self.classifier=joblib.load(path)

    def daily(self,text):
        if CHANGE_TOPIC.search(text) or CASUAL.fullmatch(text):
            return True
        if roster(text):
            return False
        return bool(SWITCH.search(text)) or self.classifier.decision_function([text])[0]<-0.25

    def requested(self,history):
        if len(history)<3 or history[-2]["role"]!="assistant":
            return False
        active=False
        seen=False
        for turn in history[:-1]:
            if turn["role"]!="user":continue
            text=turn["content"]
            if roster(text) and not CHANGE_TOPIC.search(text):
                active=seen=True
            elif seen and RESUME.search(text):
                active=True
            elif self.daily(text):
                active=False
        latest=history[-1]["content"].strip()
        return bool((active or (seen and RESUME.search(latest))) and not self.daily(latest))

    def answer(self,history,messages,tokenizer,model,generation,draft):
        latest=history[-1]["content"]
        if SINGLE.search(latest) and not re.search(r"三[项人个]|分别",latest):
            return draft,[]
        statements=[t["content"] for t in history if t["role"]=="user"]
        material="\n".join(f"第{i}条用户原话：{s}" for i,s in enumerate(statements,1))
        system="你是心语，帮对面这位用户核实同一事件。只把用户提供的材料作为证据。保留仍然成立的旧事实，以可靠的更正更新相应角色。"
        results=[]
        for j,role in enumerate(NAMES):
            question=(material+"\n只回答下面这一项。"+INSTRUCTION[j]+"请给出最后能证实的姓名，若有两个人就都写上。"
                      "如果材料不能确认，就写“还不能确定”。如果是与心语对话的用户本人，写“你”。答案仅填此项。")
            prompt=tokenizer.apply_chat_template([{"role":"system","content":system},{"role":"user","content":question}],
                                                  tokenize=False,add_generation_prompt=True)+role+"："
            inputs=tokenizer(prompt,return_tensors="pt").to(next(model.parameters()).device)
            length=inputs["input_ids"].shape[1]
            if length>12000:return draft,results
            tail=model.generate(**inputs,**dict(generation,max_new_tokens=32))[0,length:]
            raw=tokenizer.decode(tail,skip_special_tokens=True).strip()
            value=field_value(raw,j)
            results.append(dict(角色=role,单项生成=raw,采用文字=value,词元=tail.numel()))
        if not all(r["采用文字"] for r in results):
            return draft,results
        return "；".join(r["角色"]+"："+r["采用文字"] for r in results)+"。",results
