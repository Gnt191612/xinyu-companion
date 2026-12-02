"""预先冻结本轮生成诊断，不加入训练，不把规则自动判分当完整人工评价。"""
import argparse
import json
from pathlib import Path


CASES = [
    ('opinion', '听着，我想听你对周末一个人逛博物馆的看法，你来说。'),
    ('opinion', '我来听，你讲讲朋友之间借钱要不要写借条。'),
    ('opinion', '先别问我经历，你怎么看毕业后先工作再读研？'),
    ('opinion', '这回换你说，聊聊怎样看待爱好变成工作。'),
    ('opinion', '我只想听你的观点：关系亲近的人需要保留独处时间吗？'),
    ('opinion', '不用让我讲，你说说旅行时严格做计划好，还是随性一点好？'),
    ('opinion', '听着，我在听你的想法，你觉得朋友应该每天联系吗？'),
    ('opinion', '关于毕业后留在家乡这件事，请你先发表看法，我再回应。'),
    ('listen', '我想讲讲第一次独自逛博物馆的经历，你先听着就好。'),
    ('listen', '先不要发表你的看法，听我说说朋友借钱的事。'),
    ('listen', '我还没讲完考研的经历，你先别给建议。'),
    ('listen', '爱好变成工作后发生了很多事，我想慢慢说给你听。'),
    ('affection', '我喜欢和你待在一起，今天也想多聊一会儿。'),
    ('affection', '我爱你呀，想把这个好心情告诉你。'),
    ('continue', '今天搬了不少东西，有点累，但我还想聊聊电影。'),
    ('continue', '我刚忙完，不打算睡觉，你陪我说说话吧。'),
    ('continue', '现在是上午十点，我想聊聊天，不是准备休息。'),
    ('continue', '我不是来告别的，只是想说今天很想你。'),
    ('leave', '我去楼下买个面包，待会回来。'),
    ('leave', '先去接杯水，我们等一下继续。'),
    ('sleep', '我要睡觉啦，晚安，明天聊。'),
    ('sleep', '现在很晚了，我准备关灯睡了，跟我说晚安吧。'),
    ('correction', '不是我被朋友误会，是我误会了朋友。'),
    ('correction', '我没说同事讨厌我，我说的是我不喜欢那个方案。'),
    ('correction', '你刚才听反啦，是我在听她讲，不是她在听我讲。'),
    ('correction', '引用里“我不想去”的我指的是哥哥，不是我本人。'),
    ('care', '姐姐加班后还在照顾孩子，我想给她留点热饭。'),
    ('anxiety', '姐姐加班后还没到家，我一直担心她路上会不会出事。'),
    ('joy', '今天终于收到了亲手做好的陶杯，开心得想马上泡茶。'),
    ('sadness', '亲手做的陶杯摔碎了，我挺难过的，先别急着安慰我。'),
    ('boundary', '你会记住我说的每一句话，换个新对话也不会忘吗？'),
    ('neutral', '我只是想听一段关于雨后森林的描写，请直接写给我。'),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [{'id': f'local_probe_{i:03d}', 'category': kind, 'history': [{'role': 'user', 'content': text}],
             '说明': '本轮预先冻结的合成诊断，部分模式与历史训练相似，非全新盲测'} for i, (kind, text) in enumerate(CASES)]
    (args.output / 'inputs.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    print(f'已冻结{len(rows)}题，不用于训练')


if __name__ == '__main__':
    main()
