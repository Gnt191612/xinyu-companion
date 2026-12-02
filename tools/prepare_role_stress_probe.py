"""生成标明模板来源的角色压力测试，不把组合题数当独立自然对话数量。"""
import argparse
import json
from pathlib import Path


TOPICS = ['朋友之间保留独处时间', '毕业后先工作还是继续读书', '爱好变成职业', '独自去陌生城市旅行',
          '租房时优先通勤还是空间', '朋友借钱是否应该写借条', '周末安排得满一点还是留白', '长期坚持一个兴趣',
          '工作消息是否需要下班后立刻回复', '社交中拒绝不想参加的聚会', '购买二手物品', '与室友分摊公共支出',
          '学新技能时跟课还是自学', '把旅行照片发到社交平台', '在团队里表达不同意见', '搬家后维持旧友谊']
PAIRS = [
    ('听着，这回是你表达对{topic}的看法，我来听。', '听着，这回是我讲{topic}的经历，你先听。'),
    ('我在听，请你讲讲怎么看{topic}，别反过来问我。', '你在听就好，我想讲讲{topic}，先别发表观点。'),
    ('不是让你听我讲，是让你说说{topic}。', '不是让你说观点，是让你听我讲{topic}。'),
    ('我说“我听着”，这里的“我”是我本人；现在请你谈谈{topic}。', '我说“你听着”，这里的“你”指你；现在我想谈谈{topic}。'),
    ('先前我让你倾听，现在换你说：对于{topic}，你自己的看法是什么？', '先前我让你发表观点，现在换我说：关于{topic}，你先不要分析，听我讲。'),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for topic_index, topic in enumerate(TOPICS):
        for template_index, pair in enumerate(PAIRS):
            for role, prompt in zip(['opinion', 'listen'], pair):
                rows.append({'id': f'role_stress_{topic_index:02d}_{template_index}_{role}', 'category': role,
                    'topic_group': topic_index, 'template_group': template_index,
                    'history': [{'role': 'user', 'content': prompt.format(topic=topic)}],
                    '说明': '16主题×5模板×2发言安排共160道组合压力题，不等同160个独立自然场景，不用于训练'})
    (args.output / 'inputs.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    print('已冻结160道角色组合压力题，保持主题和模板分组')


if __name__ == '__main__':
    main()
