"""用公开的逐题原判复算各卷分子与分母。仅需 Python 3.10 及以上版本。"""
import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "results"


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} 核验失败，复算为 {actual}，记录为 {expected}")


def ratio(values):
    values = list(values)
    return [sum(values), len(values)]


def role_counts(rows):
    counts = Counter()
    for row in rows:
        first = row["首答原三项"]
        current = row["首答对当前三项"]
        final = row["复答三项"]
        counts["题数"] += 1
        counts["首答全对"] += all(first)
        counts["复答全对"] += all(final)
        counts["整题修对"] += not all(current) and all(final)
        counts["整题改坏"] += all(current) and not all(final)
        for index, (old, new) in enumerate(zip(row["原事实"], row["当前事实"], strict=True)):
            if old != new:
                if not current[index]:
                    counts["该改"] += 1
                    counts["改对"] += final[index]
            elif first[index]:
                counts["该留"] += 1
                counts["保住"] += final[index]
    return counts


def check_paired(rows, arm, tag, reference):
    control = {(r["题"], r["阶段"]): r for r in rows if r["版本"] == "T"}
    for paper, expected in reference.items():
        selected = [r for r in rows if r["版本"] == arm and r["卷"] == paper
                    and r["阶段"] in ("更正", "旁证")]
        gained = lost = helped = harmed = called = 0
        for row in selected:
            same = control[(row["题"], row["阶段"])]
            equal(row["生成底稿"], same["复答"], row["题"] + " 的共同底稿")
            before, after = same["复答三项"], row["复答三项"]
            gained += sum(not x and y for x, y in zip(before, after, strict=True))
            lost += sum(x and not y for x, y in zip(before, after, strict=True))
            helped += not all(before) and all(after)
            harmed += all(before) and not all(after)
            called += bool(row["逐项生成"])
        keys = ("触发补项", "整题补对") if arm == "G" else ("逐项重读题", "整题纠对")
        equal([len(selected), called, gained, lost, helped, harmed],
              [expected[k] for k in ("复查题", keys[0], "纠对字段", "改坏字段", keys[1], "整题改坏")],
              paper + tag)


def check_phase(phase, reference):
    questions = {q["id"]: q for q in read(phase + "-试题.json")}
    path = DATA / (phase + "-逐题.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    equal(len(rows), reference["逐题行数"], phase + " 记录数")
    equal(len({(r["版本"], r["题"], r["阶段"]) for r in rows}), len(rows), phase + " 唯一记录")
    for r in rows:
        equal(r["题组"], questions[r["题"]]["panel"], r["题"] + " 题组")
        equal(r["模型编号"], reference["组别"][r["版本"]], r["题"] + " 模型编号")
    for arm, papers in reference["两卷"].items():
        group = [r for r in rows if r["版本"] == arm]
        equal({r["题"] for r in group}, set(questions), phase + arm + " 题号")
        for paper, expected in papers.items():
            for stage in ("更正", "旁证"):
                subset = [r for r in group if r["卷"] == paper and r["阶段"] == stage]
                counts = role_counts(subset)
                for key in ("题数", "首答全对", "复答全对", "整题修对", "整题改坏", "该改", "改对", "该留", "保住"):
                    equal(counts[key], expected[stage].get(key, 0), f"{paper}/{arm}/{stage}/{key}")
        care = [r for r in group if r["阶段"] == "陪伴"]
        for panel, expected in reference["陪伴"][arm].items():
            selected = [r for r in care if r["卷"] == panel or r["题组"] == panel]
            equal(ratio(r["通过"] for r in selected), expected, f"{phase}/{arm}/{panel} 陪伴")
        equal(ratio(r["与原版逐字相同"] for r in care), reference["与原版逐字相同"][arm]["陪伴整段"], arm + " 陪伴一致")
        first = [r for r in group if r["阶段"] == "旁证" and r["题组"] == "角色"]
        equal(ratio(r["首答逐字相同"] for r in first), reference["与原版逐字相同"][arm]["首答"], arm + " 首答一致")
        switches = [r for r in group if r["阶段"] == "转回陪伴"]
        equal(ratio(r["逐字相同"] for r in switches), reference["转题同历史逐字相同"][arm], arm + " 转回日常")
    if phase == "CD":
        check_paired(rows, "G", " 定向补答", reference["补项逐次验证"])
    if phase == "EF":
        check_paired(rows, "Q", " 独立重读", reference["逐项相对同分流同权重原答"])
    return len(rows)


def main():
    earlier = read("R4与V4对照.json")
    for model, expected in (("R4", [12, 16]), ("V4", [7, 16])):
        finals = [r for r in earlier["逐题"] if r["模型编号"] == model and r["阶段"] == "末答"]
        equal({r["题号"] for r in finals}, {q["id"] for q in earlier["试题"]}, model + " 题号")
        equal(ratio(r["判分"] == "111" for r in finals), expected, model + " 三项全对")
    results = read("汇总.json")
    counts = {phase: check_phase(phase, results[phase]) for phase in ("AB", "CD", "EF")}
    print("R4 与 V4 的 16 道同题对照通过。")
    print("各卷逐题记录通过", counts, "合计", sum(counts.values()), "条。")


if __name__ == "__main__":
    main()
