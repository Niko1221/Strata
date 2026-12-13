"""Independent checks of the frozen targets and the 3-way schedule."""
import datetime as dt
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import unittest

from assessment.moe_eval import ARMS, plan
from make_plan import make_spec


class PlanTests(unittest.TestCase):
    def test_assignment(self):
        hashes = {k: str(i + 1) * 64 for i, k in enumerate(ARMS)}
        weights = {"trunk": "a" * 64, "ple": "b" * 64}
        spec = make_spec(hashes, weights, "fixture", "test only")
        spec["synthetic"] = True
        result = plan(spec)
        self.assertEqual(plan(spec), result)
        self.assertEqual(len(result["trials"]), 54)
        self.assertEqual(len({item["cluster"] for item in spec["tasks"]}), 18)
        for arm in ARMS:
            for slot in range(3):
                self.assertEqual(sum(t["arm"] == arm for t in result["trials"][slot::3]), 6)
        for lang in ("ja", "zh", "en"):
            self.assertEqual(sum(t["language"] == lang for t in spec["tasks"]), 6)
        with self.assertRaises(ValueError):
            make_spec(dict.fromkeys(ARMS, "f" * 64), weights, "fixture", "test only")
        with self.assertRaises(ValueError):
            make_spec(hashes, dict.fromkeys(weights, "f" * 64), "fixture", "test only")

    def test_answers(self):
        tasks = json.loads(Path(__file__).with_name("tasks.json").read_bytes())
        colors = dict(zip("青緑白青赤白", [426, 835, 259, 748, 183, 101]))
        intervals = [(0, 3), (2, 6), (4, 5), (5, 8), (7, 9)]
        minimum = next(k for k in range(10)
                       if any(all(any(a <= i <= b for i in r) for a, b in intervals)
                              for r in combinations(range(10), k)))
        stack = []
        for op in (4, 9, None, 3, 6, None, None):
            if op is None:
                stack.pop()
            else:
                stack.append(op)
        ferry = dt.datetime(2020, 1, 1, 8, 35) + dt.timedelta(minutes=108 + 12)
        self.assertEqual([t["expected"] for t in tasks], [
            f"答えは{8996 + 2175 - 236}です。",
            f"The LCM is {math.lcm(18, 30, 42)}.",
            f"余数是{pow(7, 23, 13)}。",
            "月火水木金土日"[(1 + 100) % 7] + "曜日です。",
            json.dumps(list(dict.fromkeys("babca")), separators=(",", ":")),
            f"概率为{Fraction(math.comb(3, 2), math.comb(5, 2))}。",
            f"到着は{ferry.hour:02d}時{ferry.minute:02d}分です。",
            f"Top: {stack[-1]}", "花红柳绿，春风又至。",
            f"青は{colors['青']}、白は{colors['白']}。", "It is not up.", f"终点是({1-5},{2+3-2})。",
            f"最少{minimum}個です。", f"Sum = {sum(range(3,31,3)) - sum(range(15,31,15))}",
            f"面积为{12 * 9 - 4 * 2 * 2}平方厘米。", "問題の解決に現在の結果を使用しました。",
            f"Median = {statistics.median([17, 8, 9, -1, 4, 20]):.1f}",
            "第208面是" + "红黄蓝绿白"[(208 - 1) % 5] + "色。",
        ])
