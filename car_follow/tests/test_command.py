"""The demo's sentence check (src/car_follow/command.py): the trial sentences pass unchanged, small surface variants
are normalised to them, and other expressions are refused."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.car_follow import command  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class TestCommand(unittest.TestCase):
    def test_open_trial_sentences_pass_unchanged(self):
        n = 0
        for name in ("failure_trials_dev.json", "failure_trials_dev_extra.json", "failure_trials_aux.json"):
            path = ROOT / "configs" / name
            if not path.exists():
                continue
            for t in json.loads(path.read_text(encoding="utf-8"))["trials"]:
                for lang in ("en", "ko"):
                    c = command.parse(t["sentence"][lang])
                    self.assertEqual(c.sentence, t["sentence"][lang])
                    self.assertEqual(c.language, lang)
                    self.assertEqual(c.expression, t["sentence"]["expression"])
                n += 1
        self.assertGreater(n, 60)

    def test_variants_are_normalised(self):
        self.assertEqual(command.parse("Follow the GREY sedan farthest ahead.").sentence,
                         "follow the gray sedan furthest ahead")
        self.assertEqual(command.parse("please follow the white SUV in the right lane").sentence,
                         "follow the white SUV in the right lane")
        self.assertEqual(command.parse("오른쪽 차선의 하얀색 SUV를 따라가 줘").sentence, "오른쪽 차선의 흰색 SUV를 따라가")
        self.assertEqual(command.parse("가장 앞에 있는 검은색 세단 따라가세요.").sentence, "가장 앞에 있는 검은색 세단을 따라가")
        self.assertEqual(command.parse("왼쪽에서 두 번째 차선의 파란색 승합차를 따라가").type, "van")

    def test_refused(self):
        for s in ("follow the car", "follow the white truck in the right lane", "follow the pink SUV furthest back",
                  "follow the white SUV next to the bus", "흰색 SUV를 따라가", "트럭을 따라가",
                  "가장 큰 흰색 SUV를 따라가", "follow the white SUV in the fifth lane", ""):
            with self.assertRaises(command.Refused, msg=s):
                command.parse(s)


if __name__ == "__main__":
    unittest.main()
