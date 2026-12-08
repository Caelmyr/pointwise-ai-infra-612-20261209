import json
import subprocess
import sys
import unittest
from pathlib import Path


APP = Path(__file__).resolve().parents[1]


def run_replay(*names):
    result = subprocess.check_output(
        [sys.executable, "-B", str(APP / "replay.py"),
         *[str(APP / "fixtures" / name) for name in names]],
        text=True,
    )
    return [json.loads(line) for line in result.splitlines() if line.strip()]


class ShiftReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = run_replay("shift.json")[0]
        cls.rounds = cls.record["rounds"]
        cls.inference = cls.record["inference"]

    def test_first_round_falls_back_to_gear_four_and_commits_step_one(self):
        first = self.rounds[0]
        self.assertEqual(first["status"], "accepted")
        self.assertEqual(first["attempts"], [[8, "overflow"], [4, "accepted"]])
        self.assertEqual((first["step"], first["scale"], first["streak"]), (1, 4, 1))
        self.assertEqual(first["model"], {
            "gain": 12, "bias": 10,
            "velocity_gain": -12, "velocity_bias": -10})
        self.assertEqual(self.inference[0], {
            "id": "site", "status": "scored", "round": 0, "step": 1,
            "scores": [10, 22]})

    def test_second_nonempty_round_drops_to_gear_one_and_keeps_version(self):
        failed = self.rounds[1]
        self.assertEqual(failed["status"], "overflow")
        self.assertEqual(failed["attempts"],
                         [[4, "overflow"], [2, "overflow"], [1, "overflow"]])
        self.assertEqual((failed["step"], failed["scale"], failed["streak"]), (1, 1, 0))
        self.assertEqual(failed["model"], self.rounds[0]["model"])

    def test_second_site_delivered_at_round_two_step_two(self):
        self.assertEqual(self.inference[1], {
            "id": "site", "status": "scored", "round": 2, "step": 2,
            "scores": [-3, 33]})
        self.assertEqual(self.rounds[2]["step"], 2)
        self.assertEqual(self.rounds[2]["model"]["gain"], 18)
        self.assertEqual(self.rounds[2]["model"]["bias"], 15)

    def test_deadline_and_eof_statuses_and_order(self):
        self.assertEqual([q["id"] for q in self.inference],
                         ["site", "site", "expire", "later", "old", "now", "later"])
        self.assertEqual(self.inference[2]["status"], "expired")
        self.assertEqual(self.inference[2]["round"], 1)
        self.assertIsNone(self.inference[2]["step"])
        self.assertIsNone(self.inference[2]["scores"])
        self.assertEqual(self.inference[3]["status"], "unfinished")
        self.assertIsNone(self.inference[3]["round"])
        self.assertEqual(self.inference[4], {
            "id": "old", "status": "scored", "round": 1, "step": 1, "scores": [34]})
        self.assertEqual(self.inference[5]["scores"], [33])
        self.assertEqual(self.inference[6], {
            "id": "later", "status": "scored", "round": 3, "step": 3, "scores": [26]})


class LoadReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = run_replay("load.json")[0]

    def test_gear_ladder_and_commit_timeline(self):
        rounds = self.record["rounds"]
        self.assertEqual([r["step"] for r in rounds],
                         [1, 2, 3, 4, 4, 5, 6, 7, 8])
        self.assertEqual(rounds[0]["attempts"],
                         [[8, "overflow"], [4, "overflow"], [2, "accepted"]])
        self.assertEqual(rounds[3]["attempts"],
                         [[4, "overflow"], [2, "accepted"]])
        self.assertEqual(rounds[4]["status"], "overflow")
        self.assertEqual(rounds[4]["attempts"], [[2, "overflow"], [1, "overflow"]])
        self.assertEqual(rounds[4]["scale"], 1)

    def test_inference_deadline_queue(self):
        seen = [(q["id"], q["status"], q["round"], q["step"])
                for q in self.record["inference"]]
        self.assertEqual(seen, [
            ("panel-0", "scored", 0, 1), ("late", "scored", 1, 2),
            ("panel-1", "scored", 1, 2), ("late", "scored", 2, 3),
            ("panel-2", "scored", 2, 3), ("late", "scored", 3, 4),
            ("panel-3", "scored", 3, 4), ("late", "expired", 4, None),
            ("panel-4", "scored", 5, 5), ("late", "expired", 5, None),
            ("panel-5", "scored", 6, 6), ("late", "expired", 6, None),
            ("panel-6", "scored", 7, 7), ("late", "expired", 7, None),
            ("panel-7", "scored", 8, 8), ("late", "expired", 8, None),
            ("panel-8", "unfinished", None, None), ("late", "unfinished", None, None),
        ])

    def test_work_within_budgets(self):
        work = self.record["work"]
        self.assertLessEqual(work["evaluations"], 660)
        self.assertLessEqual(work["checks"], 1160)
        self.assertLessEqual(work["peak"], 17)
        # Voided attempts and repeated gear judgments are all metered.
        self.assertEqual(work, {"evaluations": 513, "checks": 701, "peak": 1})


class MultiFileIsolationTests(unittest.TestCase):
    def test_two_files_one_process_keep_their_own_initial_state(self):
        shift, load = run_replay("shift.json", "load.json")
        shift_alone = run_replay("shift.json")[0]
        load_alone = run_replay("load.json")[0]
        self.assertEqual(shift, shift_alone)
        self.assertEqual(load, load_alone)

    def test_steady_readings_unchanged_after_other_files_in_process(self):
        sys.path.insert(0, str(APP))
        from replay import replay
        session = json.loads((APP / "fixtures" / "steady.json").read_text(encoding="utf-8"))
        replay(json.loads((APP / "fixtures" / "shift.json").read_text(encoding="utf-8")))
        replay(json.loads((APP / "fixtures" / "load.json").read_text(encoding="utf-8")))
        record = replay(session)
        self.assertEqual([row["scores"] for row in record["inference"]],
                         [[3, 7, 11], [-1, 11]])
        self.assertEqual([row["step"] for row in record["rounds"]], [1, 1])
        self.assertEqual(record["work"]["evaluations"], 2)


if __name__ == "__main__":
    unittest.main()
