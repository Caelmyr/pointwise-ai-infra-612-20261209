import json
from pathlib import Path
import subprocess
import sys
import unittest


class ReplayTests(unittest.TestCase):
    def test_steady_and_empty_round(self):
        app = Path(__file__).resolve().parents[1]
        result = subprocess.check_output([sys.executable, "-B", str(app / "replay.py"),
                                          str(app / "fixtures/steady.json")], text=True)
        receipt = json.loads(result)
        self.assertEqual([row["status"] for row in receipt["rounds"]], ["accepted", "empty"])
        self.assertEqual([row["step"] for row in receipt["rounds"]], [1, 1])
        self.assertEqual([row["scores"] for row in receipt["inference"]], [[3, 7, 11], [-1, 11]])
        self.assertEqual(receipt["work"]["evaluations"], 2)
