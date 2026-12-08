"""Run independent training and inference replays from JSON files."""

import argparse
import json
from pathlib import Path

from fixed import Model, Work
from serve import Serving
from train import Trainer


def replay(session):
    trainer = Trainer(Model(**session["initial"]), session["scale"])
    serving = Serving()
    work = Work()
    training = []
    for number, group in enumerate(session["rounds"]):
        training.append(trainer.fit(group["rows"], work))
        serving.boundary(group.get("requests", []), number, trainer)
    return {"rounds": training, "inference": serving.finish(), "work": work.receipt()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="+")
    args = parser.parse_args(argv)
    for path in args.file:
        try:
            session = json.loads(path.read_text(encoding="utf-8"))
            record = replay(session)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.exit(2, f"{path}: {exc}\n")
        print(json.dumps(record, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
