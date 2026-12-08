"""Training-round state, scale evolution, and update publication."""

from dataclasses import asdict, dataclass

from fixed import Model, apply


@dataclass
class Trainer:
    model: Model
    scale: int
    step: int = 0
    streak: int = 0

    def fit(self, rows, work):
        if not rows:
            return self.receipt("empty", [])
        scale = self.scale
        total = scan(self.model, rows, work, scale)
        if total is None:
            self.scale = max(1, scale // 2)
            self.streak = 0
            return self.receipt("overflow", [[scale, "overflow"]])
        return self.commit(rows, total, scale, [[scale, "accepted"]])

    def commit(self, rows, total, scale, attempts):
        self.model = apply(self.model, *total, scale, len(rows))
        self.step += 1
        self.streak = self.streak + 1 if len(attempts) == 1 else 1
        self.scale = scale
        if self.streak == 2:
            self.scale = min(8, self.scale * 2)
            self.streak = 0
        return self.receipt("accepted", attempts)

    def receipt(self, status, attempts):
        return {"status": status, "attempts": attempts, "step": self.step,
                "scale": self.scale, "streak": self.streak, "model": asdict(self.model)}


def scan(model, rows, work, scale):
    total_gain = total_bias = 0
    for row in rows:
        pair = work.transport(work.gradient(model, row), scale)
        if pair is None:
            return None
        total_gain += pair[0]
        total_bias += pair[1]
    return total_gain, total_bias
