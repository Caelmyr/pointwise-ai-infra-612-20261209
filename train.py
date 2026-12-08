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

        # Every attempt in this round reads the model frozen at the round start;
        # failed attempts never publish an update, so their raw gradients are
        # identical across the gear ladder and can be kept for re-quantization.
        start_model = self.model
        scale = self.scale
        attempts = []
        raw_gradients = [None] * len(rows)

        while True:
            total = scan_attempt(start_model, rows, work, scale, raw_gradients)
            if total is None:
                attempts.append([scale, "overflow"])
                if scale == 1:
                    # Lowest gear also failed: nothing is published and the next
                    # round starts from the lowest gear.
                    self.scale = 1
                    self.streak = 0
                    return self.receipt("overflow", attempts)
                scale //= 2
                continue

            attempts.append([scale, "accepted"])
            return self.commit(start_model, total, scale, attempts, len(rows))

    def commit(self, start_model, total, scale, attempts, count):
        total_gain, total_bias = total
        self.model = apply(start_model, total_gain, total_bias, scale, count)
        self.step += 1
        # A round that only succeeds after a downgrade breaks the previous
        # streak and starts a fresh count of one at the successful gear.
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
    """Single-gear scan with transient gradients (the original primitive)."""
    total_gain = total_bias = 0
    for row in rows:
        pair = work.transport(work.gradient(model, row), scale)
        if pair is None:
            return None
        total_gain += pair[0]
        total_bias += pair[1]
    return total_gain, total_bias


def scan_attempt(model, rows, work, scale, raw_gradients):
    """Quantize every observation at one gear.

    Returns the folded quantized axis sums, or None as soon as one gradient
    cannot be transported (the whole attempt is then void).  Raw gradients are
    computed once per round and reused by later gear attempts; every gear
    judgment is still metered, including rows from voided attempts.
    """
    total_gain = total_bias = 0
    for index, row in enumerate(rows):
        raw = raw_gradients[index]
        if raw is None:
            gradient = work.gradient(model, row)
            raw = (gradient.gain, gradient.bias)
            raw_gradients[index] = raw
            pair = work.transport(gradient, scale)
            del gradient
        else:
            pair = work.quantize(raw[0], raw[1], scale)
        if pair is None:
            return None
        total_gain += pair[0]
        total_bias += pair[1]
    return total_gain, total_bias
