"""Integer model arithmetic and the metered gradient transport."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    gain: int
    bias: int
    velocity_gain: int = 0
    velocity_bias: int = 0

    def score(self, x):
        return self.gain * x + self.bias


def nearest(numerator, denominator):
    magnitude, remainder = divmod(abs(numerator), denominator)
    if 2 * remainder > denominator or (2 * remainder == denominator and magnitude % 2):
        magnitude += 1
    return -magnitude if numerator < 0 else magnitude


def half_toward_zero(value):
    return -(abs(value) // 2) if value < 0 else value // 2


class Gradient:
    def __init__(self, work, gain, bias):
        self.work = work
        self.gain = gain
        self.bias = bias
        work.live += 1
        work.peak = max(work.peak, work.live)

    def __del__(self):
        self.work.live -= 1


class Work:
    def __init__(self):
        self.evaluations = 0
        self.checks = 0
        self.live = 0
        self.peak = 0

    def gradient(self, model, row):
        x, target = row
        self.evaluations += 1
        error = model.score(x) - target
        return Gradient(self, error * x, error)

    def quantize(self, gain, bias, scale):
        """One narrow-width transport judgment for a raw gradient row at a gear."""
        self.checks += 1
        gain = nearest(gain * scale, 8)
        bias = nearest(bias * scale, 8)
        if -32 <= gain <= 31 and -32 <= bias <= 31:
            return gain, bias
        return None

    def transport(self, gradient, scale):
        return self.quantize(gradient.gain, gradient.bias, scale)

    def receipt(self):
        return {"evaluations": self.evaluations, "checks": self.checks, "peak": self.peak}


def apply(model, total_gain, total_bias, scale, count):
    gain = half_toward_zero(model.velocity_gain) + nearest(total_gain * 8, scale * count)
    bias = half_toward_zero(model.velocity_bias) + nearest(total_bias * 8, scale * count)
    return Model(model.gain - gain, model.bias - bias, gain, bias)
