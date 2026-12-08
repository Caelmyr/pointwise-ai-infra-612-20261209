"""Batch score requests at training-round boundaries."""


class Serving:
    def __init__(self):
        self.receipts = []

    def boundary(self, requests, round_number, trainer):
        for request in requests:
            if trainer.step >= request["min_step"]:
                record = scored(request, round_number, trainer)
            else:
                record = missing(request, "unavailable", round_number)
            self.receipts.append(record)

    def finish(self):
        return self.receipts


def scored(request, round_number, trainer):
    return {"id": request["id"], "status": "scored", "round": round_number,
            "step": trainer.step, "scores": [trainer.model.score(x) for x in request["inputs"]]}


def missing(request, status, round_number):
    return {"id": request["id"], "status": status, "round": round_number,
            "step": None, "scores": None}
