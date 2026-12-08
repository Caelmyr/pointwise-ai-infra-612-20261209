"""Batch score requests at training-round boundaries.

Orders arriving at a round are checked together with every order carried over
from earlier rounds.  An order is delivered as soon as the committed step
reaches its ``min_step``; otherwise it expires at its ``until`` round and is
reported ``unfinished`` if the file ends before that deadline.  Receipts are
returned in the original order of the requests across all rounds.
"""


class Serving:
    def __init__(self):
        # One slot per request in global file order; filled when the order is
        # resolved (scored / expired / unfinished).
        self.receipts = []
        self.pending = []

    def boundary(self, requests, round_number, trainer):
        for request in requests:
            index = len(self.receipts)
            self.receipts.append(None)
            self.pending.append((index, request))

        waiting = []
        for index, request in self.pending:
            if trainer.step >= request["min_step"]:
                self.receipts[index] = scored(request, round_number, trainer)
            elif round_number >= request["until"]:
                self.receipts[index] = closed(request, "expired", round_number)
            else:
                waiting.append((index, request))
        self.pending = waiting

    def finish(self):
        for index, request in self.pending:
            self.receipts[index] = closed(request, "unfinished", None)
        self.pending = []
        return self.receipts


def scored(request, round_number, trainer):
    return {"id": request["id"], "status": "scored", "round": round_number,
            "step": trainer.step,
            "scores": [trainer.model.score(x) for x in request["inputs"]]}


def closed(request, status, round_number):
    return {"id": request["id"], "status": status, "round": round_number,
            "step": None, "scores": None}


def missing(request, status, round_number):
    return closed(request, status, round_number)
