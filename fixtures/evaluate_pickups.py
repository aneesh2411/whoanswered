"""Replay authored pickup scripts with the installed V2Detector or the checkout."""

import argparse
import json
from collections import Counter
from pathlib import Path

from fixtures.evaluate_v4 import FRAMES
from whoanswered.fixtures import FRAME_MS
from whoanswered.revisable import V2Detector


ROOT = Path(__file__).with_name("pickups")
CUTOFF_MS = 5000
LABELS = ("human", "voicemail", "screener")


def predict(detector, turns):
    """Each turn is [start, end, text]. Deliver its final transcript at the end."""
    session = detector.start()
    session.feed_event("start", t_ms=0)
    cursor = 0

    def feed(kind, end):
        nonlocal cursor
        while cursor < end:
            cursor += FRAME_MS
            session.feed_audio(FRAMES[kind], t_ms=cursor)

    for start, end, text in turns:
        if not (cursor <= start < end <= CUTOFF_MS and start % FRAME_MS == end % FRAME_MS == 0):
            raise ValueError("turns must be ordered and on the frame grid")
        feed("quiet", start)
        feed("speech", end)
        session.feed_transcript(text, t_ms=end, is_final=True)
    feed("quiet", CUTOFF_MS)
    return session.finalize(CUTOFF_MS)


def evaluate(split, *, root=ROOT):
    detector = V2Detector()
    counts = {label: Counter(right=0, uncertain=0, wrong=0) for label in LABELS}
    human_as_machine = machine_as_human = 0
    cases = []
    for line in (root / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
        expected, *turns = json.loads(line)
        decision = predict(detector, turns)
        actual = decision.label
        outcome = "right" if actual == expected else "uncertain" if actual == "uncertain" else "wrong"
        counts[expected][outcome] += 1
        human_as_machine += expected == "human" and actual in ("voicemail", "screener")
        machine_as_human += expected != "human" and actual == "human"
        cases.append(dict(expected=expected, actual=actual, reason=decision.reason))
    return dict(split=split, cutoff_ms=CUTOFF_MS, counts=counts, human_as_machine=human_as_machine,
                machine_as_human=machine_as_human, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--suite", choices=("pickups", "voicemail"), default="pickups")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.split, root=ROOT.with_name(args.suite)), indent=2))
