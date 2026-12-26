"""Small synthetic text model used only by the opt-in revisable detector."""

import json
import re
from collections import Counter
from functools import cache
from importlib.resources import files
from math import log
from typing import Literal, NamedTuple


type Machine = Literal["voicemail", "screener"]
_LABELS = ("human", "voicemail", "screener")


def _features(words: list[str]) -> set[str]:
    features = set(words)
    features.update(f"{left} {right}" for left, right in zip(words, words[1:]))
    for word in words:
        padded = f"^{word}$"
        features.update("#" + padded[i:i + 4] for i in range(len(padded) - 3))
    return features


@cache
def _model() -> dict[str, tuple[float, ...]]:
    """Fit once on first use. No fixture data or caller text goes into training."""
    examples = json.loads(files("whoanswered").joinpath("pickup_phrases.json").read_text("utf-8"))
    counts = []
    for label in _LABELS:
        count = Counter()
        for line in examples[label]:
            words = re.findall(r"\w+", line.lower().replace("'", ""))
            count.update(_features(words))
        counts.append(count)
    vocabulary = set().union(*counts)
    # Multinomial naive Bayes with binary term frequencies and add-one smoothing.
    totals = [count.total() + len(vocabulary) for count in counts]
    return {
        term: tuple(log((count[term] + 1) / total) for count, total in zip(counts, totals))
        for term in vocabulary
    }


class MachineHint(NamedTuple):
    label: Machine | None
    label_margin: float
    risk_margin: float


def machine_hint(words: str) -> MachineHint:
    """Separate confidence in a particular machine class from evidence against human."""
    model = _model()
    scores = [0.0] * len(_LABELS)
    for feature in sorted(_features(words.split())):
        if feature in model:
            # Overlapping character fragments are correlated. Downweight them.
            weight = 0.2 if feature.startswith("#") else 1.0
            for i, value in enumerate(model[feature]):
                scores[i] += weight * value
    human, voicemail, screener = scores
    risk = max(voicemail, screener) - human
    if risk <= 0 or voicemail == screener:
        return MachineHint(None, 0.0, risk)
    label: Machine = "voicemail" if voicemail > screener else "screener"
    return MachineHint(label, min(risk, abs(voicemail - screener)), risk)
