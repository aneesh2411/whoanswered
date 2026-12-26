"""Small synthetic text model used only by the opt-in revisable detector."""

import json
import re
from collections import Counter
from functools import cache
from importlib.resources import files
from math import log
from typing import Literal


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


def machine_hint(words: str) -> tuple[Machine | None, float]:
    """Return the leading machine class and its margin over both alternatives."""
    model = _model()
    scores = [0.0] * len(_LABELS)
    for feature in sorted(_features(words.split())):
        if feature in model:
            # Overlapping character fragments are correlated. Downweight them.
            weight = 0.2 if feature.startswith("#") else 1.0
            for i, value in enumerate(model[feature]):
                scores[i] += weight * value
    human, voicemail, screener = scores
    if human >= max(voicemail, screener):
        return None, 0.0
    if voicemail > screener:
        return "voicemail", voicemail - max(human, screener)
    return "screener", screener - max(human, voicemail)
