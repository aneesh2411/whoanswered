"""Small local text model used only by the opt-in revisable detector."""

import json
import re
from collections import Counter
from functools import cache
from importlib.resources import files
from math import isfinite, log
from pathlib import Path
from typing import Literal, NamedTuple


type Machine = Literal["voicemail", "screener"]
type Model = dict[str, tuple[float, ...]]
_FORMAT = "whoanswered-pickup-v1"
_LABELS = ("human", "voicemail", "screener")


def _features(words: list[str]) -> set[str]:
    features = set(words)
    features.update(f"{left} {right}" for left, right in zip(words, words[1:]))
    for word in words:
        padded = f"^{word}$"
        features.update("#" + padded[i:i + 4] for i in range(len(padded) - 3))
    return features


@cache
def _model() -> Model:
    """Fit once on first use. No fixture data or caller text goes into training."""
    examples = json.loads(files("whoanswered").joinpath("pickup_phrases.json").read_text("utf-8"))
    return fit(examples)


def fit(examples: dict[str, list[str]]) -> Model:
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


def model_file(model: Model) -> dict:
    return {"format": _FORMAT, "labels": list(_LABELS), "weights": model}


def load_model(path: str | Path) -> Model:
    """Read data only. A private vocabulary must never enter the packaged model cache."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("format") != _FORMAT
            or data.get("labels") != list(_LABELS) or not isinstance(data.get("weights"), dict)
            or not data["weights"]):
        raise ValueError("invalid pickup model")
    model = {}
    for term, weights in data["weights"].items():
        if (not term or not isinstance(weights, list) or len(weights) != len(_LABELS)
                or not all(type(w) in (int, float) and isfinite(w) and w <= 0 for w in weights)):
            raise ValueError("invalid pickup weights")
        model[term] = tuple(weights)
    return model


class MachineHint(NamedTuple):
    label: Machine | None
    label_margin: float
    risk_margin: float


def machine_hint(words: str, model: Model | None = None) -> MachineHint:
    """Separate confidence in a particular machine class from evidence against human."""
    if model is None:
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
