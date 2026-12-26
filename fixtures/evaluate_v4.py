"""Replay v4 scripts from a checkout. Run with python -m fixtures.evaluate_v4."""

import json
from dataclasses import asdict, dataclass, replace
from math import inf
from pathlib import Path
from statistics import mean, median

from fixtures.generate_v1 import SAMPLE_RATE, SINE, mulaw
from whoanswered import TranscriptCueDetector, V1Detector
from whoanswered.fixtures import FRAME_BYTES, FRAME_MS, SILENT_FRAME
from whoanswered.revisable import V2Detector
from whoanswered.scorecard import metric_rate


PACK = Path(__file__).with_name("v4") / "cases.jsonl"
# Repeated activity proxy and a 1 kHz tone, each exactly one frame.
FRAMES = {
    "quiet": SILENT_FRAME,
    "broken": SILENT_FRAME,
    "speech": bytes(mulaw(4000 * ((i * 17 % 13) - 6)) for i in range(FRAME_BYTES)),
    "tone": bytes(mulaw(5 * SINE[i * 1000 * 1024 // SAMPLE_RATE % 1024]) for i in range(FRAME_BYTES)),
}


def load_cases(path: Path = PACK) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _events(case):
    events = []
    start = 0
    for end, kind in case["audio"]:
        if end <= start or end % FRAME_MS:
            raise ValueError("audio runs must advance on the frame grid")
        if kind != "missing":
            for t_ms in range(start + FRAME_MS, end + 1, FRAME_MS):
                events.append(dict(event="audio", t_ms=t_ms, frame=FRAMES[kind], stream_ok=kind != "broken"))
        start = end
    if start != case["cutoff_ms"]:
        raise ValueError("audio script must span the decision window")
    events.extend(case["events"])
    return sorted(events, key=lambda e: e["t_ms"])  # Media first on ties.


@dataclass(frozen=True)
class Observation:
    t_ms: int
    label: str
    committed: bool
    reason: str


def replay(detector, case) -> list[Observation]:
    session = detector.start()
    revisable = hasattr(session, "finalize")
    trace = []

    def observe(now):
        # Use delivery time, even if a detector backdates its result.
        decision = session.decision()
        committed = decision.state == "committed" if revisable else decision.committed
        item = Observation(now, decision.label, committed, decision.reason)
        if not trace or replace(trace[-1], t_ms=now) != item:
            trace.append(item)

    session.feed_event("call_answered", t_ms=0)
    session.feed_event("start", t_ms=0)
    observe(0)
    cutoff = case["cutoff_ms"]
    for event in _events(case):
        event = event.copy()
        kind = event.pop("event")
        t_ms = event["t_ms"]
        if not 0 <= t_ms <= cutoff:
            raise ValueError("event outside decision window")
        if kind == "audio":
            if not revisable:
                event.pop("stream_ok")
            session.feed_audio(**event)
        elif kind == "transcript":
            if revisable:
                session.feed_transcript(**event)
            elif hasattr(session, "feed_transcript"):
                session.feed_transcript(event["text"], t_ms=t_ms, final=event["is_final"])
        elif kind in ("start", "end"):
            if revisable:
                session.feed_playback(kind, **event)
        else:
            raise ValueError(f"unknown event {kind!r}")
        observe(t_ms)
    if revisable:
        session.finalize(cutoff)
    else:
        session.feed_event("cutoff", t_ms=cutoff)
    observe(cutoff)
    return trace


def _result(case, trace):
    expected = case["expected"]
    actual = trace[-1].label
    commit = next((d for d in trace if d.committed), None)
    premature = commit is not None and (
        commit.t_ms < case["safe_ms"]
        or (commit.t_ms < case["cutoff_ms"] and commit.label != expected)
    )
    stable = None
    for item in reversed(trace):
        if item.label != expected:
            break
        stable = item.t_ms
    else:
        # The initial placeholder is not a prediction. If uncertainty never
        # changed, time it at explicit commitment or the legacy scoring deadline.
        if expected == "uncertain":
            stable = commit.t_ms if commit else case["cutoff_ms"]
    contradiction = case["contradiction_ms"]
    recovered = None
    if contradiction is not None:
        recovered = actual == expected and (commit is None or commit.t_ms >= contradiction)
    return dict(id=case["id"], expected=expected, actual=actual, premature=premature,
                recovered=recovered, stable_ms=stable, commit_ms=commit.t_ms if commit else None,
                trace=[asdict(item) for item in trace])


def _latency(results):
    # A miss ranks after every finite latency, including the cutoff.
    times = [inf if r["stable_ms"] is None else r["stable_ms"] for r in results]
    latency = median(times) if times else None
    return {
        "median_stable_correct_ms": "never" if latency == inf else latency,
        "never_correct": [r["id"] for r in results if r["stable_ms"] is None],
    }


def evaluate(detector, cases: list[dict]) -> dict:
    results = [_result(case, replay(detector, case)) for case in cases]
    decidable = [r for r in results if r["expected"] != "uncertain"]
    recovery = [r["recovered"] for r in results if r["recovered"] is not None]
    commitments = [r["commit_ms"] for r in results if r["commit_ms"] is not None]
    f1 = {}
    for label in ("human", "voicemail", "screener", "silence", "uncertain"):
        tp = sum(r["expected"] == r["actual"] == label for r in results)
        support = sum(r["expected"] == label for r in results)
        predicted = sum(r["actual"] == label for r in results)
        if support + predicted:
            f1[label] = 2 * tp / (support + predicted)
    return {
        "macro_f1": mean(f1.values()),
        "f1": f1,
        "premature_commitment": metric_rate(sum(r["premature"] for r in results), len(results)),
        "recovery_accuracy": metric_rate(sum(recovery), len(recovery)),
        "median_commit_ms": median(commitments) if commitments else None,
        "committed_cases": len(commitments),
        **_latency(results),
        "decidable_latency": _latency(decidable),
        "false_abstention": metric_rate(sum(r["actual"] == "uncertain" for r in decidable), len(decidable)),
        "cases": results,
    }


if __name__ == "__main__":
    cases = load_cases()
    detectors = {"v1": V1Detector(), "transcript": TranscriptCueDetector(), "v2": V2Detector()}
    print(json.dumps({name: evaluate(detector, cases) for name, detector in detectors.items()},
                     indent=2, allow_nan=False))
