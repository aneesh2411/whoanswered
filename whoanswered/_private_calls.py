"""Local call schema, number grouping and label-blind replay."""

import json
import re
from dataclasses import dataclass
from datetime import date
from heapq import merge
from pathlib import Path
from typing import NamedTuple

from .fixtures import FRAME_BYTES, FRAME_MS, SILENT_FRAME
from .revisable import V2Detector, _normalize, _without_echo


TRUTH = ("human", "voicemail", "screener", "silence", "other")
PREDICTED = (*TRUTH, "uncertain")
SPLITS = ("train", "dev", "locked-test")


class InputError(ValueError):
    """Messages must never contain input values."""


class Prediction(NamedTuple):
    label: str
    t_ms: int | None


@dataclass(frozen=True)
class Update:
    t_ms: int
    start_ms: int
    end_ms: int
    utterance_id: str
    revision: int
    text: str
    is_final: bool


@dataclass(frozen=True)
class Playback:
    t_ms: int
    event: str
    prompt_text: str | None


@dataclass(frozen=True)
class Signals:
    updates: tuple[Update, ...]
    playback: tuple[Playback, ...]
    audio_path: Path | None


@dataclass(frozen=True)
class Call:
    call_id: str
    label: str
    phone_hash: str
    day: date
    signals: Signals
    provider: Prediction | None


def _ms(value) -> int:
    if type(value) is not int or value < 0:
        raise InputError("expected a nonnegative integer")
    return value


def _string(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InputError("expected a nonempty string")
    return value


def _update(row: dict) -> Update:
    start, end = _ms(row["start_ms"]), _ms(row["end_ms"])
    arrival = _ms(row.get("t_ms", end))
    if start > end or end > arrival or type(row["is_final"]) is not bool or not isinstance(row["text"], str):
        raise InputError("invalid transcript update")
    return Update(arrival, start, end, _string(row["utterance_id"]), _ms(row["revision"]),
                  row["text"], row["is_final"])


def _playback(row: dict) -> Playback:
    if row["event"] not in ("start", "end") or not isinstance(row.get("prompt_text", ""), str):
        raise InputError("invalid playback event")
    return Playback(_ms(row["t_ms"]), row["event"], row.get("prompt_text"))


def _prediction(row: dict) -> Prediction:
    if row["label"] not in PREDICTED:
        raise InputError("invalid prediction")
    return Prediction(row["label"], _ms(row["t_ms"]) if row.get("t_ms") is not None else None)


def _call(row: dict, directory: Path) -> Call:
    phone = _string(row["phone_hash"]).lower()
    if not re.fullmatch("[0-9a-f]{64}", phone) or row["label"] not in TRUTH:
        raise InputError("invalid phone hash or truth")
    day = date.fromisoformat(row["date"])
    if day.isoformat() != row["date"] or not isinstance(row["transcripts"], list):
        raise InputError("invalid date or transcript list")
    if not isinstance(row.get("playback", []), list):
        raise InputError("invalid playback list")
    media = directory / _string(row["audio_path"]) if "audio_path" in row else None
    updates = sorted(map(_update, row["transcripts"]), key=lambda u: u.t_ms)
    playback = sorted(map(_playback, row.get("playback", [])), key=lambda p: p.t_ms)
    provider = _prediction(row["provider_amd"]) if "provider_amd" in row else None
    return Call(_string(row["call_id"]), row["label"], phone, day,
                Signals(tuple(updates), tuple(playback), media), provider)


def read_jsonl(path: Path, *, predictions: bool = False) -> dict:
    rows = {}
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            try:
                row = json.loads(raw.decode("utf-8"))
                key = _string(row["call_id"])
                if key in rows:
                    raise InputError("duplicate call_id")
                rows[key] = _prediction(row) if predictions else _call(row, path.parent)
            except (ValueError, KeyError, AttributeError, TypeError) as error:
                reason = str(error) if isinstance(error, InputError) else "invalid fields"
                raise InputError(f"JSONL line {line}, {reason}") from None
    if not rows:
        raise InputError("empty JSONL file")
    return rows


def split_calls(calls: dict[str, Call], dev_from: date, test_from: date) -> dict[str, list[Call]]:
    if dev_from >= test_from:
        raise InputError("dev-from must precede test-from")
    latest = {}
    for call in calls.values():
        latest[call.phone_hash] = max(call.day, latest.get(call.phone_hash, date.min))
    groups = {split: [] for split in SPLITS}
    for key in sorted(calls):
        call = calls[key]
        day = latest[call.phone_hash]
        split = "locked-test" if day >= test_from else "dev" if day >= dev_from else "train"
        groups[split].append(call)
    return groups


def _events(signals: Signals, cutoff: int):
    # Ties preserve input order within a stream. Playback changes precede words.
    revisions = {}
    for event in merge(signals.playback, signals.updates, key=lambda item: item.t_ms):
        if event.t_ms > cutoff:
            break
        if isinstance(event, Update):
            if event.revision <= revisions.get(event.utterance_id, -1):
                continue
            revisions[event.utterance_id] = event.revision
        yield event


def training_text(signals: Signals, cutoff: int) -> str:
    """Keep the last revision per utterance, with the same prompt tail as default V2."""
    current = ""
    tails = []
    turns = {}
    for event in _events(signals, cutoff):
        if isinstance(event, Playback):
            if event.event == "start":
                current = _normalize(event.prompt_text or "")
            elif current:
                tails.append((current, event.t_ms + V2Detector.echo_tail_ms))
                current = ""
        else:
            prompts = [text for text, end in tails if event.t_ms <= end]
            text = _without_echo(event.text, prompts + [current] if current else prompts)
            turns[event.utterance_id] = _normalize(text) if event.is_final else ""
    return " ".join(filter(None, turns.values()))


def _frames(path: Path | None, events: list, cutoff: int):
    if path is not None:
        if not path.is_file():
            raise InputError("audio must be a local file")
        with path.open("rb") as audio:
            for t in range(FRAME_MS, cutoff + 1, FRAME_MS):
                frame = audio.read(FRAME_BYTES)
                if len(frame) != FRAME_BYTES:
                    yield t, None  # Stop at the first missing frame, never pad with quiet.
                    return
                yield t, frame
        return
    # Offline activity proxy. A correction cannot retract already heard sound.
    active = set()
    for event in events:
        if isinstance(event, Update) and event.start_ms < event.end_ms:
            active.update(range(event.start_ms // FRAME_MS, (event.end_ms - 1) // FRAME_MS + 1))
    speech = bytes(FRAME_BYTES)
    for i in range(cutoff // FRAME_MS):
        yield (i + 1) * FRAME_MS, speech if i in active else SILENT_FRAME


def replay(detector, signals: Signals, cutoff: int) -> Prediction:
    """No ground truth, call ID, group, date or provider output enters this API."""
    session = detector.start()
    revisable = hasattr(session, "finalize")
    session.feed_event("start", t_ms=0)
    events = list(_events(signals, cutoff))
    timed = ((event.t_ms, event) for event in events)
    for t, event in merge(_frames(signals.audio_path, events, cutoff), timed, key=lambda pair: pair[0]):
        if isinstance(event, Update):
            extra = dict(utterance_id=event.utterance_id, revision=event.revision) if revisable else {}
            session.feed_transcript(event.text, t_ms=t, final=event.is_final, **extra)
        elif isinstance(event, Playback):
            if revisable:
                session.feed_playback(event.event, t_ms=t, prompt_text=event.prompt_text)
        elif event is None:
            session.feed_event("stop", t_ms=t)
        else:
            session.feed_audio(event, t_ms=t)
    if revisable:
        decision = session.finalize(cutoff)
        return Prediction(decision.label, decision.t_ms)
    session.feed_event("cutoff", t_ms=cutoff)
    decision = session.decision()
    return Prediction(decision.label, decision.at_ms if decision.committed else None)
