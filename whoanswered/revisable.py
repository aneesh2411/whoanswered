"""Opt-in streaming decisions. See docs/revisable.md for the commitment rules."""

import re
from dataclasses import dataclass
from typing import Literal

from ._detector import _Label
from .baseline import is_active_frame
from .fixtures import FRAME_MS
from .signals import ToneDetector, _transcript_cue


@dataclass(frozen=True)
class Decision:
    label: _Label
    state: Literal["provisional", "committed"]
    t_ms: int
    reason: str


@dataclass(frozen=True)
class V2Detector:
    echo_tail_ms: int = 300
    silence_ms: int = 1000
    gap_tolerance_ms: int = 40

    def __post_init__(self) -> None:
        if self.gap_tolerance_ms < 0:
            raise ValueError("gap tolerance must be nonnegative")
        if self.echo_tail_ms < 0 or self.silence_ms <= 0:
            raise ValueError("expected a nonnegative echo tail and positive silence duration")

    def start(self) -> "Session":
        return Session(self)


@dataclass(frozen=True)
class _Utterance:
    revision: int | None
    final: bool
    has_words: bool
    greeting: bool
    cue: tuple[_Label, str] | None


_WORD = re.compile(r"\w+(?:['’]\w+)*")
_MIN_ECHO_WORDS = 3


def _normalize(text: str) -> str:
    return " ".join(word.casefold().replace("’", "").replace("'", "") for word in _WORD.findall(text))


def _without_echo(text: str, prompts: list[str]) -> str:
    """Remove matching word runs but keep the original spelling of the other speaker."""
    if not prompts:
        return text
    words = _normalize(text).split()
    size = _MIN_ECHO_WORDS
    runs = set()
    for prompt in prompts:
        tokens = prompt.split()
        runs.update(tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1))
    echo = set()
    for start in range(len(words) - size + 1):
        if tuple(words[start:start + size]) in runs:
            echo.update(range(start, start + size))
    if not echo:
        return text
    if len(echo) == len(words):
        return ""
    # Keep punctuation (especially question marks) attached to surviving words.
    starts = [m.start() for m in _WORD.finditer(text)] + [len(text)]
    return " ".join(text[a:b].strip() for i, (a, b) in enumerate(zip(starts, starts[1:]))
                    if i not in echo)


def _cue(text: str, words: str) -> tuple[_Label, str] | None:
    # A generic mailbox-style introduction is weaker than an instruction.
    cue = _transcript_cue(text)
    if cue is not None:
        return cue
    if re.search(r"\b(?:say|tell me) your name and (?:why|the reason)\b", words):
        return "screener", "identity_and_purpose"
    if re.search(r"\b(?:record (?:a|your) message|after the beep|at the tone)\b", words):
        return "voicemail", "recording_instruction"
    if re.search(r"\b(?:how (?:can|may) i help|can you hear me|im listening|i can talk)\b", words):
        return "human", "conversational_reply"
    if words.startswith(("youve reached ", "you have reached ")):
        return "voicemail", "possible_mailbox_intro"
    return None


class Session:
    def __init__(self, config: V2Detector) -> None:
        self._config = config
        self._decision = Decision("uncertain", "provisional", 0, "insufficient_evidence")
        self._tone = ToneDetector().start()
        self._last_audio_ms: int | None = None
        self._tone_ms = 0
        self._expects_audio = False
        self._lost = False
        self._quiet_ms = 0
        self._active_frames = 0
        self._heard_speech = False
        self._prompt = ""
        self._tails: dict[str, int] = {}
        # Insertion order is utterance order, independent of correction time.
        self._utterances: dict[object, _Utterance] = {}
        self._anonymous = object()

    def decision(self) -> Decision:
        return self._decision

    def _publish(
        self, label: _Label, reason: str, t_ms: int, *, commit: bool = False,
    ) -> Decision | None:
        old = self._decision
        if old.state == "committed" or (not commit and (old.label, old.reason) == (label, reason)):
            return None
        self._decision = Decision(label, "committed" if commit else "provisional", t_ms, reason)
        return self._decision

    def _resolve(self, t_ms: int, *, cutoff: bool = False) -> Decision | None:
        # During loss or at cutoff, look past weak turns. A possible handoff
        # prevents us from reviving an earlier automated answer.
        pickup = False
        mailbox = False
        unconfirmed = False
        for turn in reversed(self._utterances.values()):
            if turn.cue is None:
                pickup |= turn.greeting
                continue
            label, reason = turn.cue
            if not cutoff and not self._lost:
                return self._publish(label, reason, t_ms)
            if (not turn.final or reason == "possible_mailbox_intro"
                    or (self._lost and reason == "greeting_with_name")):
                unconfirmed = True
                pickup |= label == "human"
                mailbox |= label == "voicemail" and reason != "possible_mailbox_intro"
                continue
            if mailbox and label == "human":
                return self._publish("uncertain", "possible_mailbox", t_ms, commit=cutoff)
            if pickup and label != "human":
                return self._publish("uncertain", "possible_pickup", t_ms, commit=cutoff)
            return self._publish(label, reason, t_ms, commit=cutoff)

        if self._lost:
            return self._publish("uncertain", "stream_loss", t_ms, commit=cutoff)
        if unconfirmed:
            return self._publish("uncertain", "unconfirmed_cue", t_ms, commit=cutoff)
        if (not self._heard_speech and self._quiet_ms >= self._config.silence_ms
                and not any(u.has_words for u in self._utterances.values())):
            return self._publish("silence", "healthy_silence", t_ms, commit=cutoff)
        return self._publish("uncertain", "insufficient_evidence", t_ms, commit=cutoff)

    def feed_transcript(
        self, text: str, *, t_ms: int, is_final: bool | None = None,
        utterance_id: str | None = None, revision: int | None = None,
        final: bool | None = None,
    ) -> Decision | None:
        if self._decision.state == "committed":
            return None
        if is_final is None:
            is_final = final
        if is_final is None or (final is not None and final != is_final):
            raise ValueError("supply is_final or the equivalent final flag")

        key = self._anonymous if utterance_id is None else utterance_id
        previous = self._utterances.get(key)
        if previous is not None and previous.revision is not None:
            if revision is None or revision <= previous.revision:
                return None

        prompts = [prompt for prompt, end in self._tails.items() if t_ms <= end]
        if self._prompt:
            prompts.append(self._prompt)
        remaining = _without_echo(text, prompts)
        words = _normalize(remaining)
        cue = _cue(remaining, words) if words else None
        # A different question can share its entire opening with our prompt.
        # Only recover human context, never a machine cue from the removed span.
        if words and cue is None and remaining != text:
            original = _normalize(text)
            if not any(f" {p} " in f" {original} " for p in prompts):
                context = _cue(text, original)
                if context and context[0] == "human":
                    cue = context
        # An echo still replaces the old turn and advances its revision.
        greeting = words.partition(" ")[0] in ("hi", "hello", "hey", "yes")
        self._utterances[key] = _Utterance(revision, is_final, bool(words), greeting, cue)
        if utterance_id is None and is_final:
            self._anonymous = object()
        return self._resolve(t_ms)

    def feed_playback(
        self, event: Literal["start", "end"], *, t_ms: int, prompt_text: str | None = None,
    ) -> None:
        if self._decision.state == "committed":
            return
        self._tails = {text: end for text, end in self._tails.items() if end >= t_ms}
        if event == "start":
            self._prompt = _normalize(prompt_text or "")
        elif event == "end":
            prompt = self._prompt if prompt_text is None else _normalize(prompt_text)
            if prompt:
                self._tails[prompt] = t_ms + self._config.echo_tail_ms
            self._prompt = ""
        else:
            raise ValueError("expected playback start or end")

    def feed_audio(
        self, frame: bytes, *, t_ms: int, encoding: str = "mulaw8k", stream_ok: bool = True,
    ) -> Decision | None:
        if self._decision.state == "committed" or self._lost:
            return None
        if t_ms < 0:
            raise ValueError("audio time must be nonnegative")
        if not stream_ok:
            self._lost = True
            return self._resolve(t_ms)
        if self._last_audio_ms is not None and t_ms <= self._last_audio_ms:
            return None
        gap = 0 if self._last_audio_ms is None else t_ms - self._last_audio_ms - FRAME_MS
        if gap > self._config.gap_tolerance_ms:
            self._lost = True
            return self._resolve(t_ms)

        # The tone detector needs a sample grid. Separate it from arrival
        # jitter, preserving a break in the grid for a missing whole frame.
        missing = gap >= FRAME_MS
        tone_ms = self._tone_ms + (2 if missing else 1) * FRAME_MS
        beep = self._tone.feed_audio(frame, t_ms=tone_ms, encoding=encoding)
        self._tone_ms = tone_ms
        self._expects_audio = True
        self._last_audio_ms = t_ms
        if beep is not None:
            return self._publish("voicemail", "beep_after_speech", t_ms, commit=True)

        if self._heard_speech:
            return None
        if is_active_frame(frame):
            self._active_frames = 1 if missing else self._active_frames + 1
            self._heard_speech = self._active_frames >= 2
            self._quiet_ms = 0
        else:
            self._active_frames = 0
            before = self._quiet_ms
            self._quiet_ms += FRAME_MS
            if not (before < self._config.silence_ms <= self._quiet_ms):
                return None
        return self._resolve(t_ms)

    def feed_event(self, name: str, *, t_ms: int) -> Decision | None:
        if self._decision.state == "committed":
            return None
        if name == "start":
            self._expects_audio = True
        elif name == "stop":
            self._lost = True
            return self._resolve(t_ms)
        elif name == "call_completed":
            return self._publish("uncertain", "confirmed_disconnect", t_ms, commit=True)
        elif name == "cutoff":
            return self.finalize(t_ms)
        return None

    def finalize(self, cutoff_ms: int) -> Decision:
        """Close after all events at or before cutoff, preserving any early commitment."""
        if self._decision.state != "committed":
            if self._expects_audio and (
                self._last_audio_ms is None
                or cutoff_ms - self._last_audio_ms - FRAME_MS > self._config.gap_tolerance_ms
            ):
                self._lost = True
            self._resolve(cutoff_ms, cutoff=True)
        return self._decision
