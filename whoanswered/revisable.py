"""Opt-in streaming decisions. See docs/revisable.md for the commitment rules."""

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from ._detector import _Label
from ._greetings import (
    availability_only, checks_availability, discussing_messages_or_plans, mailbox_greeting,
    missed_call_tail,
)
from ._pickup import Model, load_model, machine_hint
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
    model_path: str | Path | None = field(default=None, repr=False, kw_only=True)
    _model: Model | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.model_path is not None:
            object.__setattr__(self, "_model", load_model(self.model_path))
        if self.gap_tolerance_ms < 0:
            raise ValueError("gap tolerance must be nonnegative")
        if self.echo_tail_ms < 0 or self.silence_ms <= 0:
            raise ValueError("expected a nonnegative echo tail and positive silence duration")

    def start(self) -> "Session":
        return Session(self)


_ScreeningContext = Literal["screening", "message", "mailbox"]
_HandoffCue = Literal["hold", "greeting", "echo"]


@dataclass(frozen=True)
class _Utterance:
    revision: int | None
    final: bool
    word_count: int
    machine_risk: bool
    greeting: bool
    handoff: _HandoffCue | None
    screening_context: _ScreeningContext | None
    cue: tuple[_Label, str] | None
    screening_part: Literal["identity", "availability"] | None


_WORD = re.compile(r"\w+(?:['’]\w+)*")
_MIN_ECHO_WORDS = 3
_MAX_PICKUP_MS = 1600
_MAX_PICKUP_WORDS = 12
_PAUSE_MS = 800
_MACHINE_MARGIN = 4.5
_CAUTION_MARGIN = 2.75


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


# A role must be part of the speaker's introduction. A reference to someone
# else's assistant is not evidence about who answered.
_GREETING = r"(?:(?:hi|hello|hey|yes|good morning|good afternoon|good evening)(?: there)? )?"
_ROLE = (
    r"(?:(?:virtual|automated|digital|ai|robotic|computerized)(?: powered)? (?:phone |call |voice |call screening )?"
    r"|(?:call )?screening )(?:assistant|receptionist|agent|attendant|system)\b"
)
# A role opening needs evidence that it describes the speaker. For example,
# "for billing" alone can just modify the subject of a status report.
_ROLE_CONTINUATION = r"(?:here|speaking|taking|screening|answering|handling|how|can i|may i)\b"
_ROLE_OPENING = re.compile(
    _GREETING + r"(?:its )?(?:(?:a|an|the) )?" + _ROLE + rf"(?=$| {_ROLE_CONTINUATION})"
)
_SELF_DESCRIPTION = re.compile(
    r"\b(?:im|i am|this is|my name is|youve reached|you have reached|youre (?:talking|speaking) (?:to|with)) "
    r"(?:(?:a|an|the|your|\w+s) )?" + _ROLE
)
# Allow an appositive ("I'm Rae, your digital assistant") without requiring
# ASR punctuation. Do not treat affiliations or activities as speaker names.
_NAMED_ROLE = re.compile(
    r"\b(?:im|i am|this is|my name is) (?!\w+ing |from |with |on |at |about |not )\w+ "
    r"(?:a|an|the|your) " + _ROLE + rf"(?=$| for | {_ROLE_CONTINUATION})"
)
_CALL_MANAGEMENT = re.compile(
    r"\b(?:(?:i|we) (?:help (?:to )?)?(?:manage|handle|answer|take)|"
    r"(?:im|i am|we are) (?:managing|handling|answering|taking)) "
    r"(?:(?:incoming|phone|all) )*calls (?:for|on behalf of)\b"
)
_IDENTITY = re.compile(
    r"\b(?:your (?:full |first )?name|(?:introduce|identify) yourself|"
    r"who(?:s| is| (?:may|should|can) i say is) (?:calling|speaking|on the line|this)|who you are)\b"
)
_POLITE_IDENTITY = re.compile(
    r"\b(?:(?:can|could|would|will) you (?:please |kindly )?|please |kindly )"
    r"(?:mind )?(?:(?:tell(?:ing)?|give|giving) (?:me|us)|let (?:me|us) know|"
    r"provide|share|confirm|say(?! your name again\b)|state) "
    + _IDENTITY.pattern
)
_CONNECT = re.compile(
    r"\b(?:connect(?:ing)? (?:you|this call|the call)|put you through|transfer (?:you|the call)|"
    r"before (?:i |we )?connect(?:ing)?)\b"
)
_RECIPIENT_CHOICE = re.compile(
    r"\b(?:decide|choose|determine) (?:whether|if) (?:\w+ ){0,4}"
    r"(?:answer|pick up|(?:take|accept) (?:this|the|your) call)\b"
)
_PURPOSE = re.compile(
    r"\b(?:why (?:youre|you are) calling|reason for (?:your |the |this )?call(?:ing)?|"
    r"what (?:this|(?:your|this|the) call) is (?:about|regarding)|purpose of (?:your|this|the) call)\b"
)


def _asks_identity(words: str) -> bool:
    return bool(_IDENTITY.search(words) and not re.search(
        r"\b(?:know|remember|forgot|wrote down) (?:your (?:full |first )?name|who you are)\b", words
    ))


def _screening_part(words: str) -> Literal["identity", "availability"] | None:
    """Only incomplete prompts may combine with the next turn."""
    identity = _asks_identity(words)
    checking = checks_availability(words)
    if identity == checking or _MESSAGE.search(words):
        return None
    return "identity" if identity else "availability"


_SCREENING_DECLARATION = re.compile(
    r"\b(?:(?:this|your) call is being screened|i screen calls|"
    r"(?:im|i am) screening (?:calls|this call|your call))\b"
)


def _machine_phrase(text: str, words: str) -> tuple[_Label, str] | None:
    if _ROLE_OPENING.match(words) or _SELF_DESCRIPTION.search(words) or _NAMED_ROLE.search(words):
        return "screener", "automated_assistant"
    if re.search(r"\b(?:assistant|service|system) is (?:currently )?screening (?:your|this|the) call\b", words):
        return "screener", "automated_assistant"
    if _SCREENING_DECLARATION.search(words):
        return "screener", "screener_phrase"
    identity = _asks_identity(words)
    purpose = _PURPOSE.search(words)
    if (identity or purpose) and checks_availability(words):
        return "screener", "screening_availability"
    if (identity or purpose) and (_CONNECT.search(words) or _RECIPIENT_CHOICE.search(words)):
        return "screener", "screening_before_connection"
    # A name or purpose request alone is weaker than mailbox instructions
    # in the same turn. Explicit screening above still wins over a tone.
    if _mailbox(text, words):
        return "voicemail", "voicemail_phrase"
    request = re.search(
        r"\b(?:say|state|record|provide|give|share|tell|please|may i|can i|whats|what is)\b", words
    )
    if identity and request and (purpose or " and why " in words):
        return "screener", "identity_and_purpose"
    if re.search(
        r"(?:^|\bplease |\bkindly )(?:record|state|say) "
        r"(?:your (?:full )?name|who(?:s| is) calling|the reason for your call)\b"
        r"(?! (?:and )?(?:your |a )?(?:phone |telephone |callback )?number)", words,
    ):
        return "screener", "screener_phrase"
    return None


_HOLD_REQUEST = re.compile(
    r"(?:^|\bplease |\bkindly |\b(?:could|can|would) you )"
    r"(?:(?:stay|remain) on (?:the|this) line|hang on|hold(?: on)?(?: the line)?|wait)"
    r"(?=$| (?:please|while|for|a moment|a second|one moment|just|briefly|until|and)\b)"
    r"|\b(?:one|just a) (?:moment|second|minute) (?:please|while (?:i|we) (?:check|see|try|connect|ask))\b"
    r"|^(?:just )?(?:one|a) (?:moment|second|minute)$"
)
_BARE_GREETING = re.compile(r"(?:hello|hi|hey)(?: (?:hello|hi|hey)){0,2}")


def _handoff_cue(text: str, words: str, prompts: list[str]) -> _HandoffCue | None:
    # Normal echo removal needs three words. An exact short prompt cannot
    # supply either half of a handoff during playback or its tail.
    if _BARE_GREETING.fullmatch(words):
        return "echo" if words in prompts else "greeting"
    # Also recognize a request in its own sentence within a screening turn.
    for part in re.split(r"[.!?;]", text):
        phrase = _normalize(part) if part != text else words
        if _HOLD_REQUEST.search(phrase) and phrase not in prompts:
            return "hold"
    return None


# These short follow-ups are ambiguous without a prior screener. Match only
# complete turns so reports and scheduling conversations remain eligible.
_RECIPIENT_UNAVAILABLE = (
    r"(?:sorry |unfortunately )?(?:(?:theyre|they are|hes|he is|shes|she is) "
    r"(?:currently )?(?:unavailable|not available)(?: to (?:take|answer) (?:the|your|this) call)?|"
    r"(?:they|he|she) (?:cant|cannot|couldnt) (?:pick up|answer|take (?:the|this|your) call))"
    r"(?: right now| at the moment| at this time)?"
)
_MESSAGE_OFFER = (
    r"(?:(?:would you like to|you can|you may) leave a message|"
    r"(?:i can|ill|can i|may i) take a message)(?: for (?:them|him|her))?"
)
_SCREENING_FOLLOWUP = re.compile(rf"{_RECIPIENT_UNAVAILABLE}(?: {_MESSAGE_OFFER})?|{_MESSAGE_OFFER}")
_MAILBOX_TAKEOVER = re.compile(
    r"\b(?:you(?:ve| have) reached|voice ?mail(?:box)?|mailbox|answering machine|"
    r"call (?:(?:has been|is being|was|is) )?forwarded|"
    r"record (?:me |us )?(?:a |your )?(?:(?:brief|short|voice) )?message|"
    r"(?:i|we) missed (?:your|the) call|"
    r"(?:i|we) (?:cant|cannot|couldnt|can not|could not) "
    r"(?:(?:come to|get to|reach|make it to) the phone|answer|take (?:the|your|this) call|pick up)|"
    r"(?:im|i am|were|we are) (?:currently )?(?:away|unavailable|not available|unable to answer))\b"
)
_TAKING_MESSAGE: tuple[_Label, str] = ("screener", "screener_taking_message")


# Limit message requests to instructions and unavailability to call context.
# Both phrases occur in ordinary conversations about past calls and schedules.
_MESSAGE = re.compile(
    r"(?:^(?:you (?:can|may) |then )?|\bplease |\bkindly )(?:just )?(?:leave|record) (?:me |us )?"
    r"(?:(?:a|your) (?:(?:short|brief|voice) )?message|"
    r"your (?:name (?:and )?(?:(?:your|a|the best) )?)?(?:phone |telephone |callback )?number)\b"
    r"(?! for (?:my|our) )"
)
_MAILBOX = re.compile(
    r"\b(?:(?:reached|forwarded to|sent to) (?:the |my |a |\w+s )?(?:voice ?mail(?:box)?|mailbox)|"
    r"(?:mailbox|voice ?mail) (?:is (?:full|not set up)|of)|"
    r"forwarded to (?:an? )?(?:automatic |automated )?voice messag(?:e|ing) system|"
    r"(?:this is|its|youre listening to) (?:just |only |actually )?(?:a |an |the |my |our )?"
    r"(?:recording|recorded (?:greeting|announcement)|answering machine)|"
    r"(?:this is|its|you got) (?:my|our) voice ?mail|"
    r"(?:reached|got) (?:the |my |our )?answering machine|"
    r"(?:inbox|message box) is full|(?:nobody|no one) (?:can|could) (?:pick up|answer)|"
    r"(?:no one|nobody) is (?:currently )?available to (?:take|answer) (?:your|this) call|"
    r"(?:at|after) the (?:sound of the )?(?:tone|beep)|"
    r"(?:cant|cannot|unable to|not able to) (?:take|answer|receive|get) (?:your |this |the )?calls?|"
    r"(?:cant|cannot|unable to) (?:get to|come to|answer|pick up) the phone|"
    r"(?:cant|cannot|unable to) (?:answer|pick up) (?:right now|at the moment))\b"
)
_UNAVAILABLE = re.compile(
    r"(?:sorry )?(?:im |i am |were |we are |"
    r"(?:the )?(?:person|subscriber|number|party) (?:\w+ ){0,6}is )?"
    r"(?:currently )?(?:not available|unavailable)(?: to (?:take|answer) (?:your |this )?call)?"
    r"(?: right now| at (?:the|this) moment| at this time)?"
)


# Remove only the action being discussed. In particular, an imperative
# "do not leave ..." has no first-person subject, and cannot erase a
# mailbox announcement elsewhere in the turn.
_REPORTED_ACTION = re.compile(
    r"\b(?:(?:i|we) (?:already )?(?:left|recorded)|"
    r"(?:(?:i|we) (?:dont|do not|never|want to|need to)|(?:didnt|did not|couldnt|tried to)|"
    r"(?:why )?would (?:i|we)) (?:leave|record)(?: anything or (?:leave|record))?)"
    r"(?: (?:a|your|the) (?:short |brief |voice )?message)?"
    r"(?: (?:at|after) the (?:sound of the )?(?:tone|beep))?\b"
)
_CONVERSATION = re.compile(
    r"\b(?:(?:i|we) (?:already )?(?:heard|read|got|checked) (?:your|my|our|the) (?:messages?|voice ?mail)|"
    r"(?:i|we) (?:know|remember) your name(?: and why (?:youre|you are) calling)?|"
    r"(?:my|our|your) assistant (?:called|sent|left|told|gave))\b"
)


def _screening_context(words: str, cue: tuple[_Label, str] | None) -> _ScreeningContext | None:
    """Classify the surviving words without relying on an earlier published decision."""
    if cue and cue[1] in ("automated_assistant", "screening_availability", "screening_before_connection"):
        return "screening"
    # The public screener_phrase reason also covers a bare name request.
    if cue == ("screener", "screener_phrase") and _SCREENING_DECLARATION.search(words):
        return "screening"
    if _SCREENING_FOLLOWUP.fullmatch(words):
        return "message"
    if cue and cue[0] == "human":
        return None
    unreported = _CONVERSATION.sub(" ", _REPORTED_ACTION.sub(" ", words))
    if _MAILBOX_TAKEOVER.search(unreported):
        return "mailbox"
    if cue and cue[0] == "voicemail":
        return "message"
    return None


def _mailbox(text: str, words: str) -> bool:
    # A missed-call apology is a weak cue. Only use it as a complete
    # opening, never as one clause of a caller's longer reply.
    if re.fullmatch(_GREETING + r"(?:sorry )?(?:i|we) missed your call", words):
        return True
    unreported = _REPORTED_ACTION.sub(" ", words)
    if mailbox_greeting(unreported) or _MAILBOX.search(unreported) or _UNAVAILABLE.fullmatch(words):
        return True
    if re.fullmatch(
        _GREETING + r"(?:sorry )?(?:im |i am |were |we are )?(?:currently )?"
        r"away from (?:my|the|our) (?:desk|phone|office)(?: right now| at the moment)?", words
    ):
        return True
    if re.search(r"\bleave (?:me |us )?your (?:full |first )?name\b", unreported):
        if _PURPOSE.search(words) or re.search(r"\breason (?:youre|you are) calling\b", words):
            return True
    if _MESSAGE.search(words):
        return True
    for clause in re.split(r"[.!?,;:]", text):
        phrase = _normalize(clause)
        # Punctuation can separate a reported action from a new instruction.
        if _MESSAGE.match(phrase) or _MAILBOX.match(phrase):
            return True
        if _UNAVAILABLE.fullmatch(phrase) and (words.endswith(phrase) or _PURPOSE.search(words)):
            return True
    return False


_HELP = re.compile(
    r"\b(?:how (?:can|may) i (?:help|assist|be of assistance)|(?:can|may) i (?:help|assist) you|"
    r"what can i do for you)\b"
)
_REPLY = re.compile(
    r"\b(?:can you hear me|i can hear you|im listening|i can talk|thats me|youve got me|"
    r"(?:im|i am|were|we are) (?:calling (?:you )?back|returning your call)|"
    r"(?:who is|whos|who may i ask is) calling|who am i speaking (?:to|with)|whats up)\b"
)
_INTRO = re.compile(
    _GREETING + r"(?:(?:this is|im|i am|its) ([a-z]+)(?: speaking)?|([a-z]+) (?:speaking|here))"
)
_NON_NAMES = {
    "a", "an", "the", "not", "it", "busy", "unavailable", "sorry", "still", "nobody",
    "away", "out", "offline", "closed", "voicemail", "mailbox", "recording", "assistant",
}


def _named_intro(text: str, words: str) -> bool:
    # Check original casing only in the name slot. Lowercased ASR can lose
    # this evidence, which is safer than accepting an arbitrary predicate.
    intro = _INTRO.fullmatch(words)
    if not intro:
        return False
    group = 1 if intro[1] else 2
    index = words[:intro.start(group)].count(" ")
    return intro[group] not in _NON_NAMES and _WORD.findall(text)[index].istitle()


def _cue(text: str, words: str) -> tuple[_Label, str] | None:
    machine = _machine_phrase(text, words)
    if machine:
        return machine
    if _POLITE_IDENTITY.search(words):
        return "uncertain", "caller_identification"
    if _CALL_MANAGEMENT.search(words):
        return "uncertain", "call_management"
    if discussing_messages_or_plans(words):
        return "human", "conversational_reply"
    tail = missed_call_tail(words)
    if tail is not None and not _REPLY.search(words):
        if re.fullmatch(r"earlier|yesterday|last \w+", tail):
            return "human", "conversational_reply"
        return "uncertain", "possible_missed_call"
    offer = _HELP.search(words)
    # A named handoff can accompany an offer of help in the same turn.
    intro = words[:offer.start()].strip() if offer else words
    if _named_intro(text, intro):
        return "human", "greeting_with_name"
    if offer:
        return "human", "offer_to_help"
    # The legacy name rule would accept any word following "this is".
    cue = _transcript_cue(text)
    if cue is not None and cue[1] == "greeting_with_question":
        return cue
    if (_REPLY.search(words)
            or re.fullmatch(_GREETING + r"(?:go ahead|speaking|im here|this is me|can i take a message)", words)):
        return "human", "conversational_reply"
    if words.startswith(("youve reached ", "you have reached ")):
        return "voicemail", "possible_mailbox_intro"
    return None


def _machine_evidence(words: str, model: Model | None = None) -> tuple[tuple[_Label, str] | None, bool]:
    """Only consulted for uncued text. Weaker matches can veto a pickup."""
    words = " ".join(_CONVERSATION.sub(" ", _REPORTED_ACTION.sub(" ", words)).split())
    hint = machine_hint(words, model)
    if hint.label and hint.label_margin >= _MACHINE_MARGIN:
        return (hint.label, "text_classifier"), True
    if hint.risk_margin >= _MACHINE_MARGIN:
        # Strong evidence against a human can contradict an earlier pickup
        # even if the two machine classes are too close to choose.
        return ("uncertain", "possible_machine"), True
    risk = re.search(
        r"\b(?:voice ?mail|mailbox|answering machine|recording|automated|unavailable|assistant|call screening|"
        r"(?:leave|record) (?:a|your) message|(?:im|i am|were|we are) away|away from|"
        r"out of the office|closed (?:until|for))\b", words
    )
    return None, hint.risk_margin >= _CAUTION_MARGIN or risk is not None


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
        self._speech_ms = 0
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

    def _effective_turns(self) -> tuple[list[_Utterance], bool]:
        # Rebuild the context from surviving revisions. Uncued filler does
        # not identify a new speaker, and an offer alone cannot prove handoff.
        turns = []
        assistant = False
        context: Literal["screener", "holding", "greeted", "voicemail"] | None = None
        for turn in self._utterances.values():
            if not turn.word_count and turn.cue is None:
                continue
            # ASR can put the identity request and availability check in
            # adjacent turns. Recompute after revisions to either half.
            if (turns and turn.screening_part and turns[-1].screening_part
                    and turn.screening_part != turns[-1].screening_part):
                turn = replace(turn, final=turn.final and turns[-1].final,
                               cue=("screener", "screening_availability"), screening_part=None,
                               screening_context="screening")
            # Only a later turn can answer a hold. A greeting in the hold
            # request itself can otherwise match the generic question rule.
            screened = context in ("screener", "holding")
            if screened and turn.handoff == "hold" and turn.cue == ("human", "greeting_with_question"):
                turn = replace(turn, cue=None)
            if context == "holding":
                if turn.handoff == "echo":
                    continue
                if turn.handoff == "greeting":
                    cue = ("human", "greeting_after_screener_hold") if turn.final else None
                    turn = replace(turn, cue=cue, screening_context=None)
                elif turn.greeting and turn.cue == ("voicemail", "voicemail_phrase"):
                    # The greeting continued into a recording instruction.
                    turn = replace(turn, screening_context="mailbox")
            # A bare greeting can still be the screener speaking. Keep the
            # distinction between its message offer and a mailbox takeover.
            if screened or context == "greeted":
                if turn.screening_context == "mailbox":
                    turn = replace(turn, cue=("voicemail", "voicemail_phrase"))
                elif turn.screening_context == "message":
                    turn = replace(turn, cue=_TAKING_MESSAGE)
                    context = "screener"
            elif context == "voicemail" and turn.cue == ("screener", "identity_and_purpose"):
                # A mailbox can ask for a name and reason in a separate turn.
                continue
            if turn.cue:
                label, reason = turn.cue
                if assistant and reason == "offer_to_help":
                    continue
                if label == "human":
                    context = "greeted" if reason == "greeting_after_screener_hold" else None
                elif turn.final and turn.screening_context == "screening":
                    context = "screener"
                elif turn.final and reason == "voicemail_phrase":
                    context = "voicemail"
                if reason in ("automated_assistant", "call_management"):
                    assistant = True
                elif label in ("human", "voicemail"):
                    assistant = False
            if context == "screener" and turn.final and turn.handoff == "hold":
                context = "holding"
            turns.append(turn)
        return turns, context in ("screener", "holding")

    def _resolve(self, t_ms: int, *, cutoff: bool = False) -> Decision | None:
        # During loss or at cutoff, look past weak turns. A possible handoff
        # prevents us from reviving an earlier automated answer.
        pickup = False
        mailbox = False
        screening = False
        unconfirmed = False
        turns, _ = self._effective_turns()
        for turn in reversed(turns):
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
                screening |= reason == "screening_availability"
                mailbox |= label == "voicemail" and reason != "possible_mailbox_intro"
                continue
            if screening and label == "human":
                return self._publish("uncertain", "possible_screening", t_ms, commit=cutoff)
            if mailbox and label == "human":
                return self._publish("uncertain", "possible_mailbox", t_ms, commit=cutoff)
            if pickup and label != "human":
                return self._publish("uncertain", "possible_pickup", t_ms, commit=cutoff)
            return self._publish(label, reason, t_ms, commit=cutoff)

        if self._lost:
            return self._publish("uncertain", "stream_loss", t_ms, commit=cutoff)
        if unconfirmed:
            return self._publish("uncertain", "unconfirmed_cue", t_ms, commit=cutoff)
        # Only reached if no surviving turn has a cue. Audio alone cannot
        # prove a pickup, and a pause cannot displace a machine indication.
        if (turns and self._heard_speech and self._speech_ms <= _MAX_PICKUP_MS
                and self._quiet_ms >= _PAUSE_MS
                and sum(turn.word_count for turn in turns) <= _MAX_PICKUP_WORDS
                and all(turn.final and not turn.machine_risk for turn in turns)):
            return self._publish("human", "short_speech_then_pause", t_ms, commit=cutoff)
        if not self._heard_speech and self._quiet_ms >= self._config.silence_ms and not turns:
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
        count = len(words.split()) if any(c.isalpha() for c in words) else 0
        risk = False
        if count and cue is None:
            # A bare availability check can score highly as a screener.
            # Keep it as a fragment without displacing a confirmed mailbox.
            if availability_only(words):
                risk = True
            else:
                cue, risk = _machine_evidence(words, self._config._model)
        machine = cue is not None and cue[0] in ("voicemail", "screener")
        greeting = words.partition(" ")[0] in ("hi", "hello", "hey", "yes")
        self._utterances[key] = _Utterance(
            revision, is_final, count, risk, greeting, _handoff_cue(remaining, words, prompts),
            _screening_context(words, cue), cue, None if machine else _screening_part(words),
        )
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
            _, screened = self._effective_turns()
            if screened:
                return self._publish(*_TAKING_MESSAGE, t_ms, commit=True)
            return self._publish("voicemail", "beep_after_speech", t_ms, commit=True)

        if is_active_frame(frame):
            self._speech_ms += FRAME_MS
            self._active_frames = 1 if missing else self._active_frames + 1
            self._heard_speech |= self._active_frames >= 2
            previous_quiet = self._quiet_ms
            self._quiet_ms = 0
            if not previous_quiet:
                return None
        else:
            self._active_frames = 0
            before = self._quiet_ms
            self._quiet_ms += FRAME_MS
            threshold = _PAUSE_MS if self._heard_speech else self._config.silence_ms
            if not (before < threshold <= self._quiet_ms):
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
