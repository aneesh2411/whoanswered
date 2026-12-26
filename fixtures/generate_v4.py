"""Generate the authored v4 revisable-decision scripts. No recordings or ASR."""

from pathlib import Path

from whoanswered.fixtures import CUTOFF_MS, canonical_jsonl


def transcript(t_ms, text, final=True, uid=None, revision=None):
    event = dict(event="transcript", t_ms=t_ms, text=text, is_final=final)
    if uid is not None:
        event["utterance_id"] = uid
    if revision is not None:
        event["revision"] = revision
    return event


def case(name, label, audio, *events, safe=CUTOFF_MS, contradiction=None):
    # Runs end at the indicated frame time. Fill the rest with quiet frames.
    if not audio or audio[-1][0] < CUTOFF_MS:
        audio = [*audio, (CUTOFF_MS, "quiet")]
    return dict(id=name, audio=audio, events=events, cutoff_ms=CUTOFF_MS,
                expected=label, safe_ms=safe, contradiction_ms=contradiction)


def scenarios():
    short = [(240, "speech")]
    two_turns = [(720, "speech"), (1200, "quiet"), (1720, "speech")]
    interim = transcript(360, "Leave a message by", False, "opening", 1)
    screen = transcript(780, "Before I connect you, record your name.")
    greeting = transcript(400, "Hey, this is Rowan.")
    prompt = "Hi, can you hear me clearly?"
    start = dict(event="start", t_ms=100, prompt_text=prompt)
    end = dict(event="end", t_ms=900)
    intro = transcript(540, "You've reached Alex.")
    return [
        case("revised-human", "human", [(700, "speech")], interim,
             transcript(860, "Hi, can you leave my parcel downstairs?", True, "opening", 2),
             safe=860, contradiction=860),
        case("confirmed-mailbox", "voicemail", [(1100, "speech")], interim,
             transcript(1160, "Leave a message by speaking after the chime.", True, "opening", 2),
             safe=1160),
        case("unfinished-mailbox", "uncertain", short, interim),
        case("screen-pickup", "human", two_turns, screen,
             transcript(1780, "Hello, this is Devon."), safe=1780, contradiction=1780),
        case("screen-mailbox", "voicemail", two_turns, screen,
             transcript(1780, "Record your message once the light flashes."),
             safe=1780, contradiction=1780),
        case("screen-hold", "screener", two_turns, screen,
             transcript(1780, "Checking whether to let you through.")),
        case("screen-only", "screener", [(900, "speech")],
             transcript(980, "Say your name and why you need the studio.")),
        case("recorded-intro", "voicemail", [*short, (1100, "quiet"), (1900, "speech")],
             greeting, transcript(1960, "Leave your message with a time to ring back."),
             safe=1960, contradiction=1960),
        case("recorded-beep", "voicemail", [*short, (1260, "quiet"), (1460, "tone")],
             greeting, safe=1480, contradiction=1480),
        case("short-chirp", "human", [*short, (1260, "quiet"), (1340, "tone")],
             greeting, safe=1360),
        case("echo-tail", "uncertain", [(820, "speech")], start,
             transcript(700, "HI! Can you hear me clearly"), end, transcript(1060, prompt)),
        case("barge-in", "human", [(840, "speech")], start,
             transcript(700, "Hi, can you hear me outside?"), end,
             transcript(1060, prompt), safe=700),
        case("unknown-prompt", "human", [(820, "speech")],
             dict(event="start", t_ms=100), transcript(700, prompt), end, safe=700),
        case("after-tail", "human", [(900, "quiet"), (1520, "speech")],
             start, end, transcript(1580, prompt), safe=1580),
        case("stale-revisions", "human", [(820, "speech")],
             transcript(480, "Speak after the tone for directions.", True, "a", 0),
             transcript(900, "Yes, is this the bike shop?", True, "a", 3),
             transcript(950, "Yes, is this the bike shop?", True, "a", 3),
             transcript(1160, "Leave a message with directions.", True, "a", 2),
             safe=900, contradiction=900),
        case("corrected-to-empty", "uncertain", short,
             transcript(300, "Hi, this is Juno.", True, "a", 1),
             transcript(760, "", True, "a", 2), safe=760, contradiction=760),
        case("quiet", "silence", []),
        case("broken-quiet", "uncertain", [(2000, "broken")], safe=20),
        case("missing", "uncertain", [(2000, "missing")]),
        case("quiet-gap", "uncertain", [(1200, "quiet"), (1280, "missing")],
             safe=1300, contradiction=1300),
        case("dropped-human", "uncertain", [*short, (1000, "quiet"), (2000, "broken")],
             greeting, safe=1020, contradiction=1020),
        case("bare-hello", "uncertain", short, transcript(320, "Hello?")),
        case("bare-question", "uncertain", short, transcript(420, "Who is this?")),
        case("bare-wait", "uncertain", short, transcript(480, "One moment.")),
        case("question-answered", "human", [*short, (820, "quiet"), (1460, "speech")],
             transcript(420, "Who is this?"), transcript(1500, "Oh, I can talk now."), safe=1500),
        case("reached-person", "human", two_turns, intro,
             transcript(1760, "How may I help with the booking?"), safe=1760, contradiction=1760),
        case("reached-mailbox", "voicemail", two_turns, intro,
             transcript(1760, "Tell me the date at the beep."), safe=1760),
        case("reached-alone", "uncertain", [(520, "speech")], intro),
        case("screen-informal-pickup", "human", two_turns, screen,
             transcript(1780, "Oh, it's you! Still coming for lunch?"), safe=1780, contradiction=1780),
        case("indirect-mailbox", "voicemail", [(1400, "speech")],
             transcript(1480, "Speak when the bell rings and I'll ring you back."), safe=1480),
    ]


def generate(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases.jsonl").write_bytes(canonical_jsonl(scenarios()))


if __name__ == "__main__":
    generate(Path(__file__).with_name("v4"))
