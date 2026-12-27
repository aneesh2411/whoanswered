# Revisable decisions

Opt in with `whoanswered.revisable`. The default detector and replay CLI are unchanged.
All published results use authored synthetic inputs only. Real phone audio and real
ASR have had only light exploratory testing. These numbers cannot establish real-call
accuracy. The original v4 examples and rules were written together. A separate
pickup experiment below uses a frozen synthetic test split.

**Start with a 5-second cutoff (4–6 seconds).** Keep feeding observations until
the deadline. A later decision gives a recording time to continue after a
human-sounding opening. It also delays the answer, and a short unfamiliar
recording can still be called human. The cutoff is caller-selected. Existing
replay defaults and the v4 scoring deadline remain unchanged.

```python
from whoanswered.revisable import V2Detector

call = V2Detector(echo_tail_ms=300, silence_ms=1000, gap_tolerance_ms=40).start()
call.feed_transcript("Record your name for the host.", t_ms=450, is_final=True)
assert call.decision().label == "screener"
call.feed_transcript("Hi, this is Kit.", t_ms=1200, is_final=True)
assert call.decision().state == "provisional"
assert call.finalize(5000).label == "human"
```

## Session rules

Feed in answer-relative arrival order. Read `decision()` or use the update returned
when the label, state or reason changes. Each immutable `Decision(label, state,
t_ms, reason)` replaces the last. Start at provisional `uncertain` at 0 ms.

* Both interim and final transcripts count immediately. The last utterance with
  a recognized cue wins, in order of first arrival. An uncued new turn leaves
  earlier cues in place. A correction replaces the entire turn, even with empty
  text. For a given `utterance_id`, accept unnumbered updates in arrival order
  until a numbered `revision`, then require strictly increasing numbers.
  Without IDs, interims share one turn through the next final. Use IDs for late
  corrections. Legacy `final=` works in place of `is_final=`.
* Supply `prompt_text` to `feed_playback("start", t_ms=..., prompt_text=...)`,
  then call `feed_playback("end", t_ms=...)`. Remove contiguous runs of at least
  three prompt words during playback and through the inclusive 300 ms tail.
  Matching folds case, ignores apostrophes and splits punctuation. Score the
  remaining words, including short replies. A changed question can retain its
  shared human greeting context. Unknown prompts remove nothing. Echoes still
  advance the revision.

### English phrase rules

* A request for identity or purpose before connecting, or so the recipient
  can decide whether to answer, takes priority over wording about a beep.
  Asking for a number to return the call can still indicate voicemail.
* An identity request paired with a promise to check the recipient's
  availability indicates screening. V2 checks the same turn and adjacent
  turns in either order. It recomputes pairs on revision and requires both
  halves to be final to commit the combined cue. A turn already classified
  as voicemail or screening cannot supply either half. An isolated promise
  to check availability blocks a pause-based human pickup and leaves a
  confirmed mailbox in place. A completed pair establishes screening
  once both turns are final.
* V2 checks for personal absence announcements, business closures, busy
  lines, carrier status messages, informal recording prompts and callback
  instructions. A message instruction can replace a human-sounding
  introduction. A conversation about an earlier message or a proposed
  meeting can still indicate a person. English patterns cannot reliably
  distinguish a live receptionist from a recorded announcement.
* V2 reports `screener` when an assistant announces that it is screening
  this call. A polite request like “Could you tell me who's calling?” alone
  yields `uncertain`. The direct question “Who's calling?” remains a human cue.
* A polite request to leave a message can indicate voicemail. A request to
  relay a message for someone else is ambiguous. A warning against leaving
  a message does not cancel an explicit full-mailbox announcement.
* An automated assistant's self-introduction sets the context for later generic
  offers of help, including prefaced offers and those after uncued filler.
  V2 rebuilds this context from the surviving turns on every revision. A named
  pickup, a separate conversational reply or a mailbox takeover can supersede it.
  Simply describing handling calls for someone else yields `uncertain`.
  A team affiliation or a report about an automated system is insufficient
  evidence of a screening role.
* A name-only pickup requires a plausible capitalized name in a short
  introduction. This conservative rule can miss names in lowercase ASR.
  A missed-call apology ending in “this time” or “right now” can indicate
  voicemail. A daypart like “this afternoon” is ambiguous and yields
  `uncertain`. Explicit past reports such as “yesterday” and live replies
  such as “I'm calling back” can still indicate a person.
* These English heuristics cannot identify a change of speaker directly.
  They may miss a handoff when a real person offers help without introducing
  themselves. Capitalization can also make an ordinary word look like a name.

### When a screener takes a message

After confirmed screening, the screener can report that the recipient
is unavailable, invite the caller to leave a message or mention a tone.
In these cases V2 keeps the label `screener`. Watch
for `reason == "screener_taking_message"` even if the label did not change.
It identifies the screener's response and does not guarantee that recording
has started. This synthetic example checks both decisions.

```python
from whoanswered import V2Detector

call = V2Detector().start()
call.feed_transcript("Who is calling? I'll check if they can talk.", t_ms=1200, is_final=True)
call.feed_transcript("They can't answer. Please leave a message.", t_ms=3200, is_final=True)
assert call.decision().reason == "screener_taking_message"
result = call.finalize(5000)
assert (result.label, result.reason) == ("screener", "screener_taking_message")
```

* Screening requires final evidence of an automated assistant, an explicit
  screening announcement, or a request for identity or purpose tied to
  checking availability, connecting the call or deciding whether to answer.
  Both halves of a split prompt must be final.
* A bare name or purpose request can produce `screener` on its own, but
  cannot keep that label through a later mailbox instruction. Interims and
  `text_classifier` guesses also cannot establish screening. Mailboxes
  and screeners share much of the same vocabulary.
* An explicit mailbox takeover changes the label to `voicemail`. After
  screening, “you've reached…”, a voicemail or mailbox announcement,
  call forwarding, “record your message” or a first-person absence greeting
  such as “I can't come to the phone” indicate a takeover. A later generic
  message offer then stays with the mailbox.
* V2 rebuilds this context in turn order after echo removal and on every
  correction. Retracting the screening turn lets later mailbox instructions
  count as voicemail again. A human handoff ends the screening context.
  An interim offer can change the live reason, but only a final offer
  supplies that reason at cutoff.
* Without prior screening, mailbox instructions take precedence over a
  generic name and purpose request in the same or a later turn. Asking
  for a name **before connecting** or **to check availability** still
  indicates screening.

### When a person picks up after a hold

After confirmed screening, a final request to hold followed by a separate
final greeting produces `human` with reason `greeting_after_screener_hold`.
The hold request can share the screening turn. The greeting must come
later and stand alone. This synthetic example shows the live update and
the committed result.

```python
from whoanswered import V2Detector

call = V2Detector().start()
call.feed_transcript("I'm the automated receptionist. Please hold.", t_ms=1200, is_final=True)
call.feed_transcript("Hello, hello?", t_ms=3100, is_final=True)
assert call.decision().reason == "greeting_after_screener_hold"
assert call.decision().state == "provisional"
assert call.finalize(5000).label == "human"
```

* Hold requests include “please stay on the line”, “please hold” and
  “one moment while I check”. The greeting can contain one to three
  words drawn from “hello”, “hi” and “hey”. Case and punctuation do
  not matter. Without a hold, the existing rules still apply. A single
  “Hello?” after screening can still yield `uncertain` at cutoff.
* An interim greeting leaves the handoff unconfirmed. If it is still
  interim at cutoff, V2 can return `uncertain` with `possible_pickup`.
  Corrections and retractions rebuild the sequence in original turn order.
  In addition to normal echo filtering, an exact short prompt match during
  playback or its tail cannot supply the hold or the greeting.
* If a later turn reports that the recipient is unavailable or offers
  to take a message, V2 revises the greeting to `screener` with reason
  `screener_taking_message`. A greeting that continues into a mailbox
  instruction or is followed by an explicit mailbox takeover still
  yields `voicemail`. With no further evidence the greeting stays `human`.

### Machine evidence and ordinary pickups

Phrase rules take priority for each turn. For uncued words, a small
[naive Bayes model](../whoanswered/_pickup.py) uses word unigrams and bigrams
and character four-grams within words. It trains locally on first use from
[150 packaged synthetic phrases](../whoanswered/pickup_phrases.json), 50 per
class, including recordings that start conversationally. The model uses binary
term counts, add-one smoothing, equal priors and a 0.2 weight for character
features. It never trains on caller text.

V2 discounts specific reports of past or personal actions, such as “I checked
my voicemail”, while retaining other instructions in the same turn. Possessives
and polite wording alone do not exempt a turn from scoring.

A machine label needs a log-score lead of at least 4.5 over **both** alternatives.
To decide whether a human pickup is safe, V2 uses
`max(voicemail, screener) - human`. A lead of 2.75 or more blocks a pause-based
pickup even when the machine scores tie. Weak machine wording can also block it.
At 4.5 or more above human, an ambiguous split between the machines produces an
explicit `uncertain` cue that can supersede an earlier introduction. These
thresholds are heuristics. A human score alone cannot identify a pickup.

With no surviving phrase cue or machine warning, V2 reports provisional
`human` when **all** of the following hold.

* The stream is healthy. At least two consecutive active frames were heard,
  with at most 1,600 ms of activity in total.
* The surviving non-echo turns are final and contain 1–12 words in total.
* At least 800 ms of quiet frames have arrived since the last activity.
  Elapsed time without frames adds no evidence.

Resumed activity withdraws this provisional pickup. Revisions replace the
turn's evidence, and a later mailbox or screener cue can take over. Long
uncued speech and speech without a transcript remain uncertain. An actual
beep after speech still has its own rule.

### Audio and loss

Feed 160-byte 8 kHz mu-law frames via `feed_audio(frame, t_ms=..., stream_ok=True)`.
Anchor at the first arrival. Ignore repeated or older frame times. Allow up to
`gap_tolerance_ms` (default 40 ms) beyond the normal 20 ms between arrivals
and the same allowance after the last frame ends (its time plus 20 ms) to cutoff. Only received quiet frames
add 20 ms each. A missing whole frame breaks a tone or activity run.

After 1,000 ms of quiet with no surviving words, report provisional `silence`.
One active frame resets the quiet count. Two consecutive active frames rule
out silence for this session. A `start` event declares audio expected, so no
frames by cutoff counts as loss. Transcript-only producers can omit `start`.

A longer gap, `stop` or `stream_ok=False` disables audio evidence for the rest
of the session. Withdraw silence, interims and name-only human greetings
immediately. In `dropped-human` the introduction could be a recording and the
lost audio could hide its continuation. Final questions, conversational replies,
screener requests and mailbox instructions remain eligible before or after loss.

### Commitment

* **Before cutoff**, only a [verified beep after speech](v3-signals.md#tone-detection)
  or `call_completed` commits. At the observed end of the beep, commit
  `screener` with `screener_taking_message` if final screening evidence
  still applies. A tone can be part of the screener's recording flow.
  Otherwise commit `voicemail` with `beep_after_speech`. Call completion
  commits uncertainty. Transcript cues alone stay provisional.
* **At cutoff**, deliver all inputs through the deadline, then call
  `finalize(cutoff_ms)` or send `cutoff`. Search newest turn first for an eligible
  final cue. Skip interims. A final “you've reached” introduction counts
  as a mailbox takeover after confirmed screening, including after a
  greeting following a hold. Otherwise it is weak.
  Never restore a replaced revision. A later possible pickup (human cue or
  uncued greeting) blocks an older screener or mailbox. A later interim voicemail instruction
  or an unconfirmed identity and availability pair blocks an older human. Commit `uncertain` on those conflicts. Otherwise use
  the eligible final cue, then the short pickup or healthy silence rule, then
  uncertainty. All commitments
  are immutable, including their time and reason.

## Pickup experiment at 5,000 ms

Run `python -m fixtures.evaluate_pickups dev` or
`python -m fixtures.evaluate_pickups test` from the checkout. Each line in
[the scripts](../fixtures/pickups) gives the expected class followed by
`[start_ms, end_ms, text]` turns. Replay sends synthetic activity during each
turn, quiet elsewhere and final text at the turn end. Timing is scripted.
The audio proxy does not reproduce the spoken words or real ASR errors.

The [60-case test split](../fixtures/pickups/test.jsonl) was authored and
hash-pinned before the original pickup work. The same author wrote the synthetic
sets. The review follow-up came **after** the first test run at `c71b2a6`.
Development used review examples, regression tests and the separate 36-case
dev split. The detector was fixed before rerunning the unchanged test split.
There was no tuning on the test split. Since these cases had already been
scored, the rerun measures changes on previously seen data.

Each cell gives **right / uncertain / wrong** at the same 5-second deadline.

| Test class | Before pickups (`9f09c4c`) | First pickup run (`c71b2a6`) | Review follow-up |
| --- | ---: | ---: | ---: |
| Human | 3 / 17 / 0 | 17 / 3 / 0 | 16 / 4 / 0 |
| Voicemail | 3 / 15 / 2 | 5 / 12 / 3 | 6 / 13 / 1 |
| Screener | 2 / 16 / 2 | 12 / 6 / 2 | 12 / 6 / 2 |
| Total | 8 / 48 / 4 | 34 / 21 / 5 | 34 / 23 / 3 |

Humans labeled machine stayed at **0/20** across all three runs. Machines labeled
human went from **3/40** to **4/40** to **2/40**. In the rerun, the pause rule
still called one mailbox and one screener human. A second screener was labeled
voicemail. One fewer human was recognized and voicemail still had 13 abstentions.
The dev split had 12/12, 10/12 and 10/12 correct respectively, with four
abstentions and no wrong labels.

## Voicemail recall experiment at 5,000 ms

Run `python -m fixtures.evaluate_pickups dev --suite voicemail` or
`python -m fixtures.evaluate_pickups test --suite voicemail`. The
[separate scripts](../fixtures/voicemail) use the same synthetic timing,
activity proxy and scorer as the pickup experiment. Both runs used the
packaged model. The baseline was `0f248db`, before the new greeting rules.

I wrote and hash-pinned the new 60-call test split before development. I
used a separate 45-call dev split and regression examples to tune the rules,
then froze the detector before scoring either version on the test split.
I did not tune on any test split. Both sets have the same author. One
individual turn occurs in both, but no complete call repeats. No new turn
exactly duplicates a packaged training phrase after case folding.

Cells show **right / uncertain / wrong**. Dev scores reflect tuning on
those examples. All numbers are synthetic only.

| Class | Dev before | Dev after | Test before | Test after |
| --- | ---: | ---: | ---: | ---: |
| Human | 9 / 6 / 0 | 15 / 0 / 0 | 14 / 6 / 0 | 16 / 4 / 0 |
| Voicemail | 9 / 10 / 1 | 20 / 0 / 0 | 8 / 10 / 2 | 11 / 8 / 1 |
| Screener | 7 / 1 / 2 | 10 / 0 / 0 | 17 / 1 / 2 | 19 / 1 / 0 |
| Total | 25 / 17 / 3 | 45 / 0 / 0 | 39 / 17 / 4 | 46 / 13 / 1 |

On the new test, humans labeled machine stayed at **0/20** and machines
labeled human fell from **3/40 to 0/40**. The classifier still called a
mailbox asking for identity and contact details a screener. Eight mailbox
abstentions included informal prompts, business closures and an instruction
after a human-sounding opening. Four human replies and an automated
receptionist also drew abstentions.

The earlier pickup test above still scored **34 / 23 / 3**, including
two machines labeled human and only **6/20** mailboxes correct. Its dev
split now has 33 correct and three abstentions. The v4 report was unchanged.
The review fixes for missed calls and adjacent turns came after the first
voicemail test run at `faeca40`. Both test sets were rerun unchanged after
freezing these fixes. Counts on both sets and the v4 report stayed the same.
Neither test set was used for tuning. These small authored sets cannot
establish real-call accuracy.

## Screening regression cases

Run `python -m unittest tests.test_screening` to check the [eight synthetic
scripts](../fixtures/screening/dev.jsonl) and streaming regressions. The
scripts are development examples, separate from both 60-call tests. Against
`cfa7379`, both 5,000 ms test reports and the 2,000 ms v4 report stayed
byte-for-byte identical. Pickups scored **34 / 23 / 3** and voicemail
**46 / 13 / 1** (right / uncertain / wrong). The v4 `screen-mailbox`
case still switches to voicemail on the recording instruction.

## Reproduce the 30 v4 cases at 2,000 ms

Run `python -m fixtures.generate_v4` to regenerate [the scripts](../fixtures/v4/cases.jsonl)
and `python -m fixtures.evaluate_v4` for JSON with per-case traces. Audio runs give
an end time and a signal type. Replay expands them into activity proxies, quiet,
a tone, flagged quiet or missing frames, before same-time transcript and playback
events. Legacy detectors receive only supported inputs. Labels and timing
annotations stay with the scorer.

| Detector | Macro-F1 | Premature | Recovery | Median stable, all | Median stable, decidable | Median commit (count) | Never stable-correct | False abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 audio | 0.209 | 12/30 | 1/11 | never | never | 720 ms (12) | 21/30 | 13/19 |
| Transcript cues | 0.389 | 11/30 | 2/11 | 2,000 ms | never | 700 ms (17) | 14/30 | 5/19 |
| Revisable v2 | 0.911 | 0/30 | 10/11 | 1,490 ms | 1,000 ms | 2,000 ms (30) | 3/30 | 0/19 |

**V2's 0/30 premature commitments mostly reflect its wait policy.** It committed
29 times at cutoff. Only the beep led to an earlier commitment (1,480 ms).
Median commit time includes actual commitments, including committed uncertainty.
Legacy abstentions remain uncommitted and are excluded from that median.

Macro-F1 averages final F1 across all five labels. Predicting `uncertain` on a
decidable case is a miss and a false abstention. Premature means committing
before the authored earliest safe time (`safe_ms`, including shared openings)
or committing incorrectly before cutoff. Recovery measures correct final labels
without commitment before `contradiction_ms` on a fixed set of annotated cases.
It gives credit for staying open even if the detector avoided the initial mistake.

Stable time starts at the first observed label in the final uninterrupted correct
run, including provisional labels. If uncertainty never changed, use the explicit
commitment or the scoring deadline. A withdrawal back to uncertainty counts at
withdrawal. Misses rank at infinity and appear by ID in the JSON.

The original v4 cases had no held-out split. Their inputs and expected labels
are unchanged. Macro-F1 rose from 0.892 at `c71b2a6` to 0.911. The new risk
calculation kept `bare-question` uncertain. V2 still called `bare-hello` and
`bare-wait` human where v4 expects uncertainty, and kept `screener` on
`screen-informal-pickup`.
