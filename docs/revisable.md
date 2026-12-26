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
* An automated assistant's self-introduction sets the context for later generic
  offers of help, including prefaced offers and those after uncued filler.
  V2 rebuilds this context from the surviving turns on every revision. A named
  pickup, a separate conversational reply or a mailbox cue can supersede it.
  Simply describing handling calls for someone else yields `uncertain`.
  A team affiliation or a report about an automated system is insufficient
  evidence of a screening role.
* A name-only pickup requires a plausible capitalized name in a short
  introduction. This conservative rule can miss names in lowercase ASR.
  A missed-call apology alone can suggest voicemail. In a longer turn, V2
  checks for conversational replies or recording instructions instead.
* These English heuristics cannot identify a change of speaker directly.
  They may miss a handoff when a real person offers help without introducing
  themselves. Capitalization can also make an ordinary word look like a name.

### Machine evidence and ordinary pickups

Phrase rules take priority for each turn. For uncued words, a small
[naive Bayes model](../whoanswered/_pickup.py) uses word unigrams and bigrams
and character four-grams within words. It trains locally on first use from
[150 packaged synthetic phrases](../whoanswered/pickup_phrases.json), 50 per
class, including recordings that start conversationally. The model uses binary
term counts, add-one smoothing, equal priors and a 0.2 weight for character
features. It never trains on caller text.

A machine label needs a log-score lead of at least 4.5 over both alternatives.
A lead of 2.75 or more or weak machine wording can block a pickup without
selecting a machine. These margins are heuristics, not probabilities.
Reported or negated actions and some conversational mentions bypass the model.
A human score alone cannot identify a pickup.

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
  or `call_completed` commits. The beep commits voicemail at the observed end.
  Call completion commits uncertainty. Report a screener immediately as provisional.
* **At cutoff**, deliver all inputs through the deadline, then call
  `finalize(cutoff_ms)` or send `cutoff`. Search newest turn first for an eligible
  final cue. Skip interims and weak “you've reached” introductions. Never restore
  a replaced revision. A later possible pickup (human cue or uncued greeting)
  blocks an older screener or mailbox. A later interim voicemail instruction
  blocks an older human. Commit `uncertain` on those conflicts. Otherwise use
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
hash-pinned before tuning. Development used a separate 36-case dev split
and the existing regression tests. The detector, training file and evaluator
were fixed before scoring the test split. No tuning followed those results.
The same author wrote the synthetic sets. This is a small internal check.

| Test class | Right before | Uncertain before | Wrong before | Right after | Uncertain after | Wrong after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Human | 3 | 17 | 0 | 17 | 3 | 0 |
| Voicemail | 3 | 15 | 2 | 5 | 12 | 3 |
| Screener | 2 | 16 | 2 | 12 | 6 | 2 |
| Total | 8 | 48 | 4 | 34 | 21 | 5 |

Both runs used the same scripts and deadline. Before is V2 at `9f09c4c`.
Humans labeled machine stayed at **0/20**. Machines labeled human rose from
**3/40 to 4/40**. The new run called three mailboxes and one screener human,
and called another screener voicemail. Three of the four false human labels
came from the pause rule. One followed a name introduction. Voicemail remains
weak, with 12 abstentions out of 20. The dev split had 12/12, 10/12 and 10/12
correct respectively, with four abstentions and no wrong labels.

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
| Revisable v2 | 0.892 | 0/30 | 10/11 | 1,490 ms | 1,000 ms | 2,000 ms (30) | 4/30 | 0/19 |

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
are unchanged. Macro-F1 fell from 0.923 to 0.892. The model recognized
`indirect-mailbox`, but the pause rule called `bare-hello`, `bare-question`
and `bare-wait` human where v4 expects uncertainty. V2 still kept `screener`
on `screen-informal-pickup`.
