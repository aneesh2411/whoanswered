# Revisable decisions

Opt in with `whoanswered.revisable`. The default detector and replay CLI are unchanged.
All published results use authored synthetic inputs only. Real phone audio and real
ASR have had only light exploratory testing. These numbers cannot establish real-call
accuracy. The rules and examples were developed together, with no held-out split.

```python
from whoanswered.revisable import V2Detector

call = V2Detector(echo_tail_ms=300, silence_ms=1000, gap_tolerance_ms=40).start()
call.feed_transcript("Record your name for the host.", t_ms=450, is_final=True)
assert call.decision().label == "screener"
call.feed_transcript("Hi, this is Kit.", t_ms=1200, is_final=True)
assert call.decision().state == "provisional"
assert call.finalize(2000).label == "human"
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
  the eligible final cue, then healthy silence, then uncertainty. All commitments
  are immutable, including their time and reason.

## Reproduce the 30 v4 cases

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
| Revisable v2 | 0.923 | 0/30 | 10/11 | 1,540 ms | 1,000 ms | 2,000 ms (30) | 2/30 | 1/19 |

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

The phrase rules and tests were written together with no held-out split.
The new synthetic wording and counterexamples in
[the regression tests](../tests/test_revisable.py) are outside the 30 v4 cases.
The v4 scores were unchanged after both phrase revisions. The table does not
measure generalization to the new wording or unseen calls.
V2 kept `screener` on `screen-informal-pickup` and abstained on `indirect-mailbox`.
Neither follow-up matched its limited phrase rules.
