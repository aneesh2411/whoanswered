# Evaluate private calls locally

Use Python 3.12+ on a company machine. The harness uses only the standard
library and makes no network calls. Keep **calls, audio, hashes, keys, models,
predictions and reports outside every Git checkout** on private local storage.
The example calls and predictions in this repository are entirely made up.

## Try it from a checkout

These Bash commands create a fresh directory for synthetic outputs. Use an
access-controlled local directory for real work.

```bash
out=$(mktemp -d)
calls=(examples/private-calls.jsonl --dev-from 2026-02-01 --test-from 2026-03-01)
python -m whoanswered.private_eval split "${calls[@]}"
python -m whoanswered.private_eval train "${calls[@]}" --out "$out/model.json"
python -m whoanswered.private_eval score "${calls[@]}" --cutoffs 2000 5000 \
  --model "$out/model.json" --external examples/private-predictions.jsonl \
  --provider --report "$out/report.json"
```

The [sample](../examples/private-calls.jsonl) has six train calls, six dev calls
and two locked calls. Only the demo dev calls have provider and external results.
After installation you can run the module from elsewhere with your own paths.

## Call JSONL schema

Use one UTF-8 JSON object per line. This single invented record is expanded for
readability. Remove the optional audio field to use transcript timing instead.

```json
{
  "call_id": "sample-a",
  "label": "human",
  "date": "2026-02-15",
  "phone_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "transcripts": [
    {"utterance_id": "a", "start_ms": 210, "end_ms": 510, "t_ms": 550, "text": "The blue", "is_final": false, "revision": 0},
    {"utterance_id": "a", "start_ms": 210, "end_ms": 900, "t_ms": 990, "text": "The blue van is here.", "is_final": true, "revision": 1}
  ],
  "audio_path": "media/sample-a.ulaw",
  "playback": [
    {"event": "start", "t_ms": 0, "prompt_text": "Welcome to the depot"},
    {"event": "end", "t_ms": 420}
  ],
  "provider_amd": {"label": "human", "t_ms": 1200}
}
```

| Field | Meaning |
| --- | --- |
| `call_id` | Unique nonempty opaque string. Avoid names and phone numbers. |
| `label` | Ground truth, one of `human`, `voicemail`, `screener`, `silence`, `other`. Use `other` for known answers outside the first four classes. Exclude unlabelled calls. |
| `date` | Answer date, `YYYY-MM-DD`. Use one time zone consistently. |
| `phone_hash` | 64 hexadecimal characters. Compute locally using HMAC-SHA256 of the consistently normalized number with a stable private key. Keep the key separate. A plain number hash is easy to enumerate. |
| `transcripts` | Array of far-side updates, possibly empty. Each requires a nonempty string `utterance_id`, integer `start_ms`, `end_ms`, string `text`, boolean `is_final` and nonnegative integer `revision`. Optional `t_ms` is arrival time, defaulting to `end_ms`. Require `0 <= start_ms <= end_ms <= t_ms`. |
| `audio_path` | Optional absolute path or path relative to the JSONL file. Raw, mono 8 kHz G.711 mu-law from answer, with no container header. |
| `playback` | Optional array of local `start` and `end` events with `t_ms`. Supply optional `prompt_text` on start. V2 uses it for echo filtering. |
| `provider_amd` | Optional provider answering machine detection result, normalized locally to a prediction object. |

All times are nonnegative integer milliseconds from answer. Keep metadata out
of transcript text, prompt text and utterance IDs.

For `--external`, supply [prediction JSONL](../examples/private-predictions.jsonl)
with one object like `{"call_id":"sample-a","label":"human","t_ms":980}` per call.
A provider object omits `call_id`. Prediction labels include the five truth
labels plus `uncertain`. Omit `t_ms` or use null for unknown decision time.
Duplicate IDs fail validation. Each requested source must cover every selected
call. Extra external calls are ignored after validation. External and provider
answers are fixed operating points, so check their times before comparing
them with a shorter cutoff.

## Split and lock

Supply the **same complete snapshot and date boundaries** to all commands.
For each hash, use its latest call date. Before `--dev-from` the whole group
goes to train. From that date up to but excluding `--test-from` it goes to
dev. From `--test-from` onward it goes to locked-test. All calls for one
number stay together, even across a boundary. Earlier calls may move forward.
Adding data can move a group, so freeze the snapshot before training and keep
the model, split dates and snapshot together.

`split` prints only call and number counts. `score` defaults to dev and also
accepts `--split train`. Choose settings on dev. After freezing them, explicitly
request a locked evaluation.

```bash
python -m whoanswered.private_eval score "${calls[@]}" --model "$out/model.json" \
  --split locked-test --unlock-test --cutoffs 5000
```

The flag prevents accidental scoring. It cannot prevent someone with the source
data from changing boundaries or repeatedly examining the test set.

## Replay and scoring

Replay passes only far-side updates, playback and frames to a fresh session.
The scorer joins truth after predictions. It processes arrivals through each
inclusive cutoff (default 5,000 ms). Frames precede playback, then transcript
updates on ties. Within each stream ties preserve file order. Only increasing
revisions for an utterance are delivered, even after a final.

* With audio, a 160-byte frame arrives every 20 ms. Early EOF or a partial
  frame sends a stop at the missing frame. An unreadable path fails the run.
* Without audio, **activity timing is derived from transcript times**. For
  updates available by that cutoff, any frame overlapping a speech interval
  is active. The rest are synthetic quiet. Revisions cannot erase past
  activity. Missing or late transcripts can create false silence. This
  approximation cannot test beep detection, stream loss or real speech energy.
  Reports count both sources and flag derived timing.

`rules@MS` runs the existing `TranscriptCueDetector`, which commits on the
first qualifying final and ignores playback. `v2@MS` runs stock V2.
`--model` adds `model@MS` with the same V2 rules and local weights.
`--external` and `--provider` each add one comparison on the same calls.

* Confusion rows are truth, columns predictions. Per-class totals separate
  correct, abstained and wrong labels. Abstentions reduce accuracy for every
  class, including `other`, which the built-in detectors cannot emit.
* Machine means voicemail or screener. Directional errors use all true humans
  or all true machines respectively. Rates include numerator and denominator
  and are null for an empty denominator.
* Decision time measures final commitment from answer, including a V2
  commitment to uncertainty. Uncommitted rules and unknown external times
  count as missing. The median covers timed calls only.
* In `A vs B`, a win means only A was correct, a loss means only B was correct.
  Both correct and neither correct are separate tie counts.

## Local model and output safety

`train` uses train calls only. It takes the latest revision per utterance
through `--cutoff` (default 5,000 ms), removes matching prompt runs and joins
surviving final text into one example per call. It needs at least one nonempty
example for each of human, voicemail and screener. It skips silence and other.
Call-level labels can be noisy when a recording hands off to a person.
The [small text model](revisable.md#machine-evidence-and-ordinary-pickups) fits
only these examples. To load the saved JSON in an application, use
`V2Detector(model_path=path).start()`. Omitting the path keeps packaged weights.
**Model vocabulary contains private words and phrases.**

By default stdout contains aggregate JSON only. `--report PATH` also saves
those aggregates. Only `--details PATH` writes per-call JSONL containing
`call_id`, `truth` and each run's label and time under `predictions`.
Neither output includes transcripts or hashes. All named outputs require new
files in existing directories outside Git. The harness checks resolved paths
and linked worktrees, rejects overwrites and requests owner-only file permissions
on POSIX. Use trusted local directories and restrictive access controls.

Prefer **`--report PATH`** for a guarded report on every platform. Direct shell
redirection of stdout to a regular file is also checked on Linux with procfs
and on macOS using Python's `fcntl.F_GETPATH`. The harness verifies the path identifies
the open file before checking the Git location. On macOS an unavailable or
failed lookup stops output. Other platforms may lack this redirect check.
The shell can create or truncate a file before the harness runs. Pipes, logs,
synchronization and backups are outside the harness's control.
