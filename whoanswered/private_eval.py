"""Offline evaluation on local JSONL calls. See docs/private-eval.md."""

import argparse
import json
import os
import stat
import sys
from datetime import date
from itertools import combinations
from pathlib import Path
from statistics import median

from . import TranscriptCueDetector, V2Detector
from ._pickup import _LABELS, fit, model_file
from ._private_calls import (
    PREDICTED, SPLITS, TRUTH, Call, InputError, Prediction, read_jsonl, replay, split_calls, training_text,
)
from .scorecard import metric_rate


def _check_location(path: Path) -> None:
    worktree = os.environ.get("GIT_WORK_TREE")
    if worktree and path.is_relative_to(Path(worktree).resolve()):
        raise InputError("refusing output inside a Git working tree")
    # Worktrees and submodules can have a .git file instead of a directory.
    for parent in path.parents:
        marker = parent / ".git"
        # Ignore empty, read-only mount points without any Git metadata.
        if (parent.name == ".git" or marker.is_file() or marker.is_symlink()
                or (marker.is_dir() and (os.access(marker, os.W_OK) or any(marker.iterdir())))):
            raise InputError("refusing output inside a Git working tree")


def _check_stdout(fd: int = 1) -> None:
    """Check direct redirects, skipping pipes, terminals and unlinked capture files."""
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink == 0:
        return
    if sys.platform == "darwin":
        import fcntl

        if not hasattr(fcntl, "F_GETPATH"):
            raise InputError("cannot verify redirected stdout")
        # Darwin's F_GETPATH writes a NUL-terminated path into a MAXPATHLEN buffer.
        raw = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024))
        target = Path(os.fsdecode(raw.split(b"\0", 1)[0]))
        if not target.is_absolute():
            raise InputError("cannot verify redirected stdout")
    else:
        target = Path(f"/proc/self/fd/{fd}")
        if not target.is_file():
            return
    try:
        resolved = target.resolve(strict=True)
        same_file = os.path.samestat(info, resolved.stat())
    except FileNotFoundError:
        if os.fstat(fd).st_nlink == 0:
            return
        raise
    if not same_file:
        raise InputError("cannot verify redirected stdout")
    _check_location(resolved)


def _destination(path: Path) -> Path:
    if path.name in ("", "-", ".", "..", ".git") or path.is_symlink() or path.exists():
        raise InputError("output must be a new local file")
    _check_location(path.absolute())
    resolved = path.parent.resolve(strict=True) / path.name
    _check_location(resolved)
    return resolved


def _write(path: Path, data: str) -> None:
    # Never follow an existing file, including a symlink or hard link.
    target = _destination(path)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(data)


def train(calls: list[Call], cutoff: int, output: Path) -> dict:
    examples = {label: [] for label in _LABELS}
    for call in calls:
        if call.label in examples:
            text = training_text(call.signals, cutoff)
            if text:
                examples[call.label].append(text)
    if not all(examples.values()):
        raise InputError("train needs final words for each of human, voicemail and screener")
    model = model_file(fit(examples))
    _write(output, json.dumps(model, sort_keys=True) + "\n")
    return {"split": "train", "cutoff_ms": cutoff, "calls": len(calls),
            "training_examples": {key: len(values) for key, values in examples.items()}}


def summarize(truth: list[str], predictions: list[Prediction]) -> dict:
    confusion = {label: dict.fromkeys(PREDICTED, 0) for label in TRUTH}
    for label, prediction in zip(truth, predictions, strict=True):
        confusion[label][prediction.label] += 1
    classes = {}
    for label, counts in confusion.items():
        total = sum(counts.values())
        right, uncertain = counts[label], counts["uncertain"]
        classes[label] = dict(total=total, right=right, uncertain=uncertain, wrong=total - right - uncertain)
    machines = ("voicemail", "screener")
    times = [p.t_ms for p in predictions if p.t_ms is not None]
    return {
        "per_class": classes,
        "confusion": confusion,
        "accuracy": metric_rate(sum(c["right"] for c in classes.values()), len(truth)),
        "human_as_machine": metric_rate(sum(confusion["human"][m] for m in machines),
                                        classes["human"]["total"]),
        "machine_as_human": metric_rate(sum(confusion[m]["human"] for m in machines),
                                        sum(classes[m]["total"] for m in machines)),
        "decision_ms": {"median": median(times) if times else None, "timed": len(times),
                        "missing": len(truth) - len(times)},
    }


def paired(truth: list[str], left: list[Prediction], right: list[Prediction]) -> dict:
    wins = losses = both_right = neither = 0
    for label, a, b in zip(truth, left, right, strict=True):
        if a.label == b.label == label:
            both_right += 1
        elif a.label == label:
            wins += 1
        elif b.label == label:
            losses += 1
        else:
            neither += 1
    return dict(wins=wins, losses=losses, both_right=both_right, neither_right=neither, total=len(truth))


def score(calls: list[Call], args: argparse.Namespace) -> dict:
    if not calls:
        raise InputError("selected split has no calls")
    detectors = {"rules": TranscriptCueDetector(), "v2": V2Detector()}
    if args.model:
        detectors["model"] = V2Detector(model_path=args.model)

    runs = {}
    for cutoff in args.cutoffs:
        for name, detector in detectors.items():
            runs[f"{name}@{cutoff}"] = [replay(detector, call.signals, cutoff) for call in calls]
    if args.external:
        external = read_jsonl(args.external, predictions=True)
        if any(call.call_id not in external for call in calls):
            raise InputError("external predictions must cover every selected call")
        runs["external"] = [external[call.call_id] for call in calls]
    if args.provider:
        if any(call.provider is None for call in calls):
            raise InputError("provider AMD must cover every selected call")
        runs["provider"] = [call.provider for call in calls]

    truth = [call.label for call in calls]
    derived = sum(call.signals.audio_path is None for call in calls)
    report = {
        "split": args.split,
        "calls": len(truth),
        "dev_from": args.dev_from.isoformat(),
        "test_from": args.test_from.isoformat(),
        "audio": {"mulaw": len(truth) - derived, "derived": derived},
        "runs": {name: summarize(truth, predictions) for name, predictions in runs.items()},
        "paired": {f"{a} vs {b}": paired(truth, runs[a], runs[b]) for a, b in combinations(runs, 2)},
    }
    if derived:
        report["audio"]["warning"] = "Without audio, activity timing was derived from transcript times."
    if args.details:
        rows = ({"call_id": call.call_id, "truth": call.label,
                 "predictions": {name: run[i]._asdict() for name, run in runs.items()}}
                for i, call in enumerate(calls))
        _write(args.details, "".join(json.dumps(row) + "\n" for row in rows))
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m whoanswered.private_eval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("split", "train", "score"):
        sub = commands.add_parser(name, allow_abbrev=False)
        sub.add_argument("calls", type=Path, help="local call JSONL")
        sub.add_argument("--dev-from", required=True, type=date.fromisoformat, metavar="YYYY-MM-DD")
        sub.add_argument("--test-from", required=True, type=date.fromisoformat, metavar="YYYY-MM-DD")
        if name == "train":
            sub.add_argument("--out", required=True, type=Path, help="new local model JSON outside Git")
            sub.add_argument("--cutoff", type=int, default=5000, help="training window in ms")
        if name == "score":
            sub.add_argument("--split", choices=SPLITS, default="dev")
            sub.add_argument("--unlock-test", action="store_true", help="required with --split locked-test")
            sub.add_argument("--cutoffs", type=int, nargs="+", default=[5000], metavar="MS")
            sub.add_argument("--model", type=Path, help="also evaluate a local pickup model")
            sub.add_argument("--external", type=Path, help="also compare external prediction JSONL")
            sub.add_argument("--provider", action="store_true", help="also compare provider AMD")
            sub.add_argument("--report", type=Path, help="save aggregate JSON outside Git")
            sub.add_argument("--details", type=Path, help="save per-call predictions outside Git")
    return parser


def main(argv=None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        _check_stdout()
        if args.command == "score":
            if (args.split == "locked-test") != args.unlock_test:
                raise InputError("locked scoring requires both --split locked-test and --unlock-test")
            if min(args.cutoffs) <= 0 or len(set(args.cutoffs)) != len(args.cutoffs):
                raise InputError("choose distinct positive cutoffs")
            outputs = [_destination(p) for p in (args.report, args.details) if p is not None]
            if len(set(outputs)) != len(outputs):
                raise InputError("choose separate report and detail files")
        groups = split_calls(read_jsonl(args.calls), args.dev_from, args.test_from)
        if args.command == "split":
            result = {name: {"calls": len(rows), "numbers": len({row.phone_hash for row in rows})}
                      for name, rows in groups.items()}
        elif args.command == "train":
            if args.cutoff <= 0:
                raise InputError("choose a positive cutoff")
            result = train(groups["train"], args.cutoff, args.out)
        else:
            result = score(groups[args.split], args)
        output = json.dumps(result, indent=2) + "\n"
        if args.command == "score" and args.report:
            _write(args.report, output)
        sys.stdout.write(output)
    except InputError as error:
        parser.error(str(error))
    except (OSError, ValueError, OverflowError, RecursionError, RuntimeError):
        parser.error("check local inputs, model format and output permissions")


if __name__ == "__main__":
    main()
