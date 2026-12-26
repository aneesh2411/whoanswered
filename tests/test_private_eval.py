import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from whoanswered import V2Detector
from whoanswered._pickup import model_file
from whoanswered._private_calls import (
    InputError, Prediction, read_jsonl, replay, split_calls, training_text,
)
from whoanswered.fixtures import FRAME_BYTES, SILENT_FRAME
from whoanswered.private_eval import _check_stdout, main, paired, summarize


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CALLS = EXAMPLES / "private-calls.jsonl"
EXTERNAL = EXAMPLES / "private-predictions.jsonl"
DEV, TEST = date(2026, 2, 1), date(2026, 3, 1)


class PrivateEvalTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.rows = [json.loads(line) for line in CALLS.read_text().splitlines()]
        self.calls = self.directory / "calls.jsonl"
        self.save()

    def save(self):
        self.calls.write_text("".join(json.dumps(row) + "\n" for row in self.rows))

    def cli(self, command, *args, fail=False):
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = [command, str(self.calls), "--dev-from", DEV.isoformat(), "--test-from", TEST.isoformat()]
        with redirect_stdout(stdout), redirect_stderr(stderr):
            if fail:
                with self.assertRaises(SystemExit) as error:
                    main(argv + list(map(str, args)))
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(stdout.getvalue(), "")
                return stderr.getvalue()
            main(argv + list(map(str, args)))
        self.assertEqual(stderr.getvalue(), "")
        return json.loads(stdout.getvalue())

    def test_dates_are_inclusive_and_groups_follow_the_latest_call(self):
        groups = split_calls(read_jsonl(self.calls), DEV, TEST)
        self.assertEqual(self.cli("split")["dev"], {"calls": 6, "numbers": 5})
        self.assertEqual(groups["dev"][0].day.month, 1)
        self.assertEqual(groups["locked-test"][0].day, TEST)
        self.rows.reverse()
        self.save()
        self.assertEqual(split_calls(read_jsonl(self.calls), DEV, TEST), groups)
        hashes = [{c.phone_hash for c in group} for group in groups.values()]
        self.assertEqual(len(set.union(*hashes)), sum(map(len, hashes)))

    def test_locked_test_is_not_touched_without_both_flags(self):
        self.rows[-1]["audio_path"] = "missing-media"
        self.save()
        self.assertEqual(self.cli("score")["calls"], 6)
        with patch("whoanswered.private_eval.replay") as run:
            for flags in (("--split", "locked-test"), ("--unlock-test",), ("--split", "locked-test", "--unlock")):
                self.cli("score", *flags, fail=True)
            run.assert_not_called()
        self.rows[-1].pop("audio_path")
        self.save()
        result = self.cli("score", "--split", "locked-test", "--unlock-test")
        self.assertEqual(result["calls"], 2)

    def test_changing_all_metadata_and_truth_cannot_change_detector_inputs(self):
        self.rows = [self.rows[7]]
        self.save()

        def observe():
            call, = read_jsonl(self.calls).values()
            detector = Mock()
            detector.start.return_value.finalize.return_value = Prediction("human", 1800)
            replay(detector, call.signals, 1800)
            return detector.mock_calls

        before = observe()
        self.rows[0].update(label="screener", call_id="hidden-id", phone_hash="f" * 64,
                            date="2031-01-01", provider_amd={"label": "voicemail", "t_ms": 800})
        self.save()
        after = observe()
        self.assertEqual(before, after)
        self.assertNotIn("hidden-id", repr(after))
        self.assertNotIn("voicemail", repr(after))
        self.assertNotIn("screener", repr(after))
        self.assertTrue(any("feed_playback" in str(event) for event in after))

    def test_order_revisions_delayed_arrivals_and_cutoff(self):
        row = self.rows[0]
        turn = row["transcripts"][0]
        row["transcripts"] = [
            dict(turn, revision=3, t_ms=1400, text="This is Pia."),
            dict(turn, revision=2, t_ms=1500, text="Record your name."),
            dict(turn, revision=3, t_ms=1600, text="Leave your message."),
            dict(turn, revision=1, t_ms=1100, text="Leave a message."),
            dict(turn, revision=4, t_ms=1801, text="Record your name."),
        ]
        self.save()
        signals = read_jsonl(self.calls)[row["call_id"]].signals
        for end, expected in ((1099, "silence"), (1100, "voicemail"), (1400, "human"),
                              (1800, "human"), (1801, "screener")):
            with self.subTest(end=end):
                self.assertEqual(replay(V2Detector(), signals, end).label, expected)
        self.assertEqual(training_text(signals, 1800), "this is pia")
        row["transcripts"][-1]["is_final"] = False
        self.save()
        self.assertEqual(training_text(read_jsonl(self.calls)[row["call_id"]].signals, 1900), "")

    def test_playback_precedes_equal_time_words_and_tail_is_filtered(self):
        row = self.rows[7]
        row["playback"][0]["t_ms"] = 470
        self.save()
        signals = read_jsonl(self.calls)[row["call_id"]].signals
        self.assertEqual(training_text(signals, 700), "")
        self.assertEqual(training_text(signals, 2000), "its jo go on")
        self.assertEqual(replay(V2Detector(), signals, 700).label, "uncertain")

    def test_relative_raw_audio_and_truncation_without_padding(self):
        row = self.rows[10]
        self.rows = [row]
        row["audio_path"] = "media.ulaw"
        self.save()
        media = self.directory / row["audio_path"]
        for data, expected in ((SILENT_FRAME * 100, "silence"), (SILENT_FRAME * 60, "uncertain"),
                               (bytes(FRAME_BYTES * 100), "uncertain")):
            media.write_bytes(data)
            report = self.cli("score", "--cutoffs", "2000")
            self.assertEqual(report["audio"], {"mulaw": 1, "derived": 0})
            self.assertEqual(report["runs"]["v2@2000"]["confusion"]["silence"][expected], 1)
        media.unlink()
        self.cli("score", fail=True)

    def test_train_ignores_dev_and_test_and_replaced_words(self):
        first = self.directory / "first.json"
        second = self.directory / "second.json"
        result = self.cli("train", "--out", first)
        self.assertEqual(result["training_examples"], {"human": 2, "voicemail": 2, "screener": 2})
        self.assertNotIn("leave", json.loads(first.read_text())["weights"])
        for row in self.rows[6:]:
            row["label"] = "voicemail"
            row["transcripts"] = [dict(self.rows[0]["transcripts"][0], text="Heldoutword")]
        self.save()
        self.cli("train", "--out", second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertNotIn("heldoutword", first.read_text())
        self.assertEqual(self.cli("score", "--model", second)["runs"]["model@5000"]["accuracy"]["denominator"], 6)

    def test_private_model_is_instance_local_and_rules_still_win(self):
        path = self.directory / "private-name.json"
        path.write_text(json.dumps(model_file({"velvet": (-10, -1, -10), "calling": (-10, -1, -10)})))
        custom = V2Detector(model_path=path)
        self.assertNotIn("private-name", repr(custom))
        self.assertNotIn("velvet", repr(custom))
        for detector, text, expected in (
            (custom, "velvet", "voicemail"),
            (V2Detector(), "velvet", "uncertain"),
            (custom, "Who's calling?", "human"),
        ):
            session = detector.start()
            session.feed_transcript(text, t_ms=320, final=True)
            self.assertEqual(session.finalize(2000).label, expected)
        for weights in ((1, 2), (0, -1, float("nan")), ("data", -1, -1)):
            path.write_text(json.dumps(model_file({"bad": weights})))
            with self.assertRaises(ValueError):
                V2Detector(model_path=path)

    def test_rates_confusion_missing_times_and_pairs(self):
        truth = ["human", "human", "voicemail", "screener", "other"]
        a = [Prediction(label, t) for label, t in zip(
            ["human", "screener", "human", "uncertain", "other"], [10, 20, 30, None, 40])]
        b = [Prediction(label, None) for label in ("human", "human", "silence", "uncertain", "human")]
        result = summarize(truth, a)
        self.assertEqual(result["machine_as_human"], {"numerator": 1, "denominator": 2, "rate": 0.5})
        self.assertEqual(result["human_as_machine"], result["machine_as_human"])
        self.assertEqual(result["per_class"]["human"], dict(right=1, uncertain=0, wrong=1, total=2))
        self.assertEqual(result["confusion"]["screener"]["uncertain"], 1)
        self.assertEqual(result["decision_ms"], dict(timed=4, missing=1, median=25))
        self.assertIsNone(summarize(["other"], [b[0]])["human_as_machine"]["rate"])
        self.assertEqual(paired(truth, a, b), dict(wins=1, losses=1, neither_right=2, both_right=1, total=5))

    def test_same_calls_external_join_and_no_network_or_default_detail(self):
        other = self.directory / "external.jsonl"
        rows = EXTERNAL.read_text().splitlines()[::-1]
        other.write_text("\n".join(rows))
        with patch("socket.socket", side_effect=AssertionError("network")), \
                patch("socket.getaddrinfo", side_effect=AssertionError("DNS")):
            report = self.cli("score", "--external", other, "--provider", "--cutoffs", 2000, 5000)
        self.assertIn("derived from transcript times", report["audio"]["warning"])
        self.assertEqual(report["runs"]["external"]["accuracy"]["numerator"], 4)
        self.assertEqual(report["runs"]["external"]["decision_ms"]["missing"], 1)
        self.assertEqual(len(report["paired"]), 15)
        self.assertTrue(all(pair["total"] == 6 for pair in report["paired"].values()))
        for row in self.rows:
            for value in (row["phone_hash"], row["call_id"], *(u["text"] for u in row["transcripts"])):
                self.assertNotIn(value, json.dumps(report))
        self.assertEqual(set(self.directory.iterdir()), {self.calls, other})
        for bad in (rows[1:], rows + rows[:1]):
            other.write_text("\n".join(bad))
            self.cli("score", "--external", other, fail=True)
        self.cli("score", "--split", "train", "--provider", fail=True)

    def test_details_are_opt_in_private_and_never_overwritten(self):
        details, report = self.directory / "detail.jsonl", self.directory / "report.json"
        aggregates = self.cli("score", "--details", details, "--report", report)
        self.assertEqual(json.loads(report.read_text()), aggregates)
        rows = [json.loads(line) for line in details.read_text().splitlines()]
        self.assertEqual(len(rows), 6)
        self.assertEqual(set(rows[0]), {"call_id", "truth", "predictions"})
        self.assertEqual(rows[0]["predictions"]["v2@5000"]["t_ms"], 5000)
        if os.name == "posix":
            self.assertEqual(details.stat().st_mode & 0o077, 0)
        self.cli("score", "--details", details, fail=True)
        self.cli("score", "--details", "-", fail=True)
        self.cli("score", "--report", self.calls, fail=True)

    def test_all_writers_refuse_git_trees_linked_worktrees_and_aliases(self):
        repo = self.directory / "repo"
        subprocess.run(["git", "init", "-q", repo], check=True)
        nested = repo / "nested"
        nested.mkdir()
        linked = self.directory / "linked"
        linked.mkdir()
        (linked / ".git").write_text("gitdir: ../repo/.git/worktrees/linked")
        alias = self.directory / "alias"
        alias.symlink_to(nested, target_is_directory=True)
        for parent in (nested, linked, alias):
            target = parent / "never-written"
            for command, option in (("train", "--out"), ("score", "--report"), ("score", "--details")):
                with self.subTest(parent=parent, option=option):
                    error = self.cli(command, option, target, fail=True)
                    self.assertIn("Git working tree", error)
                    self.assertFalse(target.exists())
        link = self.directory / "file-link"
        link.symlink_to(nested / "never-written")
        self.cli("train", "--out", link, fail=True)
        self.assertFalse(link.exists())

    @unittest.skipUnless(sys.platform == "darwin" or Path("/proc/self/fd").exists(), "requires fd paths")
    def test_deleted_capture_file_still_accepts_aggregates(self):
        target = self.directory / "capture"
        with target.open("w+b") as stream:
            target.unlink()
            result = subprocess.run(
                [sys.executable, "-m", "whoanswered.private_eval", "split", self.calls,
                 "--dev-from", DEV.isoformat(), "--test-from", TEST.isoformat()],
                stdout=stream, stderr=subprocess.PIPE, cwd=EXAMPLES.parent,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            stream.seek(0)
            self.assertEqual(json.load(stream)["dev"]["calls"], 6)

    @unittest.skipUnless(sys.platform == "darwin" or Path("/proc/self/fd").exists(), "requires fd paths")
    def test_report_redirected_directly_into_git_is_refused(self):
        repo = self.directory / "repo"
        subprocess.run(["git", "init", "-q", repo], check=True)
        target = repo / "report"
        with target.open("wb") as stream:
            result = subprocess.run(
                [sys.executable, "-m", "whoanswered.private_eval", "score", self.calls,
                 "--dev-from", DEV.isoformat(), "--test-from", TEST.isoformat()],
                stdout=stream, stderr=subprocess.PIPE, cwd=EXAMPLES.parent,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"Git working tree", result.stderr)
        self.assertEqual(target.read_bytes(), b"")

    def test_macos_stdout_path_must_match_the_open_file_and_be_outside_git(self):
        repo = self.directory / "checkout"
        repo.mkdir()
        (repo / ".git").write_text("gitdir: elsewhere")
        local = self.directory / "report"
        inside = repo / "report"
        fcntl = Mock()
        with patch.object(sys, "platform", "darwin"), patch.dict(sys.modules, {"fcntl": fcntl}):
            with local.open("wb") as stream:
                fcntl.fcntl.return_value = os.fsencode(local).ljust(1024, b"\0")
                _check_stdout(stream.fileno())
                fcntl.fcntl.assert_called_once_with(stream.fileno(), fcntl.F_GETPATH, bytes(1024))
            with inside.open("wb") as stream:
                with self.assertRaisesRegex(InputError, "cannot verify"):
                    _check_stdout(stream.fileno())  # Stale path still points outside Git.
                fcntl.fcntl.return_value = os.fsencode(inside).ljust(1024, b"\0")
                with self.assertRaisesRegex(InputError, "Git working tree"):
                    _check_stdout(stream.fileno())
                fcntl.fcntl.side_effect = OSError("lookup failed")
                with self.assertRaises(OSError):
                    _check_stdout(stream.fileno())

    def test_bad_rows_and_duplicate_ids_are_redacted(self):
        for changes in ({"label": "hidden-data"}, {"phone_hash": "hidden-data"},
                        {"transcripts": [{"start_ms": -1, "text": "hidden-data"}]}):
            self.rows[0].update(call_id="hidden-id", **changes)
            self.save()
            error = self.cli("score", fail=True)
            self.assertNotIn("hidden", error)
            self.assertIn("line 1", error)
            self.rows[0] = json.loads(CALLS.read_text().splitlines()[0])
        self.rows.append(self.rows[0])
        self.save()
        self.assertIn("duplicate", self.cli("score", fail=True))
