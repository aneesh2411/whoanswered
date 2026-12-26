import tempfile
import unittest
from pathlib import Path

from examples.always_uncertain import create_detector
from fixtures.evaluate_v4 import FRAMES, PACK, evaluate, load_cases, replay
from fixtures.generate_v4 import generate
from whoanswered import TranscriptCueDetector, V1Detector
from whoanswered.revisable import Decision, V2Detector


class WaitForCutoff:
    """Run the same classifier but withhold every label until the deadline."""

    def __init__(self):
        self.inner = V2Detector().start()
        self.visible = Decision("uncertain", "provisional", 0, "waiting")

    def feed_audio(self, **kwargs):
        self.inner.feed_audio(**kwargs)

    def feed_transcript(self, **kwargs):
        self.inner.feed_transcript(**kwargs)

    def feed_event(self, name, **kwargs):
        self.inner.feed_event(name, **kwargs)

    def feed_playback(self, kind, **kwargs):
        self.inner.feed_playback(kind, **kwargs)

    def decision(self):
        return self.visible

    def finalize(self, cutoff_ms):
        self.visible = self.inner.finalize(cutoff_ms)
        return self.visible


class LateDetector:
    def start(self):
        return WaitForCutoff()


class RevisablePackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases()
        cls.report = evaluate(V2Detector(), cls.cases)
        cls.results = {r["id"]: r for r in cls.report["cases"]}

    def test_generator_is_reproducible_and_annotations_are_in_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            generate(out)
            self.assertEqual((out / PACK.name).read_bytes(), PACK.read_bytes())
        self.assertEqual(len(self.results), len(self.cases))
        for case in self.cases:
            self.assertLessEqual(case["safe_ms"], case["cutoff_ms"])
            if case["contradiction_ms"] is not None:
                self.assertLessEqual(case["contradiction_ms"], case["safe_ms"])

    def test_screener_is_immediate_and_open_for_both_handoffs(self):
        for name, label in (("screen-pickup", "human"), ("screen-mailbox", "voicemail"),
                            ("screen-hold", "screener")):
            trace = self.results[name]["trace"]
            self.assertEqual((trace[1]["label"], trace[1]["t_ms"]), ("screener", 780))
            self.assertFalse(any(item["committed"] for item in trace[:-1]))
            self.assertEqual(trace[-1]["label"], label)
            self.assertEqual(trace[-1]["t_ms"], 2000)
            self.assertTrue(trace[-1]["committed"])

    def test_contradictions_and_controls(self):
        for name, expected in {
            "revised-human": ["voicemail", "human"],
            "confirmed-mailbox": ["voicemail"],
            "recorded-intro": ["human", "voicemail"],
            "recorded-beep": ["human", "voicemail"],
            "short-chirp": ["human"],
            "stale-revisions": ["voicemail", "human"],
            "quiet": ["silence"],
            "quiet-gap": ["silence", "uncertain"],
            "dropped-human": ["human", "uncertain"],
            "reached-person": ["voicemail", "human"],
            "reached-mailbox": ["voicemail"],
            "reached-alone": ["voicemail", "uncertain"],
            "echo-tail": [],
            "barge-in": ["human"],
            "after-tail": ["human"],
            "unknown-prompt": ["human"],
            # Short pickup coverage has a cost on these authored abstentions.
            "bare-hello": ["human"],
            "bare-question": ["human"],
            "bare-wait": ["human"],
            "broken-quiet": [],
            "missing": [],
        }.items():
            with self.subTest(case=name):
                trace = self.results[name]["trace"]
                transitions = [b["label"] for a, b in zip(trace, trace[1:]) if a["label"] != b["label"]]
                self.assertEqual(transitions, expected)
        self.assertEqual(self.results["reached-alone"]["stable_ms"], 2000)
        self.assertEqual(self.results["quiet-gap"]["stable_ms"], 1300)
        self.assertEqual(self.results["recorded-intro"]["stable_ms"], 1960)

    def test_verified_beep_commits_once_before_cutoff(self):
        case = next(c for c in self.cases if c["id"] == "recorded-beep")
        late = dict(event="transcript", t_ms=1500, text="Hi, this is Jan.", is_final=True)
        trace = replay(V2Detector(), dict(case, events=case["events"] + [late]))
        self.assertTrue(trace[-1].committed)
        self.assertEqual((trace[-1].label, trace[-1].t_ms), ("voicemail", 1480))

    def test_tone_uses_received_samples_and_real_arrival_time(self):
        for gap, expected in ((0, "voicemail"), (20, "uncertain")):
            s = V2Detector().start()
            s.feed_audio(FRAMES["speech"], t_ms=43)
            s.feed_audio(FRAMES["speech"], t_ms=65)
            for i in range(8):
                offset = gap if i >= 4 else 0
                s.feed_audio(FRAMES["tone"], t_ms=85 + i * 20 + offset)
            s.feed_audio(FRAMES["quiet"], t_ms=247 + gap)
            result = s.finalize(260 + gap)
            self.assertEqual(result.label, expected)
            if gap == 0:
                self.assertEqual(result.t_ms, 247)

    def test_wrong_and_lucky_early_commitments_and_fixed_recovery_denominator(self):
        legacy = evaluate(TranscriptCueDetector(), self.cases)
        results = {r["id"]: r for r in legacy["cases"]}
        self.assertTrue(results["screen-hold"]["premature"])  # Correct but too early.
        self.assertTrue(results["screen-pickup"]["premature"])
        self.assertFalse(results["screen-pickup"]["recovered"])
        self.assertTrue(self.results["screen-pickup"]["recovered"])
        self.assertEqual(legacy["recovery_accuracy"]["denominator"], 11)
        self.assertEqual(self.report["recovery_accuracy"]["denominator"], 11)
        self.assertEqual(evaluate(V1Detector(), self.cases)["median_stable_correct_ms"], "never")

    def test_always_uncertain_fails_on_decidable_cases(self):
        report = evaluate(create_detector(), self.cases)
        self.assertEqual(report["false_abstention"]["rate"], 1)
        self.assertEqual(report["false_abstention"]["denominator"], 19)
        self.assertAlmostEqual(report["macro_f1"], (2 * 11 / (30 + 11)) / 5)
        self.assertEqual(report["median_stable_correct_ms"], "never")
        self.assertEqual(len(report["never_correct"]), 19)

    def test_waiting_hurts_latency_even_with_identical_final_accuracy(self):
        late = evaluate(LateDetector(), self.cases)
        self.assertEqual(late["macro_f1"], self.report["macro_f1"])
        self.assertEqual(late["median_stable_correct_ms"], 2000)
        self.assertEqual(late["decidable_latency"]["median_stable_correct_ms"], 2000)
        self.assertLess(self.report["median_stable_correct_ms"], late["median_stable_correct_ms"])
        self.assertEqual(late["median_commit_ms"], 2000)

    def test_initial_uncertainty_has_no_zero_time_credit(self):
        for name in ("missing", "echo-tail", "broken-quiet"):
            self.assertEqual(self.results[name]["stable_ms"], 2000)
        for name in ("bare-hello", "bare-question", "bare-wait"):
            self.assertEqual(self.results[name]["expected"], "uncertain")
            self.assertIn(name, self.report["never_correct"])
        self.assertEqual(self.results["dropped-human"]["stable_ms"], 1020)
        self.assertEqual(self.report["median_stable_correct_ms"], 1490)
        self.assertEqual(self.report["decidable_latency"]["median_stable_correct_ms"], 1000)

    def test_commit_time_uses_actual_commitments(self):
        self.assertEqual(self.report["median_commit_ms"], 2000)
        self.assertEqual(self.report["committed_cases"], 30)
        self.assertEqual(self.results["recorded-beep"]["commit_ms"], 1480)
        self.assertEqual(sum(r["commit_ms"] == 2000 for r in self.results.values()), 29)
        legacy = evaluate(V1Detector(), self.cases)
        self.assertEqual(legacy["committed_cases"], 12)
        self.assertEqual(legacy["median_commit_ms"], 720)
        abstaining = evaluate(create_detector(), self.cases)
        self.assertIsNone(abstaining["median_commit_ms"])
        self.assertEqual(abstaining["committed_cases"], 0)
        self.assertTrue(all(r["stable_ms"] == 2000 for r in abstaining["cases"]
                            if r["expected"] == "uncertain"))

    def test_misses_rank_last_and_are_listed(self):
        report = evaluate(V2Detector(), [c for c in self.cases
                                       if c["id"] in ("quiet", "screen-pickup", "screen-informal-pickup")])
        self.assertEqual(report["never_correct"], ["screen-informal-pickup"])
        self.assertEqual(report["median_stable_correct_ms"], 1780)
