import json
import unittest
from hashlib import sha256
from importlib.resources import files
from unittest.mock import patch

from fixtures.evaluate_pickups import FRAMES, ROOT, predict
from whoanswered import V2Detector


class PickupTest(unittest.TestCase):
    def setUp(self):
        self.call = V2Detector().start()
        self.time = 0

    def feed(self, kind, duration):
        for _ in range(duration // 20):
            self.time += 20
            self.call.feed_audio(FRAMES[kind], t_ms=self.time)

    def test_provisional_on_actual_pause_and_commit_at_cutoff(self):
        self.feed("speech", 600)
        self.call.feed_transcript("Afternoon!", t_ms=self.time, final=True)
        self.feed("quiet", 780)
        self.assertEqual(self.call.decision().label, "uncertain")
        self.feed("quiet", 20)
        decision = self.call.decision()
        self.assertEqual((decision.label, decision.state, decision.t_ms), ("human", "provisional", 1400))
        self.feed("quiet", 3600)
        result = self.call.finalize(5000)
        self.assertEqual((result.label, result.state, result.t_ms), ("human", "committed", 5000))

    def test_late_machine_turns_override_a_pickup(self):
        for text, expected in (
            ("Please leave your message with the case number.", "voicemail"),
            ("State your name so I can put you through.", "screener"),
            ("Please hold while I locate the subscriber.", "screener"),
            ("Tell me a number where I can call you back.", "voicemail"),
        ):
            with self.subTest(text=text):
                call = V2Detector().start()
                for t in range(20, 5001, 20):
                    active = t <= 400 or 3000 < t <= 4100
                    call.feed_audio(FRAMES["speech" if active else "quiet"], t_ms=t)
                    if t == 400:
                        call.feed_transcript("Well hey!", t_ms=t, final=True)
                    if t == 3000:
                        self.assertEqual(call.decision().label, "human")
                    if t == 3020:
                        self.assertEqual(call.decision().label, "uncertain")
                    if t == 4100:
                        call.feed_transcript(text, t_ms=t, final=True)
                self.assertEqual(call.finalize(5000).label, expected)

    def test_short_utterance_does_not_promote_machine_or_weak_evidence(self):
        for text, expected in (
            ("You've reached Frankie.", "uncertain"),
            ("I am away.", "uncertain"),
            ("I'm handling calls for a shop.", "uncertain"),
            ("Record your name.", "screener"),
            ("It's the answering machine for the twins.", "voicemail"),
        ):
            with self.subTest(text=text):
                call = V2Detector().start()
                call.feed_transcript(text, t_ms=0, final=True)
                call.feed_transcript("Good day.", t_ms=0, final=True)
                for t in range(20, 2001, 20):
                    call.feed_audio(FRAMES["speech" if t <= 600 else "quiet"], t_ms=t)
                self.assertEqual(call.finalize(2000).label, expected)

    def test_machine_announcements_survive_possessives_requests_and_negation(self):
        for text, expected in (
            ("Hi, our assistant is screening your call.", "screener"),
            ("My digital assistant is screening this call.", "screener"),
            ("Could you please leave a message?", "voicemail"),
            ("Would you please record a short message?", "voicemail"),
            ("My mailbox is full, do not leave a message.", "voicemail"),
            ("I didn't record a message. My voicemail is full.", "voicemail"),
            ("I left a message. After the tone, speak clearly.", "voicemail"),
            ("I checked my messages. Please hold while I locate the subscriber.", "screener"),
        ):
            with self.subTest(text=text):
                call = V2Detector().start()
                call.feed_transcript(text, t_ms=800, final=True)
                self.assertEqual(call.finalize(5000).label, expected)
                self.assertEqual(predict(V2Detector(), [(0, 800, text)]).label, expected)

    def test_personal_reports_do_not_become_machine_instructions(self):
        for text in (
            "Our assistant called me yesterday.",
            "I checked my voicemail.",
            "I never leave a message after the tone.",
            "I left a message after the beep.",
            "We tried to record a message.",
            "I heard your message. What's up?",
        ):
            with self.subTest(text=text):
                self.assertEqual(predict(V2Detector(), [(0, 800, text)]).label, "human")
        for text in (
            "Do not leave a message.",
            "Our assistant might answer.",
            "Could you please leave a message for my cousin?",
        ):
            with self.subTest(text=text):
                self.assertEqual(predict(V2Detector(), [(0, 800, text)]).label, "uncertain")

    def test_polite_identification_request_vs_direct_question(self):
        for text, expected in (
            ("Could you please tell me who is calling?", "uncertain"),
            ("Hi, would you tell us who's calling?", "uncertain"),
            ("Please tell me who you are.", "uncertain"),
            ("Would you mind telling me who is calling?", "uncertain"),
            ("Please let me know who's calling.", "uncertain"),
            ("Could you please tell me who's calling before I connect you?", "screener"),
            ("Who's calling?", "human"),
            ("May I ask who's calling?", "human"),
            ("Could you please speak up?", "human"),
        ):
            with self.subTest(text=text):
                self.assertEqual(predict(V2Detector(), [(0, 800, text)]).label, expected)

    def test_machine_risk_compares_to_human_even_when_machine_classes_tie(self):
        # Synthetic log scores in human, voicemail, screener order.
        for scores, expected in (
            ((-10, -4, -4), "uncertain"),
            ((-10, -4, -5), "uncertain"),
            ((-10, -6, -4), "uncertain"),
            ((-10, -7.25, -8), "uncertain"),
            ((-10, -7.26, -8), "human"),
            ((-4, -8, -8), "human"),
            ((-10, -4, -9), "voicemail"),
            ((-10, -9, -4), "screener"),
        ):
            with self.subTest(scores=scores), patch("whoanswered._pickup._model", return_value={"alo": scores}):
                self.assertEqual(predict(V2Detector(), [(0, 600, "Alo")]).label, expected)

    def test_split_machine_evidence_blocks_a_pause_and_an_earlier_intro(self):
        prompt = (600, 1500, "Please introduce yourself when you hear the sound.")
        intro = (0, 500, "This is Wren.")
        for turns in ([prompt], [intro, prompt]):
            self.assertEqual(predict(V2Detector(), turns).label, "uncertain")
        self.assertEqual(predict(V2Detector(), [prompt, (2000, 2500, intro[2])]).label, "human")

    def test_no_words_or_no_speech_no_pickup(self):
        for text, duration in ((None, 400), ("", 400), ("...", 400), ("Yep", 0), ("Yep", 20)):
            call = V2Detector().start()
            if text is not None:
                call.feed_transcript(text, t_ms=0, final=True)
            for t in range(20, 2001, 20):
                call.feed_audio(FRAMES["speech" if t <= duration else "quiet"], t_ms=t)
            self.assertEqual(call.finalize(2000).label, "uncertain")

    def test_long_audio_or_many_words_do_not_qualify(self):
        self.feed("speech", 2200)
        self.call.feed_transcript("Good afternoon", t_ms=self.time, final=True)
        self.feed("quiet", 2200)
        self.assertEqual(self.call.finalize(self.time).label, "uncertain")
        call = V2Detector().start()
        call.feed_transcript("One two three four five six seven eight nine ten eleven twelve thirteen",
                             t_ms=0, final=True)
        for t in range(20, 2001, 20):
            call.feed_audio(FRAMES["speech" if t <= 600 else "quiet"], t_ms=t)
        self.assertEqual(call.finalize(2000).label, "uncertain")

    def test_pause_requires_observations_and_healthy_stream(self):
        self.feed("speech", 300)
        self.call.feed_transcript("Morning.", t_ms=self.time, final=True)
        self.time += 40
        self.feed("quiet", 760)
        self.assertEqual(self.call.decision().label, "uncertain")
        self.feed("quiet", 40)
        self.assertEqual(self.call.decision().label, "human")
        self.call.feed_audio(b"", t_ms=self.time + 20, stream_ok=False)
        self.assertEqual(self.call.decision().label, "uncertain")
        self.assertEqual(self.call.finalize(5000).label, "uncertain")

    def test_corrections_replace_all_evidence_including_classifier_and_echo(self):
        self.feed("speech", 540)
        self.feed("quiet", 1200)
        prompt = "Wait for me outside."
        self.call.feed_playback("start", t_ms=self.time, prompt_text=prompt)
        for revision, (text, expected) in enumerate((
            ("Please hold while I locate the subscriber.", "screener"),
            ("Bright and early!", "human"),
            (prompt, "uncertain"),
        )):
            self.call.feed_transcript(text, t_ms=self.time, utterance_id="a", revision=revision, final=True)
            self.assertEqual(self.call.decision().label, expected)
        self.assertEqual(self.call.finalize(self.time).label, "uncertain")

    def test_rules_precede_model_and_model_cannot_supply_human_without_audio(self):
        for text, label, reason in (
            ("Please hold while I locate the subscriber.", "screener", "text_classifier"),
            ("Leave your details when the music stops.", "voicemail", "text_classifier"),
            ("Please record your name before I transfer you.", "screener", "screening_before_connection"),
            ("Just a sec.", "uncertain", "insufficient_evidence"),
        ):
            call = V2Detector().start()
            call.feed_transcript(text, t_ms=320, final=True)
            result = call.finalize(5000)
            self.assertEqual((result.label, result.reason), (label, reason))

    def test_delayed_final_can_use_a_pause_but_interim_cannot(self):
        self.feed("speech", 280)
        self.call.feed_transcript("Hello?", t_ms=self.time, final=False)
        self.feed("quiet", 1200)
        self.assertEqual(self.call.decision().label, "uncertain")
        self.call.feed_transcript("Hello?", t_ms=self.time, final=True)
        self.assertEqual(self.call.decision().label, "human")

    def test_short_pause_cannot_be_extended_by_finalize(self):
        self.feed("speech", 420)
        self.call.feed_transcript("Afternoon.", t_ms=self.time, final=True)
        self.feed("quiet", 760)
        self.assertEqual(self.call.finalize(self.time + 40).label, "uncertain")

    def test_training_dev_and_frozen_test_are_separate(self):
        self.assertEqual(sha256((ROOT / "test.jsonl").read_bytes()).hexdigest(),
                         "b160d7ac52d15ac1e408a27c2d7fb9edf39ff6faafeb1c9674daa026e74fb14e")
        training = json.loads(files("whoanswered").joinpath("pickup_phrases.json").read_text("utf-8"))
        self.assertEqual(set(training), {"human", "voicemail", "screener"})
        seen = {line.casefold() for lines in training.values() for line in lines}
        for split in ("dev", "test"):
            scripts = (ROOT / f"{split}.jsonl").read_text("utf-8").splitlines()
            phrases = {turn[2].casefold() for row in scripts for turn in json.loads(row)[1:]}
            self.assertTrue(phrases.isdisjoint(seen))
            seen.update(phrases)
