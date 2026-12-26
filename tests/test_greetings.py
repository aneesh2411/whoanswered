import json
import unittest
from hashlib import sha256
from importlib.resources import files

from fixtures.evaluate_pickups import ROOT, predict
from whoanswered import V2Detector


class GreetingTest(unittest.TestCase):
    def check(self, label, *texts):
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(predict(V2Detector(), [(100, 1500, text)]).label, label)

    def test_personal_and_business_announcements(self):
        self.check(
            "voicemail",
            "Nobody here. I'm away from the phone right now.",
            "Sorry I couldn't answer your call.",
            "I am not available for calls right now.",
            "You know the drill.",
            "Hi, it's Rio. You know what to do.",
            "Our store is closed for the night.",
            "You are calling outside our normal office hours.",
            "All our operators are currently busy.",
            "The telephone number you dialled cannot be reached.",
            "The customer you're calling is presently unavailable.",
            "The mailbox for this subscriber has not been activated.",
        )

    def test_humans_reporting_a_message_or_arranging_a_time(self):
        self.check(
            "human",
            "Did you get my voicemail?",
            "I received your message about the forms.",
            "We couldn't take your call yesterday.",
            "I'm unavailable for that appointment.",
            "I'm away from my desk tomorrow, try Friday.",
            "Are you free after practice?",
            "Sorry we were closed for the holiday.",
            "Can I take a message for Bill?",
            "You know what to do with my keys, right?",
        )

    def test_missed_calls_with_time_phrases_do_not_become_pickups(self):
        self.check(
            "voicemail",
            "sorry i couldnt answer your call this time",
            "Hello, we could not take your call at this moment.",
            "Sorry I missed your call just now.",
            "Sorry we could not pick up right now.",
        )
        self.check(
            "uncertain",
            "hi i couldnt pick up the phone this afternoon",
            "We couldn't answer your call this morning.",
            "Hi, I missed your call today.",
            "Hello, I could not answer this evening.",
        )
        self.check(
            "human",
            "I could not take your call last night.",
            "I missed your call yesterday.",
            "We couldn't pick up the phone yesterday.",
            "Sorry I couldn't answer your call this time. I'm calling back.",
            "Hi, I missed your call this afternoon. What's up?",
        )

    def test_missed_call_replaces_an_intro_but_can_be_corrected(self):
        call = V2Detector().start()
        call.feed_transcript("This is Jay.", t_ms=420, final=True)
        call.feed_transcript("I couldn't take your call this evening.", t_ms=1300,
                             final=True, utterance_id="b", revision=1)
        self.assertEqual(call.decision().label, "uncertain")
        call.feed_transcript("I couldn't take your call yesterday.", t_ms=1600,
                             final=True, utterance_id="b", revision=2)
        self.assertEqual(call.finalize(5000).label, "human")

    def test_machine_cues_never_supply_half_a_screening_prompt(self):
        for first, second in (
            ("Tell me who you are after the beep.", "Let me check if Arlo is available."),
            ("Leave your name at the tone.", "Let me check his availability."),
            ("Who's calling?", "I will check if Lea is available. I can't take your call."),
            ("Let me check his availability.", "Please tell me who you are after the beep."),
        ):
            with self.subTest(first=first, second=second):
                call = V2Detector().start()
                call.feed_transcript(first, t_ms=500, final=True)
                call.feed_transcript(second, t_ms=1600, final=True)
                self.assertEqual(call.finalize(5000).label, "voicemail")

        call = V2Detector().start()
        call.feed_transcript("Please record your name.", t_ms=500, final=True)
        call.feed_transcript("Let me check his availability.", t_ms=1600, final=True)
        self.assertEqual(call.finalize(5000).reason, "screener_phrase")

    def test_revising_a_machine_cue_allows_a_genuine_split_prompt(self):
        call = V2Detector().start()
        call.feed_transcript("Leave your name at the tone.", t_ms=200, final=True,
                             utterance_id="identity", revision=1)
        call.feed_transcript("I'll check if the director can talk.", t_ms=700, final=True)
        self.assertEqual(call.decision().label, "voicemail")
        call.feed_transcript("Who's calling?", t_ms=1000, final=True,
                             utterance_id="identity", revision=2)
        self.assertEqual(call.finalize(5000).reason, "screening_availability")

    def test_a_report_must_not_mask_new_machine_evidence(self):
        self.check(
            "voicemail",
            "I just heard your message. Leave a number after the tone.",
            "We were closed last week. Please leave a short message.",
        )
        self.check(
            "screener",
            "I read your message. Tell me who you are so I can see if he's free.",
        )

    def test_late_instructions_beat_a_human_opening(self):
        for instruction in (
            "Just leave your name and number.",
            "Give me your number and I'll ring you back.",
            "Talk after the buzzer.",
            "Please record your name and a phone number.",
        ):
            with self.subTest(instruction=instruction):
                call = V2Detector().start()
                call.feed_transcript("Rae speaking.", t_ms=440, final=True)
                self.assertEqual(call.decision().label, "human")
                call.feed_transcript(instruction, t_ms=3200, final=True)
                self.assertEqual(call.decision().state, "provisional")
                self.assertEqual(call.finalize(5000).label, "voicemail")

    def test_availability_promise_vs_ordinary_question(self):
        self.check(
            "screener",
            "Who is calling? Let me check whether Arlo can talk.",
            "I'll find out if the team is free. Could I have your name?",
            "Identify yourself at the beep and I will check availability.",
        )
        self.check(
            "human",
            "Who is calling?",
            "Who's calling? I'll check if I'm free.",
            "Can I ask who is calling? I'll see if you're available.",
            "I know your name, I'll see if the hall is free.",
        )

    def test_adjacent_screening_clues_are_revisable_in_either_order(self):
        for order in (("name", "check"), ("check", "name")):
            words = {"name": "Who's calling?", "check": "I'll check if he's around."}
            for changed in order:
                with self.subTest(order=order, changed=changed):
                    call = V2Detector().start()
                    for n, key in enumerate(order):
                        call.feed_transcript(words[key], t_ms=400 + 1000 * n, final=True,
                                             utterance_id=key, revision=1)
                    self.assertEqual(call.decision().reason, "screening_availability")
                    call.feed_transcript("", t_ms=2600, final=True, utterance_id=changed, revision=2)
                    self.assertNotEqual(call.finalize(5000).reason, "screening_availability")

    def test_a_completed_prompt_allows_handoff_and_callback_instructions(self):
        for turns, expected in (
            (["Who's calling? I'll see whether he is free.", "Hello, who's calling?"], "human"),
            (["Who's calling?", "Let me check if he can talk.", "Hi, who is calling?"], "human"),
            (["I'll check if he is free.", "Please leave your name and number."], "voicemail"),
        ):
            with self.subTest(turns=turns):
                call = V2Detector().start()
                for index, text in enumerate(turns):
                    call.feed_transcript(text, t_ms=500 + 1000 * index, final=True)
                self.assertEqual(call.finalize(5000).label, expected)

    def test_interim_check_blocks_revival_of_a_human_question(self):
        call = V2Detector().start()
        call.feed_transcript("Who is calling?", t_ms=500, final=True)
        call.feed_transcript("Let me check if the tenant can answer.", t_ms=1400, final=False)
        self.assertEqual(call.decision().label, "screener")
        self.assertEqual(call.finalize(2000).label, "uncertain")

    def test_new_split_pinned_and_no_duplicate_scripts(self):
        root = ROOT.with_name("voicemail")
        self.assertEqual(sha256((root / "test.jsonl").read_bytes()).hexdigest(),
                         "d9537d48bc990b7e34f405017e84a554b8008fb5364c784e22109fdf5c4c920b")
        training = json.loads(files("whoanswered").joinpath("pickup_phrases.json").read_text("utf-8"))
        training_phrases = {phrase.casefold() for rows in training.values() for phrase in rows}
        scripts = set()
        for split in ("dev", "test"):
            for line in (root / f"{split}.jsonl").read_text().splitlines():
                script = tuple(turn[2].casefold() for turn in json.loads(line)[1:])
                self.assertTrue(training_phrases.isdisjoint(script))
                self.assertNotIn(script, scripts)
                scripts.add(script)
