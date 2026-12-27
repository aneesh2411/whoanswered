import unittest

from whoanswered import V2Detector
from whoanswered.revisable import Decision


SCREEN = "I'm the automated receptionist for this extension."
CHECK = "Tell me your name so I can see if the host can answer."
HOLD = "Please stay on the line."
PICKUP = "greeting_after_screener_hold"


class HoldGreetingTest(unittest.TestCase):
    def session(self, *turns):
        call = V2Detector().start()
        for i, text in enumerate(turns):
            call.feed_transcript(text, t_ms=500 * (i + 1), final=True, utterance_id=str(i))
        return call

    def assert_pickup(self, call, at_ms):
        self.assertEqual(call.decision(), Decision("human", "provisional", at_ms, PICKUP))
        self.assertEqual(call.finalize(5000), Decision("human", "committed", 5000, PICKUP))

    def test_only_a_later_greeting_is_a_pickup(self):
        for turns in (
            (SCREEN, HOLD, "Hello?"),
            (CHECK, "Please hold.", "Hello, hello?"),
            ("State your name before I connect you.", "One moment while I check.", "Hi!"),
            ("This call is being screened. Please hold on.", "HELLO"),
            (SCREEN, "Please remain on the line while I connect you.", "Hey?"),
            (CHECK, "Please hold. I'll try the extension.", "Hello?"),
            (SCREEN, "Just a moment.", "Hello!"),
            ("Who is on the line?", "I'll check if the host is free.", "Hold on a moment.", "Hello."),
        ):
            with self.subTest(turns=turns):
                self.assert_pickup(self.session(*turns), 500 * len(turns))

    def test_no_hold_preserves_existing_greeting_behavior(self):
        for greeting, expected in (
            ("Hello?", ("uncertain", "possible_pickup")),
            ("Hello hello", ("uncertain", "possible_pickup")),
            ("Hello, hello?", ("human", "greeting_with_question")),
        ):
            with self.subTest(greeting=greeting):
                result = self.session(SCREEN, greeting).finalize(5000)
                self.assertEqual((result.label, result.reason), expected)

        call = self.session(SCREEN, "Hello?", "Hello?")
        self.assertEqual(call.decision().label, "screener")
        self.assertEqual(call.finalize(5000).reason, "possible_pickup")

    def test_hold_and_greeting_need_order_and_clear_screening(self):
        for turns in (
            (HOLD, SCREEN, "Hello?"),
            ("Say your name and the reason for calling.", HOLD, "Hello?"),
            ("Hold while I locate the recipient.", HOLD, "Hello?"),
            (SCREEN, "Please hold the door.", "Hello?"),
            (SCREEN, "Please hold. Hello?"),
            (SCREEN, "Hello, can you please hold?"),
            (SCREEN, HOLD, "Hello, I'm the automated receptionist."),
            (SCREEN, HOLD, "Hello, I'm still screening this call."),
            (SCREEN, HOLD, "Hello, one more moment."),
            (SCREEN, HOLD, "They can't answer. Leave a message.", "Hello?"),
        ):
            with self.subTest(turns=turns):
                call = self.session(*turns)
                self.assertNotEqual(call.decision().label, "human")
                self.assertNotEqual(call.finalize(5000).label, "human")

    def test_screener_message_offer_overrides_a_provisional_greeting(self):
        call = self.session(CHECK, "Thanks, please stay on the line.", "Hello?")
        self.assertEqual(call.decision(), Decision("human", "provisional", 1500, PICKUP))
        call.feed_transcript("Sorry, they're not available. Please leave a message.", t_ms=2400, final=True)
        reason = "screener_taking_message"
        self.assertEqual(call.decision(), Decision("screener", "provisional", 2400, reason))
        self.assertEqual(call.finalize(5000), Decision("screener", "committed", 5000, reason))

    def test_mailbox_continuation_revision_or_next_turn_wins(self):
        for mode in ("same", "revision", "next"):
            with self.subTest(mode=mode):
                call = self.session(CHECK, HOLD)
                if mode != "same":
                    call.feed_transcript("Hello?", t_ms=1600, final=True, utterance_id="hello")
                    self.assertEqual(call.decision().reason, PICKUP)
                text = "You've reached the night desk."
                if mode != "next":
                    text = "Hello? " + text
                call.feed_transcript(text, t_ms=2500, final=True,
                                     utterance_id="mailbox" if mode == "next" else "hello")
                self.assertEqual(call.decision().label, "voicemail")
                self.assertEqual(call.finalize(5000).label, "voicemail")

    def test_greeting_that_continues_into_message_instructions_is_voicemail(self):
        call = self.session(SCREEN, HOLD, "Hello! Please leave a message after the tone.")
        self.assertEqual(call.decision().label, "voicemail")
        self.assertEqual(call.finalize(5000).label, "voicemail")

    def test_interim_greeting_waits_for_final(self):
        for greeting in ("Hello?", "Hello, hello?"):
            with self.subTest(greeting=greeting):
                call = self.session(SCREEN, HOLD)
                call.feed_transcript(greeting, t_ms=1500, final=False)
                self.assertEqual(call.decision().label, "screener")
                self.assertEqual(call.finalize(5000).reason, "possible_pickup")

        call = self.session(CHECK, HOLD)
        call.feed_transcript("Hello?", t_ms=1500, final=False)
        call.feed_transcript("Hello!", t_ms=1800, final=True)
        self.assert_pickup(call, 1800)

    def test_interim_hold_cannot_confirm_pickup(self):
        call = self.session(SCREEN)
        call.feed_transcript(HOLD, t_ms=1000, final=False, utterance_id="hold")
        call.feed_transcript("Hello?", t_ms=1500, final=True, utterance_id="hello")
        self.assertNotEqual(call.decision().label, "human")
        call.feed_transcript(HOLD, t_ms=2000, final=True, utterance_id="hold")
        self.assert_pickup(call, 2000)

    def test_retraction_rebuilds_context(self):
        for key, label, reason in (
            ("0", "uncertain", "insufficient_evidence"),
            ("1", "uncertain", "possible_pickup"),
            ("2", "screener", "automated_assistant"),
        ):
            with self.subTest(key=key):
                call = self.session(SCREEN, HOLD, "Hello?")
                self.assertEqual(call.decision().reason, PICKUP)
                call.feed_transcript("", t_ms=2100, final=True, utterance_id=key, revision=2)
                self.assertNotEqual(call.decision().label, "human")
                self.assertIsNone(call.feed_transcript(HOLD, t_ms=2200, final=True,
                                                      utterance_id=key, revision=1))
                self.assertEqual(call.finalize(5000), Decision(label, "committed", 5000, reason))

    def test_echo_cannot_supply_hold_or_greeting(self):
        for prompt in (HOLD, "Please hold."):
            with self.subTest(prompt=prompt):
                call = self.session(SCREEN)
                call.feed_playback("start", t_ms=600, prompt_text=prompt)
                call.feed_transcript(prompt, t_ms=1000, final=True)
                call.feed_transcript("Hello?", t_ms=1600, final=True)
                self.assertEqual(call.finalize(5000).reason, "possible_pickup")

        for prompt in ("Hello?", "Hello hello?", "Hello, hello, hello?"):
            with self.subTest(prompt=prompt):
                call = self.session(SCREEN, HOLD)
                call.feed_playback("start", t_ms=1100, prompt_text=prompt)
                call.feed_playback("end", t_ms=1200)
                call.feed_transcript(prompt.upper(), t_ms=1500, final=True)
                self.assertEqual(call.decision().label, "screener")
                self.assertEqual(call.finalize(5000).label, "screener")

    def test_greeting_survives_partial_echo_and_tail_expiry(self):
        prompt = "Calling about the afternoon session."
        call = self.session(SCREEN, HOLD)
        call.feed_playback("start", t_ms=1100, prompt_text=prompt)
        call.feed_transcript(prompt + " Hello?", t_ms=1600, final=True)
        self.assert_pickup(call, 1600)

        call = self.session(SCREEN, HOLD)
        call.feed_playback("start", t_ms=1100, prompt_text="Hello?")
        call.feed_playback("end", t_ms=1200)
        call.feed_transcript("Hello?", t_ms=1501, final=True)
        self.assert_pickup(call, 1501)
