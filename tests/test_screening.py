import unittest

from fixtures.evaluate_pickups import ROOT, evaluate
from fixtures.evaluate_v4 import FRAMES
from whoanswered import V2Detector
from whoanswered.revisable import Decision


CHECK = "Say your name and why you're calling so I can check if they can answer."
ASSISTANT = "I'm a virtual assistant for incoming calls. Who is calling?"
MESSAGE = "Sorry, they can't take this call. Leave a message after the tone."
TAKING_MESSAGE = "screener_taking_message"


class ScreeningTest(unittest.TestCase):
    def assert_live_and_final(self, call, label, reason):
        self.assertEqual((call.decision().label, call.decision().reason), (label, reason))
        self.assertEqual(call.finalize(5000), Decision(label, "committed", 5000, reason))

    def test_screening_then_recording_changes_reason_without_changing_label(self):
        for opening in (CHECK, ASSISTANT, "Identify yourself before I connect you.",
                        "This call is being screened for the recipient."):
            for later in (MESSAGE, "After the tone.", "Please leave a message.",
                          "Unfortunately they cannot pick up at the moment.",
                          "They're unavailable.", "Would you like to leave a message?",
                          "They're not available. I can take a message for them."):
                with self.subTest(opening=opening, later=later):
                    call = V2Detector().start()
                    call.feed_transcript(opening, t_ms=1400, final=True)
                    self.assertEqual(call.decision().label, "screener")
                    update = call.feed_transcript(later, t_ms=3100, final=True)
                    self.assertEqual(update, Decision("screener", "provisional", 3100, TAKING_MESSAGE))
                    self.assert_live_and_final(call, "screener", TAKING_MESSAGE)

    def test_bare_requests_do_not_latch_across_mailbox_turns(self):
        for request in ("Please say your name and reason for calling.", "Please state your name."):
            with self.subTest(request=request):
                call = V2Detector().start()
                call.feed_transcript("Sorry we missed you.", t_ms=500, final=True)
                call.feed_transcript(request, t_ms=1700, final=True)
                self.assertEqual(call.decision().label, "screener")
                call.feed_transcript("Leave it after the tone.", t_ms=2500, final=True)
                self.assert_live_and_final(call, "voicemail", "voicemail_phrase")

    def test_retracting_turn_zero_releases_screening(self):
        for weak in (False, True):
            with self.subTest(weak=weak):
                call = V2Detector().start()
                call.feed_transcript(ASSISTANT, t_ms=800, final=True, utterance_id="0", revision=1)
                if weak:
                    call.feed_transcript("Say your name and why you are calling.", t_ms=1200,
                                         final=True, utterance_id="1")
                call.feed_transcript("Please leave a message after the tone.", t_ms=2200,
                                     final=True, utterance_id="2")
                self.assertEqual(call.decision().reason, TAKING_MESSAGE)
                update = call.feed_transcript("", t_ms=2800, final=True, utterance_id="0", revision=2)
                self.assertEqual(update, Decision("voicemail", "provisional", 2800, "voicemail_phrase"))
                self.assert_live_and_final(call, "voicemail", "voicemail_phrase")

    def test_explicit_mailbox_replaces_screening(self):
        for announcement in (
            "You've reached the night desk.",
            "You have reached the west room. Please leave a message.",
            "This is voicemail. Leave a message after the beep.",
            "The mailbox is full.",
            "Your call has been forwarded.",
            "Record your message after the tone.",
            "Please record a brief message.",
            "I can't come to the phone. Leave a message after the tone.",
        ):
            with self.subTest(announcement=announcement):
                call = V2Detector().start()
                call.feed_transcript(CHECK, t_ms=900, final=True)
                call.feed_transcript(announcement, t_ms=2400, final=True)
                self.assert_live_and_final(call, "voicemail", "voicemail_phrase")

    def test_retracting_mailbox_takeover_restores_screener_offer(self):
        call = V2Detector().start()
        call.feed_transcript(ASSISTANT, t_ms=700, final=True)
        call.feed_transcript("Your call is being forwarded.", t_ms=1500, final=True, utterance_id="transfer")
        call.feed_transcript(MESSAGE, t_ms=2300, final=True)
        self.assertEqual(call.decision().label, "voicemail")
        call.feed_transcript("", t_ms=2500, final=True, utterance_id="transfer")
        self.assert_live_and_final(call, "screener", TAKING_MESSAGE)

    def test_message_revision_and_stream_loss(self):
        call = V2Detector().start()
        call.feed_transcript(CHECK, t_ms=900, final=True)
        call.feed_transcript(MESSAGE, t_ms=1800, final=False, utterance_id="offer")
        self.assertEqual(call.decision().reason, TAKING_MESSAGE)
        call.feed_event("stop", t_ms=2000)
        self.assertEqual(call.decision().reason, "screening_availability")
        call.feed_transcript(MESSAGE, t_ms=2500, final=True, utterance_id="offer")
        self.assertEqual(call.decision().reason, TAKING_MESSAGE)
        call.feed_transcript("", t_ms=2900, final=True, utterance_id="offer")
        self.assert_live_and_final(call, "screener", "screening_availability")

    def test_echo_correction_or_retraction_removes_screening(self):
        for correction in ("", "The line is open.", CHECK):
            with self.subTest(correction=correction):
                call = V2Detector().start()
                call.feed_transcript(CHECK, t_ms=800, final=True, utterance_id="a", revision=1)
                call.feed_transcript(MESSAGE, t_ms=2200, final=True)
                self.assertEqual(call.decision().reason, TAKING_MESSAGE)
                call.feed_playback("start", prompt_text=CHECK, t_ms=2300)
                call.feed_playback("end", t_ms=2400)
                call.feed_transcript(correction, t_ms=2700, final=True, utterance_id="a", revision=3)
                self.assertIsNone(call.feed_transcript(ASSISTANT, t_ms=2800, final=True,
                                                      utterance_id="a", revision=2))
                self.assert_live_and_final(call, "voicemail", "voicemail_phrase")

    def test_echo_cannot_start_screening_or_message_taking(self):
        call = V2Detector().start()
        call.feed_playback("start", prompt_text=ASSISTANT, t_ms=100)
        call.feed_transcript(ASSISTANT, t_ms=800, final=True)
        call.feed_transcript(MESSAGE, t_ms=2000, final=True)
        self.assert_live_and_final(call, "voicemail", "voicemail_phrase")

        call = V2Detector().start()
        call.feed_transcript(ASSISTANT, t_ms=800, final=True)
        call.feed_playback("start", prompt_text=MESSAGE, t_ms=900)
        call.feed_transcript(MESSAGE, t_ms=2000, final=True)
        self.assert_live_and_final(call, "screener", "automated_assistant")

    def test_split_screening_needs_both_surviving_finals(self):
        call = V2Detector().start()
        call.feed_transcript("Who is on the line?", t_ms=500, final=True, utterance_id="id")
        check = "I will check if the host can pick up."
        call.feed_transcript(check, t_ms=1200, final=False, utterance_id="check")
        call.feed_transcript(MESSAGE, t_ms=2400, final=True)
        self.assertEqual(call.decision().label, "voicemail")
        call.feed_transcript(check, t_ms=2500, final=True, utterance_id="check")
        self.assertEqual(call.decision().reason, TAKING_MESSAGE)
        call.feed_transcript("", t_ms=2600, final=True, utterance_id="id")
        self.assert_live_and_final(call, "voicemail", "voicemail_phrase")

    def test_interim_or_classifier_alone_cannot_override_mailbox(self):
        for opening, final in ((CHECK, False), ("Hold while I locate the recipient.", True)):
            with self.subTest(opening=opening):
                call = V2Detector().start()
                call.feed_transcript(opening, t_ms=900, final=final, utterance_id="a")
                self.assertEqual(call.decision().label, "screener")
                if final:
                    self.assertEqual(call.decision().reason, "text_classifier")
                call.feed_transcript(MESSAGE, t_ms=2600, final=True, utterance_id="b")
                self.assert_live_and_final(call, "voicemail", "voicemail_phrase")

    def test_mailbox_identity_request_is_not_screening(self):
        for greeting in (MESSAGE, "Please leave your name and reason for calling.",
                         "Please leave your name and the reason you're calling.",
                         "This is my voicemail. Please state your name and why you're calling.",
                         "After the beep, record your name and reason for calling."):
            with self.subTest(greeting=greeting):
                call = V2Detector().start()
                call.feed_transcript(greeting, t_ms=2000, final=True)
                self.assert_live_and_final(call, "voicemail", "voicemail_phrase")

    def test_mailbox_then_identity_request_in_one_or_two_turns(self):
        intro = "I'm unavailable right now."
        request = "Please say your name and the reason for this call."
        for turns in ((intro, request), (f"{intro} {request}",)):
            with self.subTest(turns=turns):
                call = V2Detector().start()
                for i, text in enumerate(turns, 1):
                    call.feed_transcript(text, t_ms=i * 1400, final=True)
                self.assert_live_and_final(call, "voicemail", "voicemail_phrase")

    def test_handoff_ends_screening_context(self):
        for further_message in (False, True):
            call = V2Detector().start()
            call.feed_transcript(ASSISTANT, t_ms=600, final=True)
            call.feed_transcript(MESSAGE, t_ms=2000, final=True)
            call.feed_transcript("Hello, I can hear you now.", t_ms=3100, final=True)
            if further_message:
                call.feed_transcript(MESSAGE, t_ms=4300, final=True)
                self.assert_live_and_final(call, "voicemail", "voicemail_phrase")
            else:
                self.assert_live_and_final(call, "human", "conversational_reply")

    def test_verified_beep_commits_once_with_or_without_screening(self):
        for turns, screened in (
            ((CHECK, MESSAGE), True),
            ((MESSAGE,), False),
            ((CHECK, "Your call has been forwarded.", MESSAGE), False),
            (("Please say your name and why you're calling.",), False),
        ):
            call = V2Detector().start()
            for t in range(20, 1020, 20):
                call.feed_audio(FRAMES["speech"], t_ms=t)
            for i, text in enumerate(turns):
                call.feed_transcript(text, t_ms=1000 + i * 5, final=True)
            for t in range(1020, 1220, 20):
                call.feed_audio(FRAMES["tone"], t_ms=t)
            result = call.feed_audio(FRAMES["quiet"], t_ms=1220)
            label, reason = ("screener", TAKING_MESSAGE) if screened else ("voicemail", "beep_after_speech")
            self.assertEqual(result, Decision(label, "committed", 1220, reason))
            self.assertIs(call.finalize(5000), result)

    def test_synthetic_screening_scripts(self):
        report = evaluate("dev", root=ROOT.with_name("screening"))
        for case in report["cases"]:
            self.assertEqual(case["actual"], case["expected"], case)
            if case["expected"] == "screener":
                self.assertEqual(case["reason"], TAKING_MESSAGE)
