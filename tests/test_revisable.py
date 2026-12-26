import unittest

from whoanswered.fixtures import FRAME_BYTES, FRAME_MS, SILENT_FRAME
from whoanswered.revisable import Decision, V2Detector


class RevisableTest(unittest.TestCase):
    def setUp(self):
        self.session = V2Detector().start()

    def test_importable_from_package_root(self):
        import whoanswered

        self.assertIs(whoanswered.V2Detector, V2Detector)

    def test_interim_and_final_can_be_replaced_even_after_final(self):
        session = self.session
        feed = session.feed_transcript
        interim = feed("Leave a message", t_ms=50, is_final=False, utterance_id="a", revision=1)
        self.assertEqual(interim, Decision("voicemail", "provisional", 50, "voicemail_phrase"))
        human = feed("Hi, this is Lin.", t_ms=200, is_final=True, utterance_id="a", revision=3)
        self.assertEqual((human.label, human.state), ("human", "provisional"))
        for revision in (3, 2, 0):
            self.assertIsNone(feed("At the beep", t_ms=300, is_final=True,
                                   utterance_id="a", revision=revision))
            self.assertIs(session.decision(), human)
        correction = feed("Hello?", t_ms=400, is_final=True, utterance_id="a", revision=4)
        self.assertEqual(correction.label, "uncertain")
        self.assertEqual(session.finalize(500).label, "uncertain")

    def test_late_revision_keeps_turn_order_and_retraction_restores_previous_turn(self):
        feed = self.session.feed_transcript
        feed("Record your name", t_ms=120, is_final=True, utterance_id="a", revision=1)
        feed("Hi, this is Cal.", t_ms=200, is_final=True, utterance_id="b", revision=1)
        self.assertIsNone(feed("After the tone", t_ms=220, is_final=True, utterance_id="a", revision=2))
        self.assertEqual(self.session.decision().label, "human")
        update = feed("", t_ms=260, is_final=True, utterance_id="b", revision=2)
        self.assertEqual(update.label, "voicemail")

    def test_final_mailbox_cue_can_yield_to_a_later_conversation(self):
        s = self.session
        mailbox = s.feed_transcript("I am not available.", t_ms=500, final=True)
        self.assertEqual((mailbox.label, mailbox.state), ("voicemail", "provisional"))
        human = s.feed_transcript("Can you hear me now?", t_ms=900, final=True)
        self.assertEqual((human.label, human.state), ("human", "provisional"))
        self.assertEqual(s.finalize(1000).label, "human")

    def test_legacy_final_flag_anonymous_partial_and_cutoff(self):
        s = self.session
        s.feed_transcript("Leave a message", t_ms=100, final=False)
        self.assertEqual(s.feed_transcript("One moment", t_ms=140, final=True).label, "uncertain")
        s.feed_transcript("Hi, what time is it?", t_ms=160, final=True)
        s.feed_transcript("Leave your message", t_ms=2000, final=True)
        result = s.feed_event("cutoff", t_ms=2000)
        self.assertEqual(result, Decision("voicemail", "committed", 2000, "voicemail_phrase"))
        self.assertIsNone(s.feed_transcript("Hey, who called?", t_ms=2010, final=True))
        self.assertIsNone(s.feed_audio(b"", t_ms=2020, stream_ok=False))
        self.assertIsNone(s.feed_event("call_completed", t_ms=2200))
        self.assertIs(s.finalize(3000), result)

    def test_prompt_replaces_bad_partial_and_keeps_version_through_tail(self):
        s = V2Detector(echo_tail_ms=50).start()
        prompt = "Hi, who's on line 2?"
        s.feed_playback("start", prompt_text=prompt, t_ms=10)
        s.feed_transcript("At the beep", t_ms=40, is_final=False, utterance_id="a", revision=1)
        echo = s.feed_transcript("HI WHO’S ON LINE 2", t_ms=80, is_final=True, utterance_id="a", revision=2)
        self.assertEqual(echo.label, "uncertain")
        s.feed_playback("end", t_ms=100)
        self.assertIsNone(s.feed_transcript(prompt, t_ms=150, final=True))
        self.assertIsNone(s.feed_transcript("At the beep", t_ms=151, is_final=True,
                                            utterance_id="a", revision=1))
        self.assertEqual(s.feed_transcript(prompt, t_ms=152, final=True).label, "human")

    def test_one_changed_word_is_barge_in_and_unknown_prompt_keeps_speech(self):
        for prompt in ("Hi, who is on line 1?", None):
            s = V2Detector().start()
            s.feed_playback("start", prompt_text=prompt, t_ms=100)
            result = s.feed_transcript("Hi, who is on line 2?", t_ms=400, final=True)
            self.assertEqual(result.label, "human")

    def test_partial_echo_during_playback_and_tail_then_after_expiry(self):
        s = self.session
        phrase = "Please state your name and reason for calling"
        s.feed_playback("start", t_ms=0, prompt_text=f"Welcome. {phrase}, then wait.")
        self.assertIsNone(s.feed_transcript(phrase.lower(), t_ms=300, final=False))
        s.feed_playback("end", t_ms=400)
        self.assertIsNone(s.feed_transcript(phrase, t_ms=700, final=True))
        self.assertEqual(s.feed_transcript(phrase, t_ms=701, final=True).label, "screener")

    def test_mixed_echo_keeps_barge_in_on_either_side(self):
        for text, expected in (
            ("Record your name. Hello, this is Pat.", "human"),
            ("Hi, is this the front desk? Record your name.", "human"),
            ("Record your name, then leave your message.", "voicemail"),
        ):
            with self.subTest(text=text):
                s = V2Detector().start()
                s.feed_playback("start", t_ms=0, prompt_text="Please record your name now.")
                s.feed_transcript(text, t_ms=200, final=True)
                self.assertEqual(s.finalize(500).label, expected)

    def test_short_real_words_survive_prompt_filter(self):
        for word in ("yes", "hello"):
            s = V2Detector(silence_ms=20).start()
            s.feed_audio(SILENT_FRAME, t_ms=20)
            s.feed_playback("start", t_ms=20, prompt_text="Hello, please say yes.")
            self.assertEqual(s.feed_transcript(word, t_ms=30, final=True).label, "uncertain")
            self.assertEqual(s.finalize(40).label, "uncertain")

    def test_delayed_start_one_missing_frame_jitter_and_duplicates(self):
        for times in ((40, 60, 80), (20, 60, 80), (53, 76, 91)):
            with self.subTest(times=times):
                s = V2Detector(silence_ms=60).start()
                for t_ms in times[:2]:
                    self.assertIsNone(s.feed_audio(SILENT_FRAME, t_ms=t_ms))
                    self.assertIsNone(s.feed_audio(SILENT_FRAME, t_ms=t_ms))
                self.assertEqual(s.feed_audio(SILENT_FRAME, t_ms=times[2]).label, "silence")
                self.assertEqual(s.finalize(times[2]).label, "silence")

    def test_cutoff_lag_tolerance_counts_only_received_frames(self):
        for silence_ms, cutoff, expected in (
            (1980, 2000, "silence"), (2000, 2000, "uncertain"),
            (1980, 2040, "silence"), (1980, 2041, "uncertain"),
        ):
            with self.subTest(silence=silence_ms, cutoff=cutoff):
                s = V2Detector(silence_ms=silence_ms).start()
                for t_ms in range(FRAME_MS, 2000, FRAME_MS):
                    s.feed_audio(SILENT_FRAME, t_ms=t_ms)
                self.assertEqual(s.finalize(cutoff).label, expected)
        self.assertEqual(self.session.finalize(2000).label, "uncertain")

    def test_configured_gap_limit_applies_between_frames_and_at_finalize(self):
        with self.assertRaises(ValueError):
            V2Detector(gap_tolerance_ms=-1)
        for arrival, cutoff, expected in (
            (65, 110, "silence"), (66, 90, "uncertain"), (65, 111, "uncertain"),
        ):
            s = V2Detector(gap_tolerance_ms=25, silence_ms=40).start()
            s.feed_audio(SILENT_FRAME, t_ms=20)
            s.feed_audio(SILENT_FRAME, t_ms=arrival)
            self.assertEqual(s.finalize(cutoff).label, expected)

    def test_contiguous_audio_up_to_cutoff_is_not_loss_with_zero_tolerance(self):
        s = V2Detector(gap_tolerance_ms=0).start()
        for t_ms in range(0, 1000, FRAME_MS):
            s.feed_audio(SILENT_FRAME, t_ms=t_ms)
        self.assertEqual(s.finalize(1000).label, "silence")

    def test_connect_pop_only_resets_quiet_but_consecutive_activity_blocks_silence(self):
        for active, expected in ((1, "silence"), (2, "uncertain")):
            s = V2Detector(silence_ms=60).start()
            for i in range(1, active + 1):
                s.feed_audio(bytes(FRAME_BYTES), t_ms=20 * i)
            for i in (1, 2):
                self.assertIsNone(s.feed_audio(SILENT_FRAME, t_ms=20 * (active + i)))
            last = 20 * (active + 3)
            s.feed_audio(SILENT_FRAME, t_ms=last)
            self.assertEqual(s.finalize(last).label, expected)

    def test_activity_and_unclassified_speech_withdraw_silence(self):
        for audio in (True, False):
            s = V2Detector(silence_ms=20).start()
            self.assertEqual(s.feed_audio(SILENT_FRAME, t_ms=20).label, "silence")
            if audio:
                update = s.feed_audio(bytes(FRAME_BYTES), t_ms=40)
            else:
                update = s.feed_transcript("Hello?", t_ms=40, is_final=True)
                s.feed_audio(SILENT_FRAME, t_ms=40)
            self.assertEqual(update.label, "uncertain")
            self.assertEqual(s.finalize(40).label, "uncertain")

    def test_real_loss_withdraws_name_greeting_but_keeps_later_final_instruction(self):
        for loss in ("stop", "gap", "flag"):
            with self.subTest(loss=loss):
                s = V2Detector(silence_ms=20).start()
                s.feed_audio(SILENT_FRAME, t_ms=20)
                s.feed_transcript("Hi, this is Kai.", t_ms=30, final=True)
                if loss == "stop":
                    update = s.feed_event("stop", t_ms=40)
                elif loss == "gap":
                    update = s.feed_audio(SILENT_FRAME, t_ms=100)
                else:
                    update = s.feed_audio(b"", t_ms=40, stream_ok=False)
                self.assertEqual((update.label, update.state), ("uncertain", "provisional"))
                s.feed_audio(SILENT_FRAME, t_ms=120)
                s.feed_transcript("After the tone", t_ms=130, final=False)
                self.assertEqual(s.decision().label, "uncertain")
                s.feed_transcript("After the tone", t_ms=160, final=True)
                self.assertEqual(s.finalize(180).label, "voicemail")

    def test_loss_preserves_strong_finals_but_never_infers_silence(self):
        for text, label in (("Leave your message", "voicemail"), ("Record your name", "screener"),
                            ("I can talk now.", "human"), ("You've reached Jay", "uncertain"),
                            ("", "uncertain")):
            with self.subTest(text=text):
                s = V2Detector(silence_ms=20).start()
                s.feed_audio(SILENT_FRAME, t_ms=20)
                s.feed_transcript(text, t_ms=30, final=True)
                s.feed_audio(b"", t_ms=40, stream_ok=False)
                self.assertEqual(s.decision().label, label)
                self.assertEqual(s.finalize(2000).label, label)

    def test_cutoff_recovers_earlier_final_unless_a_pickup_is_possible(self):
        for earlier, later, final, expected in (
            ("Record your name", "You've reached Sam.", True, "screener"),
            ("Leave your message", "Record your name", False, "voicemail"),
            ("Hi, this is Kay.", "You've reached Kay.", True, "human"),
            ("Hi, this is Kay.", "Leave a message", False, "uncertain"),
            ("Record your name", "Hello, this is Kim.", False, "uncertain"),
            ("Record your name", "Hello?", False, "uncertain"),
            ("Leave your message", "Can you hear me?", False, "uncertain"),
            ("Record your name", "Hi, this is Kim.", True, "human"),
        ):
            with self.subTest(earlier=earlier, later=later, final=final):
                s = V2Detector().start()
                s.feed_transcript(earlier, t_ms=100, final=True)
                s.feed_transcript(later, t_ms=700, final=final)
                self.assertEqual(s.finalize(800).label, expected)

    def test_cutoff_does_not_resurrect_a_replaced_final(self):
        s = self.session
        s.feed_transcript("Record your name", t_ms=100, final=True, utterance_id="a", revision=1)
        s.feed_transcript("At the beep", t_ms=700, final=False, utterance_id="a", revision=2)
        self.assertEqual(s.finalize(800).label, "uncertain")

    def test_isolation_and_missing_declared_audio(self):
        detector = V2Detector()
        first, second = detector.start(), detector.start()
        first.feed_event("start", t_ms=0)
        first.feed_transcript("Hi, this is Kai.", t_ms=100, final=True)
        self.assertEqual(second.decision().label, "uncertain")
        self.assertEqual(first.finalize(2000).label, "uncertain")
        second.feed_event("call_completed", t_ms=160)
        self.assertEqual(second.finalize(2000).t_ms, 160)


class RevisablePhraseTest(unittest.TestCase):
    """Independently authored English openings and near misses."""

    def check_openings(self, expected, *openings):
        for text in openings:
            with self.subTest(text=text):
                s = V2Detector().start()
                s.feed_transcript(text, t_ms=350, is_final=True)
                self.assertEqual(s.decision().label, expected)
                self.assertEqual(s.finalize(2000).label, expected)

    def test_automated_role_overrides_a_conversational_question(self):
        self.check_openings(
            "screener",
            "Hello there! Virtual assistant taking calls for the library. How may I assist?",
            "I'm Nia's AI assistant. How can I help you this afternoon?",
            "Hi, this is Finch, an automated receptionist. Can I help you?",
            "You've reached the digital phone assistant for the workshop.",
            "Good morning, I am your call screening assistant. Who's calling?",
            "hi im olive your virtual assistant how can i help",
            "My name is Kit. I'm a digital receptionist. How can I assist?",
        )

    def test_desk_pickup_and_mentions_of_an_assistant(self):
        self.check_openings(
            "human",
            "West wing front desk, how can I help you?",
            "How may I assist you today?",
            "My virtual assistant is offline. Can I help you?",
            "Hello, did you get through to my assistant?",
            "I'm using a virtual assistant for notes. How can I help?",
        )
        self.check_openings(
            "uncertain",
            "Could you put your automated assistant back on?",
            "I'm calling about the virtual assistant.",
            "Our digital assistant takes care of appointments.",
            "Your automated assistant sent me to the wrong desk.",
            "A virtual assistant gave me that extension.",
        )

    def test_split_assistant_question_is_revisable(self):
        for correction in (True, False):
            s = V2Detector().start()
            s.feed_transcript("This is the automated assistant.", t_ms=100,
                              final=True, utterance_id="intro", revision=1)
            s.feed_transcript("How can I help?", t_ms=350, final=True)
            self.assertEqual(s.decision().label, "screener")
            if correction:
                s.feed_transcript("This is the book desk.", t_ms=440,
                                  final=True, utterance_id="intro", revision=2)
                self.assertEqual(s.decision().label, "human")
            else:
                s.feed_transcript("Pia speaking.", t_ms=560, final=True)
            self.assertEqual(s.finalize(1800).label, "human")

    def test_screening_identity_and_connection_take_priority_over_beep(self):
        self.check_openings(
            "screener",
            "After the beep, give your full name before I put you through.",
            "Tell me who you are and what this call is about.",
            "May I have your name and the purpose of your call?",
            "Introduce yourself so I can see if Mae is available.",
            "Please state your name before I connect this call.",
            "Please say who is calling.",
            "Kindly state the reason for your call.",
        )

    def test_conversational_pickups(self):
        self.check_openings(
            "human",
            "This is Inez speaking.",
            "Good evening, Ravi here.",
            "Jo speaking!",
            "Speaking.",
            "Yes, go ahead.",
            "May I ask who's calling?",
            "Who am I speaking with?",
            "That's me, what do you need?",
            "I can hear you just fine.",
        )

    def test_mailbox_variants(self):
        self.check_openings(
            "voicemail",
            "The subscriber you called is currently unavailable.",
            "We can't get to the phone right now.",
            "Sorry I missed your call.",
            "You've reached the voicemail of the ceramics studio.",
            "My mailbox is full.",
            "Please leave me a brief message.",
            "You've reached Dana, I'm not available at the moment.",
            "Leave your name, number and a good time to call.",
            "hi you have reached theo please leave a voice message",
            "Kindly record your name and number at the tone.",
            "Leave your callback number and I'll return your call.",
        )

    def test_conversation_about_messages_or_schedules_is_not_an_instruction(self):
        for text in (
            "I didn't leave a message about the bus.",
            "I tried to leave your message with the host.",
            "I didn't record anything or leave a message.",
            "I never left a note and didn't leave a message after the beep.",
            "Could you please leave a message for my cousin?",
            "I know your name and why you're calling.",
            "Why would I leave a message?",
            "I am not available Friday morning.",
            "I'm not available for a meeting until noon.",
            "Those seats are not available.",
            "Are you calling about my voicemail?",
            "Would you say your name again? I missed it.",
        ):
            with self.subTest(text=text):
                alone = V2Detector().start()
                alone.feed_transcript(text, t_ms=200, final=True)
                self.assertIn(alone.finalize(2000).label, ("human", "uncertain"))
                s = V2Detector().start()
                s.feed_transcript("This is Robin.", t_ms=200, final=True)
                s.feed_transcript(text, t_ms=450, final=True)
                self.assertEqual(s.finalize(2000).label, "human")

    def test_no_decision_from_vague_openings(self):
        self.check_openings("uncertain", "I'm sorry.", "Hi there.", "One second.", "Not speaking.")

    def test_returning_a_call_vs_mailbox_apology(self):
        self.check_openings(
            "human",
            "Hi, sorry I missed your call, what's up?",
            "Sorry we missed your call. I'm calling you back now.",
            "I missed your call earlier. Can you hear me?",
        )
        self.check_openings(
            "voicemail",
            "Sorry we missed your call.",
            "Sorry I missed your call. Please record a short message.",
        )

    def test_name_requires_evidence_beyond_an_introductory_verb(self):
        self.check_openings(
            "uncertain",
            "Hi, this is voicemail.",
            "Hello, I'm away.",
            "Hi, I am out of the office.",
            "Hello, this is the answering service.",
            "Hi, I'm unavailable until Monday.",
            "This is temporary.",
        )
        self.check_openings("human", "Hi, this is Jun.", "Hello, I'm Priya.", "Orla speaking.")

    def test_assistant_context_across_fillers_and_prefaced_offers(self):
        for filler in ((), ("Thanks for calling.",), ("Just a second.", "Thank you.")):
            for offer in ("Sure, how can I help you today?", "How may I assist?",
                          "Of course, can I help you?", "What can I do for you?"):
                with self.subTest(filler=filler, offer=offer):
                    s = V2Detector().start()
                    s.feed_transcript("I'm your digital receptionist.", t_ms=100, final=True)
                    for i, text in enumerate((*filler, offer), 1):
                        s.feed_transcript(text, t_ms=100 + i * 100, final=True)
                        self.assertEqual(s.decision().label, "screener")
                    self.assertEqual(s.finalize(1900).label, "screener")
        self.check_openings("human", "Sure, how can I help you today?", "Of course, can I help you?")

    def test_assistant_context_ends_with_handoff_or_retraction(self):
        for handoff in ("Lee speaking.", "Hi, this is Ada. How can I help?", "Can you hear me?"):
            with self.subTest(handoff=handoff):
                s = V2Detector().start()
                s.feed_transcript("I'm a virtual assistant.", t_ms=100, final=True)
                s.feed_transcript("Thanks for calling.", t_ms=200, final=True)
                s.feed_transcript("Sure, how can I help?", t_ms=300, final=True)
                s.feed_transcript(handoff, t_ms=500, final=True)
                self.assertEqual(s.decision().label, "human")
                self.assertEqual(s.finalize(2000).label, "human")

        s = V2Detector().start()
        s.feed_transcript("This is the AI receptionist.", t_ms=100, final=True, utterance_id="a", revision=1)
        s.feed_transcript("Thank you for waiting.", t_ms=200, final=True)
        s.feed_transcript("Certainly, how may I assist?", t_ms=300, final=True)
        self.assertEqual(s.decision().label, "screener")
        s.feed_transcript("This is the service desk.", t_ms=400, final=True, utterance_id="a", revision=2)
        self.assertEqual(s.finalize(2000).label, "human")

    def test_affiliation_vs_automated_self_description(self):
        self.check_openings(
            "uncertain",
            "Hi, I'm from the virtual assistant team.",
            "I'm with the digital receptionist project.",
            "I work on an AI assistant for schools.",
        )
        self.check_openings(
            "screener", "Hi, I'm the virtual assistant.", "I'm Fern, your digital receptionist.",
            "I'm Ray, a virtual assistant for the east office. How can I help?",
        )

    def test_system_status_vs_role_opening(self):
        self.check_openings(
            "uncertain",
            "Hello, the automated system for billing is down.",
            "The virtual assistant for our lab stopped responding.",
            "Our automated attendant is under repair.",
        )
        self.check_openings(
            "screener",
            "Hello, this is the automated system for billing.",
            "Virtual assistant answering calls for the lab. How can I help?",
        )

    def test_call_management_is_ambiguous_even_with_a_help_offer(self):
        self.check_openings(
            "uncertain",
            "Hi, I help manage calls for Ravi. How may I help you?",
            "I handle incoming calls on behalf of the clinic. Can I help you?",
            "I'm answering calls for the garage. What can I do for you?",
        )
        self.check_openings(
            "human",
            "I manage bookings for the clinic. How may I help you?",
            "Hi, I help with orders. Can I help you?",
        )

    def test_recipient_choice_vs_a_request_for_a_callback(self):
        self.check_openings(
            "screener",
            "Give your name after the beep so they can decide whether to answer.",
            "After the tone, tell me who you are so Jo can choose if she wants to take the call.",
        )
        self.check_openings(
            "voicemail",
            "Leave your name and number after the beep so I can call back.",
            "After the tone, give your name so we can decide when to return your call.",
        )
