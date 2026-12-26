"""English call-opening context for V2, on normalized far-side words."""

import re


# A promise to check on another person is evidence for screening only
# alongside an identity request. Exclude checks on the caller's own schedule.
_RESOURCE = r"(?:the |a )?(?:room|table|slot|hall|item|date|appointment)\b"
_CHECK = re.compile(
    r"\b(?:ill|i will|im going to|let me|i can|while i|well|we will|we can|let us|while we|to) "
    r"(?:just |quickly )?(?:check|see|find out|ask) "
    r"(?:(?:(?:his|her|their|the recipients|\w+s) )?availability\b|"
    r"(?:to see )?(?:if|whether) (?!you\b|youre\b|i\b|im\b|we\b|were\b)"
    rf"(?!{_RESOURCE})"
    r"(?:\w+ ){1,4}(?:available|free|in|around|home|"
    r"(?:can|will|wants? to|able to) (?:answer|talk|speak|pick up|take (?:your |the |this )?call))\b)"
)


def checks_availability(words: str) -> bool:
    return bool(_CHECK.search(words))


def availability_only(words: str) -> bool:
    """A promise alone needs an identity request to establish screening."""
    return bool(_CHECK.fullmatch(words))


# A time reference on a missed-call greeting is not necessarily a report
# of a past conversation. Treat dayparts as ambiguous without a live reply.
_CURRENT = r"(?:this time|(?:right|just) now|at (?:this moment|the moment|this time))"
_MISSED_CALL = re.compile(
    r"\b(?:i|we) (?:missed (?:your|the|this) call|"
    r"(?:couldnt|could not|didnt|did not|wasnt able to|werent able to) "
    r"(?:(?:pick up|answer|take) (?:your call|this call|the call|the phone)|"
    rf"(?:pick up|answer)(?=$| (?:{_CURRENT}|this morning|this afternoon|this evening|today|tonight)\b)))\b"
)


def missed_call_tail(words: str) -> str | None:
    match = _MISSED_CALL.search(words)
    return words[match.end():].strip() if match else None


# Require a dialed recipient or a mailbox status. Bare words like "busy",
# "unavailable" and "closed" also occur in ordinary scheduling discussions.
_CARRIER = re.compile(
    r"\b(?:the )?(?:(?:mobile|wireless|phone|telephone) )?"
    r"(?:customer|subscriber|person|number|party|user) "
    r"(?:(?:that |whom )?you (?:have |are |were )?(?:trying to )?"
    r"(?:call(?:ed|ing)?|dial(?:l?ed|l?ing)?|reach|contact) |youre (?:trying to reach|calling) )"
    r"(?:is (?:currently |temporarily |presently |now )?"
    r"(?:unavailable|not (?:available|reachable|answering|responding|taking calls))|"
    r"isnt (?:reachable|answering|responding|taking calls)|"
    r"(?:cannot|cant|could not|can not) (?:be reached|receive calls|accept calls)|"
    r"(?:has not|hasnt) (?:yet )?set up (?:a |their )?voice ?mail)\b"
    r"|(?:^|\bthe )(?:voice ?mail(?:box)?|mailbox) "
    r"(?:for (?:this|the) (?:number|subscriber) )?"
    r"(?:has not|hasnt|is not|isnt) (?:yet )?(?:been )?(?:set up|activated|configured)\b"
)
_BUSINESS = re.compile(
    r"(?:^were|\bwe are|\bour (?:office|shop|store|business|department|offices) (?:is|are)|"
    r"\b(?:thanks? for calling|thank you for calling|youve reached) (?:\w+ ){0,5}were) "
    r"(?:currently |now )?closed(?:$| for (?:the |today|lunch|business)| today\b| until | right now\b| at (?:this|the) )"
    r"|\b(?:you are calling|youre calling|you (?:have )?called|youve called|reached us|reached our office) "
    r"(?:after|outside|outside of) "
    r"(?:(?:our|normal|regular|usual|posted) )*(?:business|office|opening) hours\b"
    r"|\ball (?:of )?(?:our )?(?:(?:phone )?lines are (?:currently )?(?:busy|engaged|in use)|"
    r"(?:agents|operators|representatives|staff|associates) are (?:currently )?"
    r"(?:busy|unavailable|(?:assisting|helping|serving|with) other (?:customers|callers|clients)))\b"
)
_AWAY = re.compile(
    r"\b(?:im|i am|were|we are) (?:currently )?(?:"
    r"not (?:here|in) (?:right now|at the moment)|"
    r"(?:unavailable|not available) (?:for calls|to (?:answer|take) (?:your|this) call) "
    r"(?:right now|at the moment|at this time)|"
    r"away from (?:my|the|our) (?:phone|desk|office)(?=$| right now| at the moment)|"
    r"out of the office (?:today )?(?:and |so )?(?:i |we )?(?:cant|cannot|wont))\b"
    r"|\b(?:cant|cannot|unable to) (?:make it to|reach) the phone\b"
    r"|\bsorry (?:i|we) (?:couldnt|could not) (?:pick up|answer|take your call)"
    r"(?: your call| the phone)?$"
)
_CASUAL = re.compile(
    r"(?:(?:hi|hey|hello|howdy)(?: there)? )?"
    r"(?:(?:its|this is|youve reached|you have reached) \w+ )?"
    r"(?:you know (?:what to do|the drill)|(?:sorry |looks like )?(?:i|we) missed your call)"
)
_SIGNAL = re.compile(
    r"\b(?:when you hear|after|at|wait for) (?:the |a )?(?:sound of the )?"
    r"(?:beep|tone|chime|signal|buzzer)\b"
)
_CALLBACK = re.compile(
    r"\b(?:ill|well|i will|we will|i can|we can) (?:get back to you|"
    r"(?:call|ring) (?:you )?back|return (?:the|your) call)\b"
)
_INSTRUCTION = re.compile(
    r"(?:^|\bplease |\bkindly |\bjust )(?:leave|record|drop|give|say|tell) (?:me |us )?"
    r"(?:(?:a |your )?(?:note|message|number|details|name|contact)|who you are)\b"
)


def mailbox_greeting(words: str) -> bool:
    if _CARRIER.search(words) or (_BUSINESS.search(words) and " but " not in words):
        return True
    tail = missed_call_tail(words)
    if tail and re.fullmatch(_CURRENT, tail):
        return True
    if _AWAY.search(words) or _CASUAL.fullmatch(words):
        return True
    if _SIGNAL.search(words) and re.search(
        r"\b(?:wait for|record|speak|say|talk|leave|tell|you know what to do)\b", words
    ):
        return True
    return bool(_INSTRUCTION.search(words) and _CALLBACK.search(words))


# Personal reports, questions about prior messages and scheduling replies
# are different from instructions to the caller. Check machine cues first.
_MESSAGE_REPORT = re.compile(
    r"(?:did you|have you|who|i|we|ive|weve) (?:already |just |never |didnt |did not |was |were )?"
    r"(?:get|got|received?|hear|heard|read|check(?:ed)?|leave|left|send|sent|listen(?:ed|ing)? to) "
    r"(?:(?:me|us|my|your|our|a|the|that|this|any|both|voice) )*(?:messages?|voice ?mail)"
    r"(?: (?:earlier|yesterday|last|this|with|about|for|to)(?: \w+){0,4})?"
    r"|(?:i called (?:back )?and )?(?:it|my call|the call) went (?:straight )?to voice ?mail"
    r"|(?:can|could|may) i take (?:down )?a message(?: for \w+)?"
)
_SCHEDULE = re.compile(
    rf"(?:i (?:know|remember) your name )?(?:ill|let me|i can) (?:see|check) (?:if|whether) "
    rf"{_RESOURCE} is (?:free|available)|"
    r"(?:im|i am|were|we are) (?:not available|unavailable|busy|away from my desk) "
    r"(?:for (?:a|the|that|my) (?:shift|meeting|appointment|interview)|"
    r"(?:on )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|tomorrow)(?: \w+){0,3}"
    r"|(?:are you|when are you|let me know when (?:youre|you are)) (?:still )?"
    r"(?:available|free|busy)(?: \w+){0,5}"
    r"|(?:we|they) were closed(?: \w+){0,5}"
)


def discussing_messages_or_plans(words: str) -> bool:
    reply = re.sub(r"^(?:hi|hey|hello|yes|sorry) ", "", words)
    return bool(_MESSAGE_REPORT.fullmatch(reply) or _SCHEDULE.fullmatch(reply))
