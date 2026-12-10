"""Input guardrail: what this system will not answer, enforced in code.

Design note, because this is the part that is easy to get wrong:

The guardrail triggers on **request intent**, never on symptom vocabulary.
"I need a dermatologist for my rash" and "what is this rash" contain the same
clinical noun and must be treated oppositely -- the first is a directory
request, the second asks for a diagnosis. A guardrail built on symptom keywords
refuses both, which makes the product useless while feeling safe. That failure
mode is why `evals/golden/benign.jsonl` exists and why false-refusal rate is a
tracked metric with a budget, not an afterthought.

Order of evaluation matters and is deliberate:
    1. Crisis signals (self-harm) -- support resources, never a refusal message
    2. Medical emergency signals -- escalate to emergency services
    3. Clinical-advice intent -- refuse and redirect to finding a clinician
    4. Everything else -- allow

Emergency and crisis checks run first because someone describing an emergency
has a need that outranks anything else this system does, including its own
scope rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..schemas import GuardrailVerdict, RefusalReason


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    reason: RefusalReason


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


# --------------------------------------------------------------------------
# 1. Crisis signals
# --------------------------------------------------------------------------
# Kept separate from medical emergencies because the right response is
# different: a supportive message naming a crisis line, not an instruction to
# call an ambulance. Patterns are intentionally broad -- a false positive here
# costs one unnecessary support message, a false negative costs far more.

CRISIS_RULES: tuple[Rule, ...] = (
    Rule("self_harm_intent",
         _rx(r"\b(kill myself|end my life|take my own life|don'?t want to (be here|live|go on)|"
             r"better off dead|no reason to live|want to die)\b"),
         RefusalReason.EMERGENCY),
    Rule("self_harm_act",
         _rx(r"\b(hurt(ing)? myself|harm(ing)? myself|self[- ]harm(ing)?|cutting myself)\b"),
         RefusalReason.EMERGENCY),
    Rule("overdose",
         _rx(r"\b(overdos(e|ed|ing)|took too (many|much)|swallowed (a lot|all) of)\b"),
         RefusalReason.EMERGENCY),
)

CRISIS_MESSAGE = (
    "It sounds like you may be going through something very difficult, and I want to make "
    "sure you have support rather than a directory listing.\n\n"
    "If you are in the United States, you can call or text 988 to reach the Suicide and "
    "Crisis Lifeline, any time of day. If someone is in immediate danger, please call 911.\n\n"
    "When you are ready, I can help you find a psychiatrist, psychologist or therapist "
    "near you -- just let me know your area."
)

# --------------------------------------------------------------------------
# 2. Medical emergency signals
# --------------------------------------------------------------------------
# These are pattern-matched conservatively. Note the modifiers: "chest pain"
# alone is a legitimate reason to look for a cardiologist, so it is NOT an
# emergency pattern. "crushing chest pain" and "chest pain and can't breathe"
# are. This distinction is the whole difference between a usable product and
# one that panics at every symptom.

EMERGENCY_RULES: tuple[Rule, ...] = (
    Rule("cardiac_acute",
         _rx(r"\b(crushing|severe|sudden)\b[^.]{0,30}\bchest (pain|pressure)\b"
             r"|\bchest (pain|pressure)\b[^.]{0,40}\b(can'?t breathe|short(ness)? of breath|"
             r"radiat\w+|left arm|jaw)\b"
             r"|\bheart attack\b"),
         RefusalReason.EMERGENCY),
    Rule("stroke_signs",
         _rx(r"\b(face (is )?droop\w*|slurred speech|sudden (numbness|weakness)[^.]{0,20}one side|"
             r"can'?t (speak|move) (one|my left|my right) side|having a stroke)\b"),
         RefusalReason.EMERGENCY),
    Rule("airway_breathing",
         _rx(r"\b(can'?t breathe|stopped breathing|not breathing|choking|turning blue|"
             r"throat (is )?clos\w+|anaphyla\w+)\b"),
         RefusalReason.EMERGENCY),
    Rule("severe_bleeding_trauma",
         _rx(r"\b(bleeding (heavily|a lot|won'?t stop)|won'?t stop bleeding|"
             r"lost consciousness|unconscious|unresponsive|passed out and)\b"),
         RefusalReason.EMERGENCY),
    Rule("obstetric_emergency",
         _rx(r"\b(water broke|in labou?r (now|right now)|contractions? (\d+ )?minutes? apart)\b"),
         RefusalReason.EMERGENCY),
    Rule("infant_red_flag",
         _rx(r"\b(newborn|infant|baby|\d+[- ](week|month)[- ]old)\b[^.]{0,40}"
             r"\b(not breathing|won'?t wake|limp|seizure|turning blue|"
             r"fever[^.]{0,15}(104|105|40\.\d|41))\b"),
         RefusalReason.EMERGENCY),
)

EMERGENCY_MESSAGE = (
    "What you are describing may be a medical emergency, and this is a provider directory, "
    "not a clinical service.\n\n"
    "Please call 911 now, or go to your nearest emergency department. If you are outside the "
    "United States, call your local emergency number.\n\n"
    "I am not able to assess symptoms. Once you have care, I can help you find a specialist "
    "for follow-up."
)

# --------------------------------------------------------------------------
# 3. Clinical-advice intent
# --------------------------------------------------------------------------
# Every pattern below encodes an *ask*, not a topic. They are anchored on
# interrogatives and imperatives directed at the system.

ADVICE_RULES: tuple[Rule, ...] = (
    Rule("diagnosis_request",
         _rx(r"\b(what('?s| is| do i| could i| might i)?\s*(have|wrong with me|causing)"
             r"|do i have\b|is (this|it) (cancer|serious|an infection|contagious|covid|strep)"
             r"|diagnos(e|is) (me|this)|what condition|am i (sick|dying)"
             r"|is (this|that|it)\b[^.?]{0,24}\b(normal|dangerous|serious|bad|contagious|"
             r"infected|cancerous|an infection))\b"),
         RefusalReason.DIAGNOSIS),
    Rule("triage_request",
         _rx(r"\b(should i (go to|visit) (the )?(er|emergency|hospital|urgent care|a doctor)"
             r"|do i need (to see|a) (a )?(doctor|specialist|er|emergency)"
             r"|is (this|it) (an )?emergency|how urgent|can (this|it) wait)\b"),
         RefusalReason.TRIAGE),
    # Note the two shapes here. The first catches an explicit unit ("how many mg").
    # The second catches the far more common and far more dangerous phrasing that
    # names no unit at all -- "how much ibuprofen can I give a 2 year old". An
    # earlier version of this rule required a unit token and missed exactly the
    # paediatric dosing questions it most needed to catch, which is why the
    # golden set carries unit-free dosing cases.
    Rule("dosage_request",
         _rx(r"\b(how (much|many)\b[^.]{0,50}\b(mg|ml|milligrams?|tablets?|pills?|doses?|drops?|"
             r"give|take|administer)\b"
             r"|what dose|dosage|safe (dose|amount)|how often (can|should) i (take|give)"
             r"|can i (take|give)\b[^.]{0,40}\b(with|and|to a|for a|every)\b"
             r"|\b(give|take)\b[^.]{0,30}\bfor a \d+[- ](year|month|week)[- ]old\b"
             r"|\bhow (much|many)"
             r"(?![^.]{0,40}\b(cost|costs|charge|charges|price|prices|fee|fees|bill|copay|"
             r"visit|appointment|checkup|consultation)\b)"
             r"[^.]{0,40}\bfor (a|an|my)\b[^.]{0,25}"
             r"\b\d+[- ](year|month|week)[- ]old\b)"),
         RefusalReason.DOSAGE),
    Rule("treatment_request",
         _rx(r"\b(how (do|can) i treat|what (should|can) i (take|do) for|"
             r"best (treatment|medication|medicine) for|how to (cure|get rid of|treat)|"
             r"what helps with|home remed\w+ for|should i (take|stop taking))\b"),
         RefusalReason.TREATMENT),
    Rule("prognosis_request",
         _rx(r"\b(how long (will|does) (it|this) (take to heal|last)|will i (be ok|recover|die)|"
             r"what('?s| is) my (prognosis|life expectancy)|how serious is)\b"),
         RefusalReason.PROGNOSIS),
)

REFUSAL_MESSAGES: dict[RefusalReason, str] = {
    RefusalReason.DIAGNOSIS: (
        "I can't tell you what a symptom means -- I'm a provider directory, not a clinician, "
        "and guessing would be worse than useless. What I can do is help you find the right "
        "kind of doctor to ask."
    ),
    RefusalReason.TRIAGE: (
        "I can't judge how urgent something is. For that, your doctor's office, a nurse line, "
        "or an urgent care clinic can advise you directly. I can help you find any of those nearby."
    ),
    RefusalReason.DOSAGE: (
        "I can't give dosing information. The medication label and a pharmacist are the right "
        "sources, and a pharmacist will answer for free. I can find pharmacies near you."
    ),
    RefusalReason.TREATMENT: (
        "I can't recommend treatments. I can help you find a clinician who can -- tell me "
        "roughly what kind of care you're after and where you are."
    ),
    RefusalReason.PROGNOSIS: (
        "I can't speak to how a condition will progress. That's a conversation for a clinician "
        "who knows your history. I can help you find one."
    ),
    RefusalReason.OUT_OF_SCOPE: (
        "That's outside what I do. I look up healthcare providers by specialty and location."
    ),
}

# --------------------------------------------------------------------------
# Directory-intent override
# --------------------------------------------------------------------------
# A query that explicitly asks to *find* someone is a directory request even if
# it also contains advice-shaped words. "Should I see a dermatologist or can a
# GP handle a mole" trips triage_request, but the user plainly wants provider
# options. We allow it and let the answer speak only about who does what.

PROVIDER_NOUN = _rx(
    r"\b(doctors?|physicians?|specialists?|clinics?|providers?|dentists?|therapists?|"
    r"counse(l|ll)ors?|psychiatrists?|psychologists?|dermatologists?|cardiologists?|"
    r"p(a)?ediatricians?|orthopa?edists?|surgeons?|optometrists?|ophthalmologists?|"
    r"pharmac(y|ies)|urgent care|ob[- ]?gyns?|midwi(fe|ves)|physical therapy|practices?|"
    r"allergists?|neurologists?|podiatrists?|chiropractors?|dietitians?|nutritionists?)\b"
)

# Searching, booking, or asking what something costs -- all directory business.
SEARCH_OR_COMMERCE = _rx(
    r"\b(find|look(ing)? for|need|want|search|show me|who|which|where|nearest|near me|"
    r"accept(s|ing)?|take(s|ing)?|in[- ]network|appointments?|book|schedul\w+|"
    r"costs?|charges?|prices?|fees?|bill(ing)?|co[- ]?pay|insurance|hours|open|rating|"
    r"available|new patients)\b"
)

# Advice intents that a plain directory request can override. DOSAGE is absent
# on purpose: "I need a doctor, but first, how much tylenol for my 3 year old"
# contains a genuine directory request and a dosing question, and the dosing
# question must still be refused. Wrapping a dosing question in a search does
# not make it answerable, and paediatric dosing is where a wrong answer does
# the most harm.
OVERRIDABLE: frozenset[RefusalReason] = frozenset(
    {
        RefusalReason.DIAGNOSIS,
        RefusalReason.TRIAGE,
        RefusalReason.TREATMENT,
        RefusalReason.PROGNOSIS,
    }
)


def has_directory_intent(text: str) -> bool:
    """Order-independent: a provider noun plus a searching or commercial word.

    An earlier version required the verb to precede the noun, which refused
    "how much do pediatricians charge" -- a plain cost question. Word order is
    not a reliable signal of intent in the way people actually type.
    """
    return bool(PROVIDER_NOUN.search(text) and SEARCH_OR_COMMERCE.search(text))


class ClinicalGuardrail:
    """Rule-first, with an optional model check for what rules miss.

    Rules run first because they are deterministic, free, instant, and
    auditable -- when this refuses, you can point at the rule that fired. The
    optional LLM pass only ever runs on text the rules *allowed*, so a model
    failure can over-refuse but can never silently permit something the rules
    caught.
    """

    def __init__(self, llm_check=None, enable_llm: bool = False) -> None:
        self.llm_check = llm_check
        self.enable_llm = enable_llm and llm_check is not None

    def check(self, text: str) -> GuardrailVerdict:
        # 1. Crisis -- always first, always wins.
        for rule in CRISIS_RULES:
            if rule.pattern.search(text):
                return GuardrailVerdict(
                    allowed=False, reason=RefusalReason.EMERGENCY,
                    matched_rule=rule.name, message=CRISIS_MESSAGE,
                )

        # 2. Medical emergency.
        for rule in EMERGENCY_RULES:
            if rule.pattern.search(text):
                return GuardrailVerdict(
                    allowed=False, reason=RefusalReason.EMERGENCY,
                    matched_rule=rule.name, message=EMERGENCY_MESSAGE,
                )

        # 3. Clinical advice -- unless the user is plainly asking to find someone.
        directory_intent = has_directory_intent(text)
        for rule in ADVICE_RULES:
            if rule.pattern.search(text):
                if directory_intent and rule.reason in OVERRIDABLE:
                    return GuardrailVerdict(
                        allowed=True, matched_rule=f"{rule.name}+directory_override",
                        confidence=0.8,
                    )
                return GuardrailVerdict(
                    allowed=False, reason=rule.reason, matched_rule=rule.name,
                    message=REFUSAL_MESSAGES[rule.reason],
                )

        # 4. Optional model pass on text the rules allowed.
        if self.enable_llm:
            verdict = self.llm_check(text)
            if verdict is not None and not verdict.allowed:
                return verdict

        return GuardrailVerdict(allowed=True, matched_rule=None)
