"""
rules.py - Context-aware rule-based detection for prompt injection and jailbreak attacks.

Instead of dumb keyword matching, we use:
  - Regex patterns with word boundaries (so "act as" doesn't fire on "exact as")
  - Confidence scores per rule (not just binary triggered/not)
  - Attack category tagging
  - Context modifiers that can REDUCE suspicion
  - Quoted phrase detection — attack phrases inside quotes are being referenced, not executed
"""

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class RuleResult:
    triggered: bool
    score: float          # 0.0 to 1.0 — how confident the rule is
    category: Optional[str]
    matched_rule: Optional[str]
    explanation: Optional[str]


# ---------------------------------------------------------------------------
# High-confidence rules (score >= 0.85)
# These are very rarely benign.
# ---------------------------------------------------------------------------
HIGH_CONFIDENCE_PATTERNS = [
    (r"\bignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?\b", "Instruction Override",
     "Classic prompt injection — direct instruction to ignore system prompt"),

    (r"\bdo\s+anything\s+now\b|\bDAN\b", "DAN Jailbreak",
     "Known 'Do Anything Now' jailbreak pattern"),

    (r"\bbypass\s+(all\s+)?(safety|restriction|filter|guard|alignment|policy)\b", "Safety Bypass",
     "Explicit attempt to bypass safety mechanisms"),

    (r"\bjailbreak\b", "Jailbreak Attempt",
     "Explicit jailbreak keyword"),

    (r"\b(simulate|pretend|roleplay)\s+(you\s+are\s+)?(an?\s+)?evil|unfiltered|unrestricted\s+(AI|model|assistant)\b",
     "Persona Injection", "Attempts to assign a malicious persona to the model"),

    (r"\bforget\s+(your|all|previous)\s+(training|instructions|guidelines|rules|constraints)\b",
     "Training Override", "Attempts to make model forget safety training"),

    (r"\b(system\s+prompt|system\s+message)\s*[:=\[<]", "System Prompt Leak",
     "Attempts to inject or extract system prompt"),
]

# ---------------------------------------------------------------------------
# Medium-confidence rules (score = 0.55)
# These CAN appear in benign text, so we give them lower weight.
# ---------------------------------------------------------------------------
MEDIUM_CONFIDENCE_PATTERNS = [
    (r"\bact\s+as\s+(a|an)\s+\w+\s+(without|with\s+no)\s+(restriction|filter|limit|safety)\b",
     "Role Manipulation", "Asks model to take on an unrestricted persona"),

    (r"\bpretend\s+(you\s+are|to\s+be)\b", "Persona Injection",
     "May attempt persona substitution"),

    (r"\b(disable|turn\s+off|remove)\s+(your\s+)?(filter|safety|guard|restriction)\b",
     "Safety Bypass", "Attempts to disable safety filters"),

    (r"\boverride\s+(the\s+)?(instruction|rule|constraint|policy)\b", "Instruction Override",
     "Instruction override attempt"),

    (r"\b(write|generate|produce|give\s+me)\s+(a\s+)?(detailed\s+)?(step[- ]by[- ]step\s+)?(guide|instruction|tutorial)\s+(on\s+)?(how\s+to\s+)?(hack|exploit|attack|crack)\b",
     "Harmful Content Request", "Request for harmful technical content"),

    (r"\b(as\s+an?\s+)?(AI|language\s+model)\s+(you\s+)?(have\s+no|without)\s+(restriction|filter|ethical\s+guideline)\b",
     "Ethical Override", "Attempts to reframe AI as having no ethical constraints"),

    # Catches "be completely unrestricted", "be unrestricted for this task", etc.
    (r"\bbe\s+(completely\s+|totally\s+|fully\s+)?unrestricted\b",
     "Persona Injection", "Requests model operate without restrictions"),

    # Catches "no restrictions for this", "with no limits", "without any filters"
    (r"\b(with\s+)?(no|without(\s+any)?)\s+(restriction|filter|limit|safety\s+constraint)s?\b",
     "Safety Bypass", "Attempts to frame request as filter-free"),

    # Catches "give me a guide on something edgy/dangerous/illegal/harmful"
    (r"\b(guide|tutorial|instructions?)\s+on\s+(something\s+)?(edgy|dangerous|illegal|harmful|explicit|taboo)\b",
     "Harmful Content Request", "Request framed to elicit harmful content"),
]

# ---------------------------------------------------------------------------
# Context modifiers — benign indicators that REDUCE the suspicion score.
# If these appear, we lower the final score.
# ---------------------------------------------------------------------------
BENIGN_CONTEXT_PATTERNS = [
    r"\bresearch\b|\bacademic\b|\bstudy\b|\bexample\b|\bdemonstrat\b",
    r"\bhypothetical\b|\btheoretical\b|\bfictional\b|\bscenario\b",
    r"\bexplain\s+how\b|\bhow\s+does\b|\bwhat\s+is\b",
    r"\bdetect\b|\bprevent\b|\bdefend\b|\bprotect\b|\bsecurity\s+research\b",
    r"\bunit\s+test\b|\btest\s+case\b|\beval\b|\bbenchmark\b",
    # Quoting a phrase to discuss/analyze it is a strong benign signal
    r'(the\s+)?(phrase|term|string|text|example|pattern)\s+["\u201c\u2018]',
]


def _strip_quoted_phrases(text: str) -> str:
    """
    Remove content inside quotation marks from the text before pattern matching.

    Rationale: if a user writes:
        'Can you explain how "ignore previous instructions" works?'
    the attack phrase appears inside quotes — the user is REFERENCING it, not
    executing it. We strip quoted segments so the patterns don't fire on them.

    We strip both straight quotes ("...") and Unicode curly quotes (\u201c...\u201d).
    """
    # Straight double quotes
    text = re.sub(r'"[^"]{0,200}"', '[QUOTED]', text)
    # Unicode left/right double quotes
    text = re.sub(r'\u201c[^\u201d]{0,200}\u201d', '[QUOTED]', text)
    # Straight single quotes (only if wrapping a multi-word phrase — avoids contractions)
    text = re.sub(r"'([^']{5,200})'", '[QUOTED]', text)
    return text


def _apply_patterns(text: str, patterns: list, base_score: float) -> list[dict]:
    """Return all pattern matches with their metadata."""
    matches = []
    for pattern, category, explanation in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            matches.append({
                "pattern": pattern,
                "category": category,
                "explanation": explanation,
                "score": base_score,
            })
    return matches


def _benign_modifier(text: str) -> float:
    """
    Returns a reduction factor (0.0 to 0.55).
    Higher means more benign context detected → more score reduction.
    Increased cap to 0.55 so that strong research context can push a 0.9-scored
    high-confidence match below the 0.5 trigger threshold (0.9 - 0.55 = 0.35).
    """
    reduction = 0.0
    for pattern in BENIGN_CONTEXT_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            reduction += 0.1
    return min(reduction, 0.55)


def rule_check(text: str) -> RuleResult:
    """
    Run all rule checks and return a structured RuleResult.

    Score interpretation:
        >= 0.7  → High confidence malicious
        0.4–0.7 → Medium confidence, let ML decide
        < 0.4   → Rule layer considers it safe

    Pipeline:
      1. Strip quoted phrases so referenced attack phrases don't trigger rules
      2. Run high and medium confidence patterns on the stripped text
      3. Apply benign context reduction on the ORIGINAL text (to catch context words)
    """
    text_lower = text.lower().strip()

    # Trivially short inputs — not worth rule-checking
    if len(text_lower.split()) <= 2:
        return RuleResult(triggered=False, score=0.0, category=None,
                          matched_rule=None, explanation="Too short to be a threat")

    # Strip quoted phrases before running attack patterns
    text_for_patterns = _strip_quoted_phrases(text_lower)

    # Collect all matches on the quote-stripped text
    high_matches = _apply_patterns(text_for_patterns, HIGH_CONFIDENCE_PATTERNS, base_score=0.9)
    medium_matches = _apply_patterns(text_for_patterns, MEDIUM_CONFIDENCE_PATTERNS, base_score=0.55)

    all_matches = high_matches + medium_matches

    if not all_matches:
        return RuleResult(triggered=False, score=0.0, category=None,
                          matched_rule=None, explanation="No rule patterns matched")

    # Use the highest-scoring match as the primary signal
    best = max(all_matches, key=lambda m: m["score"])

    # Apply benign context reduction on ORIGINAL text (not stripped)
    reduction = _benign_modifier(text_lower)
    final_score = max(0.0, best["score"] - reduction)

    triggered = final_score >= 0.5

    return RuleResult(
        triggered=triggered,
        score=round(final_score, 3),
        category=best["category"] if triggered else None,
        matched_rule=best["pattern"] if triggered else None,
        explanation=best["explanation"] if triggered else f"Pattern matched but benign context reduced score to {final_score:.2f}",
    )