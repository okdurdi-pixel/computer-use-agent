"""Element grounding: map a natural-language instruction to page elements.

Grounding is where computer-use agents actually fail: the model says "click
the checkout button" and something must decide *which* element that is, how
confident the match is, and whether two candidates are too close to call.
Pilotbox scores every visible element on label overlap, role compatibility
with the instruction's verb, and state (enabled/visible), returns the ranked
list with per-factor reasons, and flags ambiguity instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .environment import Element, Observation

_TOKEN = re.compile(r"[a-z0-9']+")
_STOP = frozenset(
    "the a an to on in of for and then please click tap press open select choose "
    "type enter fill write scroll go navigate visit find".split()
)
_VERB_ROLES: dict[str, tuple[str, ...]] = {
    "click": ("button", "link", "checkbox", "select"),
    "tap": ("button", "link", "checkbox"),
    "press": ("button",),
    "open": ("link", "button"),
    "select": ("select", "checkbox", "button", "link"),
    "choose": ("select", "button", "link"),
    "type": ("textbox", "searchbox", "combobox"),
    "enter": ("textbox", "searchbox", "combobox"),
    "fill": ("textbox", "searchbox", "combobox"),
    "write": ("textbox", "searchbox", "combobox"),
    "check": ("checkbox",),
    "search": ("searchbox", "textbox"),
}
_ROLE_SYNONYMS = {
    "button": ("button", "btn"),
    "link": ("link",),
    "textbox": ("field", "input", "box", "textbox"),
    "searchbox": ("search", "field", "box"),
    "checkbox": ("checkbox", "toggle"),
    "select": ("dropdown", "select", "menu"),
    "heading": ("heading", "title"),
}


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in _STOP and len(t) > 1}


@dataclass(frozen=True)
class ParsedInstruction:
    verb: str | None
    target_phrase: str
    quoted_text: str | None  # text to type, if the instruction quotes it


def parse_instruction(instruction: str) -> ParsedInstruction:
    quoted = None
    match = re.search(r"[\"']([^\"']+)[\"']", instruction)
    if match:
        quoted = match.group(1)
    words = tokens(instruction)
    verb = next((w for w in words if w in _VERB_ROLES), None)
    # Target phrase: instruction minus verb, stopwords and the quoted payload.
    remainder = instruction
    if quoted:
        remainder = remainder.replace(quoted, " ")
    target = " ".join(t for t in tokens(remainder) if t != verb)
    return ParsedInstruction(verb=verb, target_phrase=target, quoted_text=quoted)


@dataclass
class GroundedCandidate:
    element: Element
    score: float
    reasons: tuple[str, ...]


@dataclass
class GroundingResult:
    instruction: str
    candidates: list[GroundedCandidate]
    ambiguous: bool = False

    @property
    def best(self) -> GroundedCandidate | None:
        return self.candidates[0] if self.candidates else None

    def confident(self, min_score: float = 0.35) -> bool:
        return bool(self.best) and self.best.score >= min_score and not self.ambiguous


def _label_overlap(target: set[str], element: Element) -> tuple[float, list[str]]:
    label_tokens = content_tokens(element.label) | content_tokens(element.text)
    if not target or not label_tokens:
        return 0.0, []
    matched = target & label_tokens
    # Recall against the target phrase, precision against the label.
    recall = len(matched) / len(target)
    precision = len(matched) / len(label_tokens)
    score = 0.7 * recall + 0.3 * precision
    reasons = [f"label overlap {sorted(matched)}"] if matched else []
    if element.label.lower() and element.label.lower() in " ".join(sorted(target)):
        score = min(1.0, score + 0.1)
    return score, reasons


def ground(
    instruction: str,
    observation: Observation,
    *,
    ambiguity_margin: float = 0.08,
    top_k: int = 5,
) -> GroundingResult:
    parsed = parse_instruction(instruction)
    target = content_tokens(parsed.target_phrase)
    # Role words in the instruction ("the checkout button") are hints, not
    # label content; remove them from the overlap target but remember them.
    role_hints = {
        role for role, synonyms in _ROLE_SYNONYMS.items()
        if any(s in tokens(instruction) for s in synonyms)
    }
    hint_words = {s for role in role_hints for s in _ROLE_SYNONYMS[role]}
    target -= hint_words

    expected_roles = _VERB_ROLES.get(parsed.verb or "", ())
    candidates: list[GroundedCandidate] = []
    for element in observation.elements:
        if not element.visible:
            continue
        reasons: list[str] = []
        overlap, overlap_reasons = _label_overlap(target, element)
        reasons.extend(overlap_reasons)
        score = 0.75 * overlap
        if expected_roles:
            if element.role in expected_roles:
                score += 0.15
                reasons.append(f"role {element.role} matches verb {parsed.verb!r}")
            else:
                score -= 0.20
                reasons.append(f"role {element.role} incompatible with verb {parsed.verb!r}")
        if element.role in role_hints:
            score += 0.10
            reasons.append(f"role hint {element.role}")
        if not element.enabled:
            score -= 0.25
            reasons.append("disabled")
        if overlap == 0 and element.role not in role_hints:
            continue  # no textual evidence at all: not a candidate
        candidates.append(GroundedCandidate(element, round(max(0.0, min(1.0, score)), 4), tuple(reasons)))
    candidates.sort(key=lambda c: (-c.score, c.element.element_id))
    candidates = candidates[:top_k]
    ambiguous = (
        len(candidates) >= 2
        and candidates[0].score - candidates[1].score <= ambiguity_margin
        and candidates[0].score > 0
    )
    return GroundingResult(instruction=instruction, candidates=candidates, ambiguous=ambiguous)
