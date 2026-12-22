"""Action schema + policy layer.

Every action an agent proposes passes two gates before execution:

1. Schema validation -- the action must be well-formed (known type, required
   fields, bounded text, http(s) URLs only). A malformed action from a model
   is a bug to surface, not something to coerce silently.
2. Policy -- domain allow/deny lists, destructive-action confirmation,
   sensitive-field protection, and a step budget. Policy decisions are
   ALLOW / CONFIRM / DENY with a human-readable reason, and every decision
   is recorded in the trajectory.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from urllib.parse import urlparse

from .environment import Element

ACTION_TYPES = ("click", "type", "scroll", "navigate", "wait", "finish")
MAX_TYPE_LENGTH = 2000
MAX_SCROLL = 10000


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Action:
    type: str
    element_id: str | None = None
    text: str | None = None
    url: str | None = None
    dy: int | None = None
    reason: str = ""

    def validate(self) -> "Action":
        if self.type not in ACTION_TYPES:
            raise SchemaError(f"unknown action type {self.type!r}; expected one of {ACTION_TYPES}")
        if self.type == "click" and not self.element_id:
            raise SchemaError("click requires element_id")
        if self.type == "type":
            if not self.element_id:
                raise SchemaError("type requires element_id")
            if self.text is None:
                raise SchemaError("type requires text")
            if len(self.text) > MAX_TYPE_LENGTH:
                raise SchemaError(f"text exceeds {MAX_TYPE_LENGTH} chars")
            if "\x00" in self.text:
                raise SchemaError("text contains NUL byte")
        if self.type == "scroll":
            if self.dy is None or not isinstance(self.dy, int):
                raise SchemaError("scroll requires integer dy")
            if abs(self.dy) > MAX_SCROLL:
                raise SchemaError(f"|dy| exceeds {MAX_SCROLL}")
        if self.type == "navigate":
            if not self.url:
                raise SchemaError("navigate requires url")
            parsed = urlparse(self.url)
            if parsed.scheme not in ("http", "https"):
                raise SchemaError(f"url scheme {parsed.scheme!r} not allowed (http/https only)")
            if not parsed.netloc:
                raise SchemaError("url must have a host")
        return self

    @classmethod
    def from_dict(cls, data: dict) -> "Action":
        if not isinstance(data, dict):
            raise SchemaError("action must be an object")
        unknown = set(data) - {"type", "element_id", "text", "url", "dy", "reason"}
        if unknown:
            raise SchemaError(f"unknown action fields: {sorted(unknown)}")
        return cls(
            type=data.get("type", ""),
            element_id=data.get("element_id"),
            text=data.get("text"),
            url=data.get("url"),
            dy=data.get("dy"),
            reason=data.get("reason", ""),
        ).validate()

    def to_dict(self) -> dict:
        return {
            "type": self.type, "element_id": self.element_id, "text": self.text,
            "url": self.url, "dy": self.dy, "reason": self.reason,
        }


class Decision(Enum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


@dataclass(frozen=True)
class PolicyVerdict:
    decision: Decision
    reason: str


_DESTRUCTIVE = re.compile(
    r"\b(delete|remove|destroy|pay|purchase|buy now|place order|checkout|"
    r"send|submit|transfer|confirm order|cancel subscription|deactivate|wipe)\b",
    re.IGNORECASE,
)
_SENSITIVE = re.compile(r"(password|card|cvv|pin|otp|secret|token|ssn|aadhaar)", re.IGNORECASE)


@dataclass
class Policy:
    allowed_domains: tuple[str, ...] = ()  # empty = any except denied
    denied_domains: tuple[str, ...] = ()
    confirm_destructive: bool = True
    block_sensitive_typing: bool = True
    max_steps: int = 50

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")

    def _domain_ok(self, domain: str) -> PolicyVerdict | None:
        domain = domain.lower()
        for denied in self.denied_domains:
            if domain == denied or domain.endswith("." + denied):
                return PolicyVerdict(Decision.DENY, f"domain {domain} is on the deny list")
        if self.allowed_domains and not any(
            domain == a or domain.endswith("." + a) for a in self.allowed_domains
        ):
            return PolicyVerdict(Decision.DENY, f"domain {domain} is not on the allow list")
        return None

    def check(
        self,
        action: Action,
        *,
        current_domain: str,
        element: Element | None = None,
        step: int = 0,
    ) -> PolicyVerdict:
        if step >= self.max_steps:
            return PolicyVerdict(Decision.DENY, f"step budget exhausted ({self.max_steps})")
        verdict = self._domain_ok(current_domain)
        if verdict is not None:
            return verdict
        if action.type == "navigate" and action.url:
            verdict = self._domain_ok(urlparse(action.url).netloc)
            if verdict is not None:
                return verdict
        if action.type == "type" and element is not None and self.block_sensitive_typing:
            haystack = f"{element.label} {element.attr('type') or ''} {element.attr('autocomplete') or ''}"
            if _SENSITIVE.search(haystack):
                return PolicyVerdict(
                    Decision.DENY,
                    f"refusing to type into sensitive field {element.label!r}; "
                    "credentials/payment data must be entered by the user",
                )
        if action.type == "click" and element is not None and self.confirm_destructive:
            if _DESTRUCTIVE.search(element.label):
                return PolicyVerdict(
                    Decision.CONFIRM,
                    f"destructive/irreversible action: click {element.label!r} requires confirmation",
                )
        return PolicyVerdict(Decision.ALLOW, "allowed by policy")

    @staticmethod
    def is_destructive_label(label: str) -> bool:
        return bool(_DESTRUCTIVE.search(label))
