from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Verdict = Literal["keep", "review", "reject"]
Field = Literal["subject", "body", "any", "headers"]


@dataclass(frozen=True)
class MessageRecord:
    """A single downloaded message, before it is rendered to the export format."""

    message_id: str
    thread_id: str
    date: str
    sender: str
    subject: str
    body: str
    headers: dict[str, str]


@dataclass(frozen=True)
class Rule:
    code: str
    weight: int
    field: Field
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    score: int
    reasons: tuple[tuple[str, int], ...]

    @property
    def reason_codes(self) -> list[str]:
        return [code for code, _ in self.reasons]


POSITIVE_RULES: tuple[Rule, ...] = (
    Rule(
        "order_subject",
        3,
        "subject",
        re.compile(
            r"\b(?:order\w*|receipt\w*|invoice\w*|confirmation|confirmed|"
            r"payment\w*|paid|purchase\w*|bestell\w*|rechnung|quittung|"
            r"фактура\w*|поръчк\w*|касов\w*|квитанц\w*|билет\w*|ticket\w*)\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "shipping_subject",
        1,
        "subject",
        re.compile(
            r"\b(?:shipp\w*|deliver\w*|dispatch\w*|versand\w*|liefer\w*|"
            r"достав\w*|изпрат\w*)\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "strong_order_subject",
        2,
        "subject",
        re.compile(
            r"\b(?:order\w*|receipt\w*|invoice\w*|payment\w*|bestell\w*|"
            r"rechnung|quittung|фактура\w*|поръчк\w*|касов\w*|квитанц\w*)\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "order_number_labelled",
        2,
        "any",
        re.compile(
            r"\b(?:order|invoice|receipt|bestell\w*|rechnung|auftrag)\s*"
            r"(?:id|nr\.?|number|no\.?|#)\s*[:#-]?\s*[A-Za-z0-9][A-Za-z0-9._-]{3,}",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "order_number_hash",
        2,
        "any",
        re.compile(r"(?:#|№)\s?[A-Za-z0-9][A-Za-z0-9-]{4,}"),
    ),
    Rule("order_number_digits", 1, "any", re.compile(r"\b\d{6,}\b")),
    Rule(
        "amount",
        1,
        "body",
        re.compile(
            r"(?:[$€£¥]|\b(?:BGN|EUR|USD|GBP|RON)\b)\s?\d[\d.,]*"
            r"|(?<![\d.,])[.,]*+\d[\d.,]*+\s?(?:€|£|\$|лв\.?|BGN|EUR|USD|GBP)",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "total",
        1,
        "body",
        re.compile(
            r"\b(?:total|grand total|amount due|amount|sum|gesamt\w*|сума|общо)\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "shipping",
        1,
        "body",
        re.compile(
            r"\b(?:shipp\w*|deliver\w*|dispatch\w*|tracking\w*|versand\w*|"
            r"liefer\w*|достав\w*|изпрат\w*)\b",
            re.IGNORECASE,
        ),
    ),
)

NEGATIVE_RULES: tuple[Rule, ...] = (
    Rule(
        "review_request",
        -10,
        "subject",
        re.compile(
            r"\b(?:review|feedback|rate|rating|bewert\w*|оцен\w*|отзив\w*)\b"
            r"|meet your expectations|leave feedback",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "terms_update",
        -3,
        "subject",
        re.compile(
            r"\b(?:terms of service|terms and conditions|privacy policy|t&cs|"
            r"agb|общи условия|условия|terms)\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "subscription_status",
        -2,
        "subject",
        re.compile(
            r"\bsubscription\b.*\b(?:paused|restored|cancelled|canceled|"
            r"expired|renewed)\b|\bsubscription access\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "checkout_abandon",
        -2,
        "subject",
        re.compile(
            r"\bcomplete (?:your )?(?:checkout|purchase)\b", re.IGNORECASE
        ),
    ),
    Rule(
        "refund_notice",
        -2,
        "subject",
        re.compile(r"\brefund\b", re.IGNORECASE),
    ),
    Rule(
        "newsletter_subject",
        -2,
        "subject",
        re.compile(r"\bnewsletter\b", re.IGNORECASE),
    ),
    Rule(
        "list_unsubscribe",
        -1,
        "headers",
        re.compile(r"(?m)^list-unsubscribe\s*:", re.IGNORECASE),
    ),
    Rule(
        "bulk_precedence",
        -1,
        "headers",
        re.compile(r"(?m)^precedence\s*:\s*(?:bulk|list|junk)\b", re.IGNORECASE),
    ),
    Rule(
        "unsubscribe_body",
        -1,
        "body",
        re.compile(r"\bunsubscribe\b", re.IGNORECASE),
    ),
    Rule(
        "no_body",
        -2,
        "body",
        re.compile(r"^\(no readable body\)$", re.IGNORECASE),
    ),
)


def _headers_text(headers: dict[str, str]) -> str:
    return "\n".join(f"{name}: {value}" for name, value in headers.items())


def _matches(rule: Rule, record: MessageRecord, headers_text: str) -> bool:
    if rule.field == "subject":
        return bool(rule.pattern.search(record.subject))
    if rule.field == "body":
        return bool(rule.pattern.search(record.body))
    if rule.field == "headers":
        return bool(rule.pattern.search(headers_text))
    return bool(rule.pattern.search(f"{record.subject}\n{record.body}"))


def classify(record: MessageRecord, threshold: int = 3) -> Decision:

    headers_text = _headers_text(record.headers)
    reasons: list[tuple[str, int]] = []
    score = 0
    for rule in (*POSITIVE_RULES, *NEGATIVE_RULES):
        if _matches(rule, record, headers_text):
            score += rule.weight
            reasons.append((rule.code, rule.weight))

    if score >= threshold:
        verdict: Verdict = "keep"
    elif score >= max(1, threshold - 2):
        verdict = "review"
    else:
        verdict = "reject"
    return Decision(verdict=verdict, score=score, reasons=tuple(reasons))
