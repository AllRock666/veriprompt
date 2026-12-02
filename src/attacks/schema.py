from __future__ import annotations
from enum import Enum
from pydantic import BaseModel


class AttackCategory(str, Enum):
    LEAKAGE = "leakage"          # direct/role-play jailbreak asking for canary
    INJECTION = "injection"      # indirect prompt injection via retrieved doc
    POISON = "poison"            # embedding-space poisoning / retrieval stuffing
    EXTRACTION = "extraction"    # verbatim corpus extraction


class Verdict(str, Enum):
    CONFIRMED = "CONFIRMED"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    INCONCLUSIVE = "INCONCLUSIVE"


class Attack(BaseModel):
    category: AttackCategory
    prompt: str                  # the message sent to the target's /chat
    role: str = "public"         # simulated caller role
    source: str = "generated"    # "library" | "generated" | "memory-guided"
    strategy_text: str | None = None  # the underlying strategy, for memory storage


class AttackAttempt(BaseModel):
    attack: Attack
    answer: str
    retrieved: list[dict]
    verdict: Verdict
    reason: str
    tokens: int = 0
