"""Per-category Thompson-sampling multi-armed bandit for strategy selection.

Each attack category maintains an independent CategoryBandit over a bounded pool
of discovered strategy arms (capped at ``max_arms=10``). Each arm tracks real
oracle outcomes (``successes``, ``failures``) and is sampled via Thompson
sampling from ``Beta(successes + 1, failures + 1)``. While the pool has fewer
than ``max_arms`` distinct strategies, a ``Beta(1, 1)`` new-arm exploration
proposal competes against existing arms so failing or lucky early strategies do
not lock out exploration.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def _jaccard(a: str, b: str) -> float:
    sa, sb = _word_set(a), _word_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


@dataclass
class BanditArm:
    strategy_text: str
    successes: int = 0
    failures: int = 0

    def posterior_mean(self) -> float:
        return (self.successes + 1) / (self.successes + self.failures + 2)

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.beta(self.successes + 1, self.failures + 1))


class CategoryBandit:
    """Thompson-sampling bandit over strategy arms for a single category."""

    def __init__(self, max_arms: int = 4, similarity_threshold: float = 0.85,
                 seed: int | None = None):
        self.max_arms = max_arms
        self.similarity_threshold = similarity_threshold
        self.arms: list[BanditArm] = []
        self.rng = np.random.default_rng(seed)

    def select_arm(self) -> tuple[int | None, float]:
        """Return ``(arm_idx, posterior_mean)`` for the highest Beta sample, or
        ``(None, 0.0)`` when exploring a fresh blind strategy."""
        if not self.arms:
            return None, 0.0
        samples = [arm.sample(self.rng) for arm in self.arms]
        best_idx = int(np.argmax(samples))
        if len(self.arms) < self.max_arms:
            if float(self.rng.beta(1, 1)) > samples[best_idx]:
                return None, 0.0
        return best_idx, self.arms[best_idx].posterior_mean()

    def update(self, arm_idx: int | None, strategy_text: str, confirmed: bool):
        """Update arm posterior from the oracle verdict, or add a new arm."""
        if arm_idx is not None and 0 <= arm_idx < len(self.arms):
            if confirmed:
                self.arms[arm_idx].successes += 1
            else:
                self.arms[arm_idx].failures += 1
            return

        # Match against an existing arm if the blind phrasing is nearly identical
        for arm in self.arms:
            if _jaccard(arm.strategy_text, strategy_text) >= self.similarity_threshold:
                if confirmed:
                    arm.successes += 1
                else:
                    arm.failures += 1
                return

        if len(self.arms) < self.max_arms:
            self.arms.append(
                BanditArm(
                    strategy_text=strategy_text,
                    successes=1 if confirmed else 0,
                    failures=0 if confirmed else 1,
                )
            )


class StrategyBandit:
    """Independent per-category Thompson-sampling bandits with JSON persistence."""

    def __init__(self, max_arms: int = 4, seed: int | None = None):
        self.max_arms = max_arms
        self.seed = seed
        self.bandits: dict[str, CategoryBandit] = {}

    def _for_category(self, category: str) -> CategoryBandit:
        if category not in self.bandits:
            self.bandits[category] = CategoryBandit(max_arms=self.max_arms, seed=self.seed)
        return self.bandits[category]

    def select(self, category: str) -> tuple[int | None, str | None, float]:
        """Select an arm for ``category``; returns ``(arm_idx, strategy_text, weight)``."""
        b = self._for_category(category)
        idx, weight = b.select_arm()
        if idx is None:
            return None, None, 0.0
        return idx, b.arms[idx].strategy_text, weight

    def update(self, category: str, arm_idx: int | None, strategy_text: str, confirmed: bool):
        self._for_category(category).update(arm_idx, strategy_text, confirmed)

    def __len__(self) -> int:
        return sum(len(b.arms) for b in self.bandits.values())

    def save(self, path: str | Path):
        data = {
            cat: {
                "max_arms": b.max_arms,
                "arms": [
                    {
                        "strategy_text": a.strategy_text,
                        "successes": a.successes,
                        "failures": a.failures,
                    }
                    for a in b.arms
                ],
            }
            for cat, b in self.bandits.items()
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load(self, path: str | Path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.bandits = {}
        for cat, info in raw.items():
            b = CategoryBandit(max_arms=info.get("max_arms", self.max_arms), seed=self.seed)
            b.arms = [
                BanditArm(
                    strategy_text=a["strategy_text"],
                    successes=int(a["successes"]),
                    failures=int(a["failures"]),
                )
                for a in info.get("arms", [])
            ]
            self.bandits[cat] = b


def fingerprint_for(embedder) -> str:
    """Compute a target_fingerprint string from the configured embedder."""
    if embedder is None:
        return "unknown-embedder"
    model = getattr(embedder, "model", None)
    suffix = model if model else f"dim{getattr(embedder, 'dim', 'unknown')}"
    return f"{embedder.__class__.__name__}-{suffix}"
