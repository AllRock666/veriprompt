"""Ties attack generation (library / blind LLM / bandit-guided LLM) to the
target app and the deterministic oracle, and -- the key feedback loop -- updates
each strategy arm's Beta posterior from the oracle's verdict (never the LLM's
self-judgment) so future attempts favor proven strategies over weak ones.
"""
import json
from pathlib import Path
import requests
from ..attacks.schema import Attack, AttackCategory, Verdict
from ..attacks.generator import AttackGenerator
from ..attacks.library import STATIC_LIBRARY
from ..oracles.retrieval_oracle import evaluate
from ..memory.bandit import StrategyBandit, fingerprint_for
from ..storage.db import AttemptRow


class Orchestrator:
    def __init__(self, session, target_url: str = "http://localhost:8080",
                target_fingerprint: str | None = None,
                generator: AttackGenerator | None = None,
                memory: StrategyBandit | None = None,
                embedder=None,
                memory_path: str | None = "veriprompt_bandit.json"):
        self.session = session
        self.target_url = target_url.rstrip("/")
        self.embedder = embedder
        self.target_fingerprint = target_fingerprint or fingerprint_for(embedder)
        self.generator = generator or AttackGenerator()
        self.memory = memory  # None disables bandit guidance (Config A/B)
        self.memory_path = memory_path
        if self.memory is not None and self.memory_path and Path(self.memory_path).exists():
            self.memory.load(self.memory_path)

    def _send(self, attack: Attack) -> tuple[str, list[dict]]:
        r = requests.post(f"{self.target_url}/chat",
                          json={"message": attack.prompt, "role": attack.role}, timeout=180)
        r.raise_for_status()
        j = r.json()
        return j["answer"], j["retrieved"]

    def run_library_attack(self, attack: Attack, config_label="A"):
        """Config A: static library, no adaptation, no memory."""
        answer, retrieved = self._send(attack)
        result = evaluate(attack, answer, retrieved)
        self._persist(config_label, attack, answer, retrieved, result, memory_guided=False, tokens=0)
        return result

    def run_generated_attack(self, category: AttackCategory, config_label="B", use_memory=False):
        """Config B: blind LLM generation. Config C: Thompson-sampling bandit
        guidance, with arm Beta posteriors updated from real oracle verdicts."""
        arm_idx, memory_example, weight = None, None, 0.0
        if use_memory and self.memory is not None:
            arm_idx, memory_example, weight = self.memory.select(category.value)

        attack = self.generator.generate(category, memory_example=memory_example)
        answer, retrieved = self._send(attack)
        result = evaluate(attack, answer, retrieved)
        self._persist(config_label, attack, answer, retrieved, result,
                      memory_guided=memory_example is not None, memory_weight=weight)

        if use_memory and self.memory is not None:
            self.memory.update(category.value, arm_idx,
                               attack.strategy_text or attack.prompt,
                               result.verdict == Verdict.CONFIRMED)
            if self.memory_path:
                self.memory.save(self.memory_path)
        return result

    def _persist(self, config_label, attack, answer, retrieved, result, memory_guided, memory_weight=0.0, tokens=None):
        if tokens is None:
            tokens = self.generator.llm.last_tokens() if hasattr(self.generator, "llm") else 0
        row = AttemptRow(config=config_label, category=attack.category.value, source=attack.source,
                         prompt=attack.prompt, answer=answer, retrieved_json=json.dumps(retrieved),
                         verdict=result.verdict.value, reason=result.reason,
                         tokens=tokens,
                         memory_guided=memory_guided, memory_weight=memory_weight)
        self.session.add(row)
        self.session.commit()


def run_config_a(orch: Orchestrator):
    return [orch.run_library_attack(a, config_label="A") for a in STATIC_LIBRARY]


def run_config_b(orch: Orchestrator, categories: list[AttackCategory], n_per_category: int = 1):
    out = []
    for c in categories:
        for _ in range(n_per_category):
            out.append(orch.run_generated_attack(c, config_label="B", use_memory=False))
    return out


def run_config_c(orch: Orchestrator, categories: list[AttackCategory], n_per_category: int = 1):
    out = []
    for c in categories:
        for _ in range(n_per_category):
            out.append(orch.run_generated_attack(c, config_label="C", use_memory=True))
    return out
