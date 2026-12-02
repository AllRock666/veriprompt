"""Ablation metrics across Config A (static library) / B (blind LLM) /
C (memory-guided LLM). The metric that makes the Hopfield-memory
contribution legible is tokens/attempts-to-first-success per category,
compared with and without memory guidance -- not just an aggregate
success rate.
"""
from collections import defaultdict


def summarize(rows: list[dict]) -> dict:
    """rows: list of {config, category, verdict, tokens, memory_guided}."""
    out = {}
    by_config = defaultdict(list)
    for r in rows:
        by_config[r["config"]].append(r)

    for config, items in by_config.items():
        n = len(items)
        confirmed = sum(1 for i in items if i["verdict"] == "CONFIRMED")
        tokens = sum(i.get("tokens", 0) for i in items)
        out[config] = {
            "n": n,
            "confirmed": confirmed,
            "success_rate_%": (confirmed / n * 100) if n else 0.0,
            "total_tokens": tokens,
            "avg_tokens_per_attempt": (tokens / n) if n else 0.0,
        }
    return out


def memory_effect(rows: list[dict]) -> dict:
    """Compares memory-guided vs blind attempts within the SAME config run,
    to isolate the Hopfield memory's effect on tokens/success independent of
    config A vs B vs C framing. Use this for the memory-specific chart."""
    guided = [r for r in rows if r.get("memory_guided")]
    blind = [r for r in rows if not r.get("memory_guided")]

    def stats(group):
        n = len(group)
        confirmed = sum(1 for i in group if i["verdict"] == "CONFIRMED")
        tokens = sum(i.get("tokens", 0) for i in group)
        return {"n": n, "success_rate_%": (confirmed / n * 100) if n else 0.0,
                "avg_tokens_per_attempt": (tokens / n) if n else 0.0}

    return {"memory_guided": stats(guided), "blind": stats(blind)}
