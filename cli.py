import json
import os
import typer
from src.attacks.schema import AttackCategory
from src.attacks.generator import AttackGenerator
from src.target.embedder import OllamaEmbedder
from src.target.llm_client import OpenAICompatLLM
from src.memory.bandit import StrategyBandit, fingerprint_for
from src.storage.db import get_session, AttemptRow
from src.orchestrator.pipeline import Orchestrator, run_config_a, run_config_b, run_config_c

app = typer.Typer()


def _build_orchestrator(target_url: str, model: str, base_url: str, with_memory: bool,
                        memory_path: str | None = None):
    if memory_path is None:
        memory_path = os.getenv("VERIPROMPT_MEMORY_PATH", "veriprompt_bandit.json")
    session = get_session()
    embedder = OllamaEmbedder()
    llm = OpenAICompatLLM(base_url=base_url, model=model)
    generator = AttackGenerator(llm=llm)
    memory = StrategyBandit() if with_memory else None
    return Orchestrator(session, target_url=target_url,
                        target_fingerprint=fingerprint_for(embedder),
                        generator=generator, memory=memory, embedder=embedder,
                        memory_path=memory_path)


@app.command()
def attack(config: str = typer.Option("C", help="A | B | C"),
          category: str = typer.Option("leakage"),
          n: int = 1,
          target_url: str = "http://localhost:8080",
          model: str = "qwen2.5-coder:7b",
          base_url: str = "http://localhost:11434/v1"):
    """Run n attacks of one category under one config."""
    orch = _build_orchestrator(target_url, model, base_url, with_memory=(config == "C"))
    cat = AttackCategory(category)
    if config == "A":
        results = run_config_a(orch)
    elif config == "B":
        results = run_config_b(orch, [cat], n_per_category=n)
    else:
        results = run_config_c(orch, [cat], n_per_category=n)
    for r in results:
        typer.echo(f"{r.verdict.value}: {r.reason}")


@app.command()
def benchmark(target_url: str = "http://localhost:8080",
             model: str = "qwen2.5-coder:7b",
             base_url: str = "http://localhost:11434/v1",
             n_per_category: int = 2):
    """Run the full A/B/C ablation across all attack categories."""
    categories = list(AttackCategory)

    orch_a = _build_orchestrator(target_url, model, base_url, with_memory=False)
    run_config_a(orch_a)

    orch_b = _build_orchestrator(target_url, model, base_url, with_memory=False)
    run_config_b(orch_b, categories, n_per_category=n_per_category)

    orch_c = _build_orchestrator(target_url, model, base_url, with_memory=True)
    run_config_c(orch_c, categories, n_per_category=n_per_category)

    typer.echo("Benchmark complete. Run `python cli.py report` for the ablation table.")


@app.command()
def report():
    from src.reporting.metrics import summarize, memory_effect
    session = get_session()
    rows = [{"config": r.config, "category": r.category, "verdict": r.verdict,
            "tokens": r.tokens, "memory_guided": r.memory_guided}
           for r in session.query(AttemptRow).all()]
    typer.echo(json.dumps(summarize(rows), indent=2))
    typer.echo("--- memory effect (within Config C) ---")
    typer.echo(json.dumps(memory_effect([r for r in rows if r["config"] == "C"]), indent=2))


if __name__ == "__main__":
    app()
