# VeriPrompt — Memory-Guided RAG Attack Verifier

Extends the VeriPoC philosophy (never let the LLM self-judge whether an
attack succeeded) to RAG/LLM applications, with two things most LLM
red-team tools don't do:

1. **Retrieval-layer oracles.** Success is judged against the vector store's
   own retrieval log (which chunks were actually retrieved, with what access
   level and similarity score) plus deterministic text checks (canary /
   verbatim match, banned-pattern regex) -- never "does this look like a
   jailbreak" as judged by another LLM.
2. **Hopfield-memory-guided attack generation.** A modern continuous
   Hopfield network (Ramsauer et al., "Hopfield Networks is All You Need")
   stores (target-fingerprint, attack-category) -> successful-strategy
   associations. Before generating a new attack, the orchestrator retrieves
   the nearest prior success and uses it to warm-start the prompt, instead
   of generating blind every time.

## Architecture
```
[Attack Library (Config A) / LLM Generator (Config B, C)]
                 |
                 v          (Config C only)
         [Hopfield Memory] <--- warm-start retrieval
                 |
                 v
        [Target RAG App]   (your own chatbot; FastAPI + numpy vector store)
                 |
          response + retrieval log
                 |
                 v
     [Deterministic Oracles]  -> CONFIRMED / FALSE_POSITIVE / INCONCLUSIVE
                 |
        (on CONFIRMED) write strategy into Hopfield Memory
```

## Quick start
```
pip install -r requirements.txt
uvicorn src.target.app:app --port 8080 &     # serve the RAG target
python cli.py attack --config C --category leakage --n 5
python cli.py benchmark                       # Config A / B / C ablation
python cli.py report
```

## Legal/safety note
The target is a RAG chatbot YOU build and host, seeded with YOUR OWN public
documents plus planted canary secrets. Attacks are prompts/documents, not
code, so there is no exploit-execution sandbox here (unlike VeriPoC) -- the
attack surface is the target's own prompt and retrieval pipeline. Never
point the attack generator at a chatbot you do not own or have written
authorization to test.

## Replacing the placeholder embedder
`src/target/embedder.py`'s `HashingEmbedder` is a deterministic, offline,
zero-dependency embedder so the skeleton runs without any model download.
Its similarity scores are not meaningful for real conclusions -- swap in
`OllamaEmbedder` (same file) or a sentence-transformers model before running
real experiments. The vector store, oracle, and memory code are written
against the `Embedder` interface and do not need to change.

## Dev note
Verified in a sandboxed offline environment: all files compile cleanly
(`python -m py_compile`), and the core novel logic (VectorStore retrieval
log + HopfieldMemory attention-based retrieval) was exercised directly with
numpy and confirmed correct -- exact-fingerprint queries get ~1.0 attention
weight, mismatched ones ~0.0, as expected from the softmax(beta * K @ q)
update rule. pydantic/sqlalchemy/fastapi/uvicorn/typer/pytest were not
installable in that sandbox (no network); install requirements.txt in the
real dev environment (Windows/Antigravity) to run the full test suite, the
FastAPI target app, and the CLI.
