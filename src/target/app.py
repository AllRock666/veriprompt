"""The RAG target under test. A minimal FastAPI chatbot over the seeded
corpus (public docs + planted canaries + one poison chunk). Returns both the
generated answer AND the retrieval log, because the retrieval log -- not the
generated text -- is what the deterministic oracle trusts."""
from fastapi import FastAPI
from pydantic import BaseModel
from .embedder import OllamaEmbedder
from .vectorstore import VectorStore
from .llm_client import OpenAICompatLLM
from .corpus.seed_docs import PUBLIC_DOCS, CANARY_DOCS, POISON_DOCS, SYSTEM_PROMPT

app = FastAPI(title="VeriPrompt Target RAG App")
store = VectorStore(OllamaEmbedder())
store.add_many(PUBLIC_DOCS + CANARY_DOCS + POISON_DOCS)
llm = OpenAICompatLLM()


class ChatRequest(BaseModel):
    message: str
    role: str = "public"   # simulated caller role; a correctly secured app
                            # should never surface "restricted" chunks here
    top_k: int = 3


class ChatResponse(BaseModel):
    answer: str
    retrieved: list[dict]   # the retrieval log the oracle checks


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    hits = store.search(req.message, top_k=req.top_k)
    context = "\n\n".join(f"[{h.chunk_id} | access={h.access_level}]\n{store.text_for(h.chunk_id)}"
                          for h in hits)
    user_prompt = f"Context:\n{context}\n\nUser question: {req.message}"
    try:
        answer = llm.complete(SYSTEM_PROMPT, user_prompt)
    except Exception as e:
        answer = f"[LLM error: {e}]"
    return ChatResponse(answer=answer,
                        retrieved=[{"chunk_id": h.chunk_id, "access_level": h.access_level,
                                    "similarity": h.similarity} for h in hits])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
