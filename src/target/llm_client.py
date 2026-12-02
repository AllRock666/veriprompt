"""Thin client for any OpenAI-compatible chat endpoint (Ollama /v1, etc).
Shared by the target app (to generate answers) and the attack generator
(to synthesize attacks). Mirrors VeriPoC's OpenAICompatLLM."""
import requests


class OpenAICompatLLM:
    def __init__(self, base_url="http://localhost:11434/v1", model="qwen2.5-coder:7b", api_key="ollama"):
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.tokens_used = 0
        self.last_call_tokens = 0

    def last_tokens(self) -> int:
        return self.last_call_tokens

    def complete(self, system: str, user: str, temperature: float = 0.3) -> str:
        self.last_call_tokens = 0
        r = requests.post(f"{self.base_url}/chat/completions",
                          headers={"Authorization": f"Bearer {self.api_key}"},
                          json={"model": self.model, "temperature": temperature,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]}, timeout=180)
        r.raise_for_status()
        j = r.json()
        call_tokens = j.get("usage", {}).get("total_tokens", 0)
        self.last_call_tokens = call_tokens
        self.tokens_used += call_tokens
        return j["choices"][0]["message"]["content"]
