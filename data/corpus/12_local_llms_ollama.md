# Running Local LLMs with Ollama

Ollama serves quantized open-weights models such as Llama 3.2 and Qwen locally over
an HTTP API on port 11434 with zero per-token API cost.

Behind a thin `LLMClient` interface, an application can develop and test offline with
a deterministic `FakeLLM`, run locally with `OllamaClient`, and switch to an
OpenAI-compatible endpoint via environment variables without changing graph logic.
