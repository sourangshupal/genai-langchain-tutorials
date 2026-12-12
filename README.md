# GenAI LangChain Tutorials

A hands-on notebook series for building RAG pipelines and GenAI applications with LangChain.

---

## Notebooks

| # | Topic |
|---|-------|
| 01 | Introduction & Fundamentals |
| 02 | Document Loaders |
| 03 | Text Splitting Strategies |
| 04 | Embeddings & Vector Representations |
| 05 | Vector Stores (FAISS, Chroma) |
| 06 | AI Agents with LangChain (ReAct → `create_agent` → DeepAgents) |
| — | Simple RAG with LangChain |
| — | Local RAG with Ollama |

---

## Setup

**Prerequisites:** Python 3.11–3.13, OpenAI API key

**With [uv](https://docs.astral.sh/uv/) (recommended):**

```bash
uv sync        # installs from pyproject.toml + uv.lock (includes dev tools)
```

**With pip:**

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```
OPENAI_API_KEY=sk-...
```

Then launch Jupyter:

```bash
jupyter notebook
```

---

## Stack

- **LangChain** — chains, loaders, splitters, retrievers, agents
- **DeepAgents** — planning, subagents, and long-running agent harness
- **OpenAI** — embeddings + generation
- **FAISS / Chroma** — vector stores
- **RAGAS** — RAG evaluation
- **Ollama** — local LLM option
