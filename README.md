# Enterprise Agentic RAG (Scalable Pipeline)

A production-grade RAG system built with LangGraph, direct Groq LLM calls, Qdrant, FlashRank, and NeMo Guardrails. The system distinguishes technical "True Data" from random "Noisy Data" using semantic reranking, history-aware planning, and safety gates.

## Key Features

- **Agentic intelligence**: LangGraph for multi-step planning and conversation memory.
- **Guardrails**: NeMo Guardrails blocks off-topic, jailbreak, and prompt-injection inputs before retrieval.
- **Direct LLM access**: Planner and responder call Groq directly with `GROQ_API_KEY`.
- **Enterprise search**: Qdrant Cloud for vector search plus FlashRank for local semantic reranking.
- **Local document parsing**: PDF, HTML, TXT, DOCX, and PPTX are parsed on-device.
- **Observability**: Pydantic Logfire and LangSmith trace agent nodes and API calls.
- **Evaluation suite**: RAGAS-powered eval pipeline with a Streamlit demo app.

## Agent Intelligence Flow

```mermaid
graph TD
    User((User)) --> UI[Streamlit UI]
    UI --> API[FastAPI /query]
    API --> Guard{NeMo Guardrails}
    Guard -->|Blocked| UI
    Guard -->|Pass| Planner{Planner Node}
    Planner -->|Conversational| Responder[Responder Node]
    Planner -->|Technical| Retriever[Retriever Node]
    Retriever --> Reranker[FlashRank Local Reranker]
    Reranker --> Responder
    Planner --> Groq[Groq Llama 3.3 70B]
    Responder --> Groq
    Responder --> UI
    Responder -.-> Memory[(LangGraph MemorySaver)]
```

## Project Structure

```text
app/
  agents/nodes/       Planner, Retriever, Responder LangGraph nodes
  gateway/            Direct Groq LLM factory
  guardrails/         NeMo Guardrails input/output filtering
  ingestion/          Local parsers and chunking
  services/retrieval/ Embeddings, Qdrant search, FlashRank reranking
  config.py           Environment variable management
  main.py             FastAPI entrypoint
evals/                RAGAS evaluation suite + Streamlit demo
ui/                   Streamlit chat interface
processed_data/       Local parsed/chunked output (gitignored)
DATA/                 Local source documents for ingestion (gitignored)
requirements.txt      Local dependencies
```

## Tech Stack

| Layer | Technology |
|-------|------------|
| Orchestration | LangChain + LangGraph |
| LLMs | Groq `llama-3.3-70b-versatile` |
| Guardrails | NeMo Guardrails |
| Vector DB | Qdrant Cloud |
| Reranking | FlashRank |
| Embeddings | Jina embeddings |
| Document Parsing | pypdf + pdfplumber + python-docx + python-pptx |
| Observability | Pydantic Logfire + LangSmith |
| Evaluation | RAGAS + custom Tool Correctness |

## Getting Started

### 1. Install Dependencies

```powershell
python -m venv tenvv
.\tenvv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` and fill in your provider keys.

### 3. Add Local Documents And Run Ingestion

Place source documents under a local `DATA/` directory. The ingestion pipeline supports PDF, HTML, TXT, DOCX, and PPTX files. `DATA/` and `processed_data/` are gitignored so raw documents and generated chunks stay local.

```powershell
python -m app.ingestion.processor DATA --wipe
```

### 4. Launch The App

```powershell
uvicorn app.main:app --reload --port 8000
streamlit run ui/app.py
```

### 5. Run The Eval Suite

```powershell
streamlit run evals/app.py
```
