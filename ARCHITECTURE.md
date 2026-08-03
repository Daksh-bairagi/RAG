# Enterprise Agentic RAG: LangGraph, Guardrails, Direct Groq, RAGAS Evals

```mermaid
graph LR
    subgraph UI ["Interface Layer"]
        CHAT["Streamlit Chat UI"]
        EVAL_UI["Streamlit Eval App"]
    end

    subgraph API_LAYER ["API + Safety"]
        API["FastAPI /query"]
        GR{"NeMo Guardrails"}
    end

    subgraph AGENT ["LangGraph Agentic Core"]
        PL["Planner\nIntent Classification"]
        RT["Retriever\nVector Search"]
        RS["Responder\nAnswer Generation"]
        MEM[("MemorySaver\nConversation History")]
    end

    subgraph RETRIEVAL ["Retrieval Layer"]
        QD[("Qdrant Cloud\nVector DB")]
        FR["FlashRank\nLocal Reranker"]
    end

    subgraph LLM ["LLM Layer"]
        G1["Groq\nLlama 3.3 70B"]
    end

    subgraph INGEST ["Ingestion Pipeline"]
        LOADER["Document Loaders\nPDF, HTML, DOCX, PPTX, TXT"]
        PARSED[("processed_data/\nLocal JSON Chunks")]
        EMB["Jina Embeddings"]
    end

    subgraph OBS ["Observability"]
        LF["Pydantic Logfire"]
        LS["LangSmith Tracing"]
    end

    subgraph EVALS ["RAGAS Evaluation Suite"]
        GD[("Golden Dataset\n15 Samples, 6 Guardrail Tests")]
        RAGAS["RAGAS Metrics"]
        TC["Tool Correctness"]
        JUDGE["Judge LLM\nGroq, JUDGE_GROQ Key"]
    end

    CHAT --> API
    EVAL_UI --> API
    API --> GR
    GR -->|"blocked"| CHAT
    GR -->|"pass"| PL
    PL -->|"technical"| RT
    PL -->|"conversational"| RS
    RT --> QD
    QD --> FR
    FR --> RS
    PL --> G1
    RS --> G1
    RS -.-> MEM
    MEM -.-> PL

    LOADER --> PARSED
    PARSED --> EMB
    EMB --> QD

    GD --> RAGAS
    GD --> TC
    RAGAS --> JUDGE

    API -.-> LF
    AGENT -.-> LS
```

## Compact View

```mermaid
graph TB
    A["1. Streamlit UI\nChat + Eval App"]
    B["2. FastAPI + NeMo Guardrails"]
    C["3. LangGraph Agent\nPlanner -> Retriever -> Responder"]
    D["4. Qdrant Cloud\n+ FlashRank Reranker"]
    E["5. Direct Groq\nLlama 3.3 70B"]
    F["6. Data Ingestion\nLocal Parsers + Jina Embeddings"]
    G["7. RAGAS Evals"]
    H["8. Monitoring\nLogfire + LangSmith"]

    A --> B --> C
    C --> D --> C
    C --> E
    F --> D
    A -.-> G
    B -.-> H
    C -.-> H
```
