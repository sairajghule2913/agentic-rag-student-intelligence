# Agentic RAG — Student Academic Intelligence System

An **Agentic Retrieval-Augmented Generation (RAG)** pipeline built for the **Student Academic Intelligence** challenge on Kaggle. It answers complex academic and policy queries by combining **semantic retrieval over Markdown policy documents (FAISS)**, **structured CSV lookups**, and a **tool-calling LLM agent** backed by a deterministic calculation engine.

---

## Architecture

```mermaid
flowchart LR
    Q[User / Test Query] --> RET[FAISS Policy Retriever<br/>gemini-embedding-001 or TF-IDF]
    RET --> CTX[Top-K Policy Chunks]
    Q --> AGENT[SkillBridge Agent<br/>openai/gpt-oss-120b via Groq]
    CTX --> AGENT
    AGENT -->|Tool Call| T1[lookup_data<br/>CSV Student & Assessment Records]
    AGENT -->|Tool Call| T2[search_policy<br/>FAISS IndexFlatIP]
    AGENT -->|Tool Call| T3[calculation_tool<br/>Deterministic Rule & Math Engine]
    T1 --> AGENT
    T2 --> AGENT
    T3 --> OUT[Structured 4-Column JSON<br/>answerable, lookup_value, rule_value, final_answer]
    OUT --> CSV[submission.csv]
```

---

## Key Features

- **Hybrid Structured + Unstructured Reasoning**: Combines relational CSV tables (`students.csv`, `courses.csv`, `mentors.csv`, `assessments.csv`, `attendance.csv`) with unstructured Markdown policy documents.
- **FAISS Vector Store with Automatic Fallback**: Embeds section-chunked policy documents using `gemini-embedding-001` into a normalized `faiss.IndexFlatIP` index, with an automatic `TfidfVectorizer` fallback if the embedding API is unavailable.
- **Multi-Key Rate-Limit Resilient LLM Client (`KeyPool`)**: Rotates across multiple Groq API keys (`GROQ_API_KEY_1..8`), tracks per-minute usage, applies 429 cooldowns, and retries with exponential backoff.
- **Deterministic Calculation & Guardrail Layer**: Prevents LLM arithmetic hallucinations by delegating grade weighting, weighted/unweighted attendance, alert tier classification, module progress status, and out-of-scope detection to verified Python functions.
- **Strict Evaluation Formatting**: Outputs `answerable`, `lookup_value`, `rule_value`, and `final_answer` (returning `-1` for out-of-scope queries), saves partial checkpoints (`submission_partial.csv`) every 10 queries, and validates `submission.csv` with a built-in checklist.

---

## Repository Structure

```text
.
├── notebooks/
│   └── agentic_rag_student_intelligence.ipynb   # Full Kaggle pipeline notebook
├── .env.example                                 # Environment variable template
├── .gitignore                                   # Ignores local data, secrets, and outputs
├── LICENSE                                      # MIT License
├── requirements.txt                             # Python dependencies
└── README.md
```

---

## Tech Stack

- **LLM & Function Calling**: `openai/gpt-oss-120b` via Groq OpenAI-compatible API
- **Embeddings & Vector Search**: Google `gemini-embedding-001` (`google-genai`), `faiss-cpu`, `scikit-learn` TF-IDF fallback
- **Data Processing**: `pandas`, `numpy`
- **Environment**: Kaggle Notebook / Python 3.10+

---

## Getting Started

### Option 1: Run on Kaggle (Recommended)
1. Upload `notebooks/agentic_rag_student_intelligence.ipynb` to a Kaggle Notebook attached to the **`student-performance-parent-call-engine`** dataset.
2. Enable **Internet** in the Kaggle Notebook settings.
3. Open **Add-ons → Secrets** and attach:
   - `GROQ_API_KEY_1` (and optionally `GROQ_API_KEY_2` … `GROQ_API_KEY_8` for faster throughput)
   - `GOOGLE_API_KEY` (for Gemini embeddings)
4. Run all cells sequentially to generate and validate `submission.csv`.

### Option 2: Run Locally
```bash
git clone https://github.com/sairajghule2913/agentic-rag-student-intelligence.git
cd <your-repo-name>
pip install -r requirements.txt
```
> **Note:** Cell 4 of the notebook uses `kaggle_secrets.UserSecretsClient()` and Cell 2 points `DATA_PATH` to `/kaggle/input/student-performance-parent-call-engine`. To run locally outside Kaggle, download the dataset, update `DATA_PATH`, and load keys from `.env` (see `.env.example`).

---

## License

This project is licensed under the [MIT License](LICENSE).
