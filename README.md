# Smart Research Assistant (RAG-Based Knowledge System)

A Retrieval-Augmented Generation (RAG) assistant designed for employees and interns to query large document collections (PDFs, TXT) through a conversational chat interface. The system ensures answers are strictly grounded in source data, verified by automated RAGAs evaluation metrics, and protected by real-time safety guardrails.

---

## 1. Project Workflow Stages

The assistant operates on a structured pipeline across five distinct stages:

```
[Upload Document] ➔ Ingestion (Recursive Splitting & ChromaDB persistence)
       │
[Submit Chat Query] ➔ Safety Audit (Guardrail validation)
       │
 (If Safe) ➔ Hybrid Retrieval (Dense Vector + Sparse BM25 RRF Fusion)
       │
       ➔ Grounded Generation (Option B: strict QA or history recall)
       │
       ➔ RAGAs Evaluation (Real-time Faithfulness, Relevancy, Precision scoring)
```

1. **Ingestion & Storage (`ingestion.py`)**:
   * Parses uploaded documents (PDF/TXT).
   * Segments text into CPU-friendly chunks (`500` characters, `50` overlap) using `RecursiveCharacterTextSplitter`.
   * Embeds chunks locally using the open-source Hugging Face `sentence-transformers/all-MiniLM-L6-v2` model.
   * Stores vector embeddings in a local, persistent directory via `ChromaDB`.

2. **Safety Audit Guardrail (`rag_pipeline.py`)**:
   * User queries are intercepted and classified using a strict moderation prompt.
   * If a prompt violates safety policies (violence, crime, self-harm, etc.), the pipeline halts immediately, outputs a safety violation warning, and bypasses database retrieval and RAGAs evaluation.

3. **Hybrid Ensemble Retrieval (`rag_pipeline.py`)**:
   * Combines semantic dense retrieval (Chroma vector search) and term-frequency sparse retrieval (BM25 search) using an `EnsembleRetriever` with Reciprocal Rank Fusion (RRF).
   * **Metadata Retrieval Booster**: If a query asks about metadata (e.g. *Who is the author?*), the retriever automatically injects pages 1 and 2 (the cover/title and copyright pages) into the context to ensure details are retrieved successfully.

4. **Conversational QA Chain & Memory (`rag_pipeline.py`)**:
   * Incorporates the past **three** messages of chat history to resolve pronouns and support multi-turn conversational memory.
   * Uses **Option B Answering Rules**:
     * Questions about the chat history are answered directly from the conversation history.
     * Questions about the documents are answered strictly from the retrieved context, returning a clear fallback message if the information is missing.

5. **RAGAs Verification (`evaluation.py`)**:
   * Measures **Faithfulness** (grounding), **Answer Relevancy** (focus), and **Context Precision** (ranking) in real-time.
   * Reverts to legacy RAGAs metric objects to remain natively compatible with local embedding wrappers, resolving modern library compatibility issues.

---

## 2. Setup & Activation

Follow these commands to configure the workspace on your local macOS terminal:

### Step 1: Activate the Virtual Environment
Navigate to your project directory and activate the pre-initialized virtual environment:
```bash
source .venv/bin/activate
```

### Step 2: Configure Environment Keys
Open the `.env` file in the root directory and add your Groq API key:
```ini
GROQ_API_KEY="gsk_your_actual_groq_api_key_here"
```

### Step 3: Install Dependencies
Ensure all libraries are installed inside your virtual environment:
```bash
pip install -r requirements.txt
```

---

## 3. Launching & Using the UI

### Run the Streamlit Application
Start the server from your terminal:
```bash
streamlit run app.py
```
This will spin up a local server and automatically open the application in your default web browser (usually at `http://localhost:8501`).

### How to Use the UI:
1. **Sidebar Configuration**:
   * **Generator LLM**: Select the model you want to run (e.g., `llama-3.3-70b-versatile` or `llama-3.1-8b-instant`).
   * **Upload Documents**: Drag and drop your PDFs or TXT files.
   * **Process & Index**: Click the process button. A spinner will show indexing progress, followed by a green success message detailing the total chunk count.
   * **Clear Vector Database**: Resets ChromaDB, clears active logs, and empties chat history.
2. **Main Panel Chat**:
   * Type any question in the chat input bar at the bottom.
   * View retrieved source text and page counts under the **Supporting Context & Sources** expander.
   * Check **System Reliability Metrics** expander to view real-time RAGAs scores (0.0 to 1.0) and verify if the answer is grounded.
