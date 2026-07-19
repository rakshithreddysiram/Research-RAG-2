import os
import streamlit as st
from dotenv import load_dotenv

# Load local environment configurations if present
load_dotenv()

from ingestion import process_document, clear_vector_store
from rag_pipeline import get_hybrid_retriever, run_qa_pipeline
from evaluation import evaluate_rag_response

# Application Settings
PERSIST_DIR = os.getenv("PERSIST_DIRECTORY", "./data/chromadb")

st.set_page_config(
    page_title="Smart Research Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark Mode / Professional styling
st.markdown("""
<style>
    .reportview-container {
        background: #0f1116;
    }
    .metric-card {
        border-radius: 8px;
        background-color: #1e222b;
        padding: 10px;
        margin: 5px;
    }
</style>
""", unsafe_allow_html=True)

# 1. State Initializations
if "messages" not in st.session_state:
    st.session_state.messages = []
if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = os.getenv("GROQ_API_KEY", "")
if "last_response_context" not in st.session_state:
    st.session_state.last_response_context = []
if "last_response_metrics" not in st.session_state:
    st.session_state.last_response_metrics = {}
if "last_response_safe" not in st.session_state:
    st.session_state.last_response_safe = True

# 2. Sidebar Configuration
with st.sidebar:
    st.title("⚙️ RAG Configuration")
    
    # Model Selection
    model_option = st.selectbox(
        "Generator LLM",
        options=["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        index=0,
        help="Select the model to generate responses and run evaluation."
    )

    st.markdown("---")
    st.subheader("📁 Ingestion Control Panel")
    
    uploaded_files = st.file_uploader(
        "Upload Documents (PDF / TXT)",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )
    
    if st.button("Process & Index Documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one document first.")
        else:
            total_chunks = 0
            with st.spinner("Processing documents into persistent vector database..."):
                for uploaded_file in uploaded_files:
                    try:
                        chunks = process_document(uploaded_file, PERSIST_DIR)
                        total_chunks += chunks
                    except Exception as e:
                        st.error(f"Error parsing {uploaded_file.name}: {e}")
            if total_chunks > 0:
                st.success(f"Success! Chunked and index verified. Total: {total_chunks} chunks.")
                
    st.markdown("---")
    if st.button("Clear Vector Database", type="secondary", use_container_width=True):
        if clear_vector_store(PERSIST_DIR):
            st.success("Database successfully cleared!")
            st.session_state.messages = []
            st.session_state.last_response_context = []
            st.session_state.last_response_metrics = {}
            st.session_state.last_response_safe = True
        else:
            st.info("No active vector database directory found to clear.")

# 3. Main UI Layout
st.title("🎓 Smart Research Assistant")
st.caption("A grounding-focused Retrieval-Augmented Generation (RAG) assistant with safety guardrails.")

# Render previous conversational statements
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User prompt logic
if query := st.chat_input("Ask a question based on uploaded context..."):
    if not st.session_state.groq_api_key:
        st.error("Groq API Key not found in the environment. Please add it to your .env file.")
    elif not os.path.exists(PERSIST_DIR):
        st.warning("Vector database empty. Please upload and process documents first.")
    else:
        # Display human query
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)
            
        # Processing indicator
        with st.chat_message("assistant"):
            # Execute RAG Pipeline with safety branch check
            with st.spinner("Running safety audit and processing query..."):
                # We fetch the hybrid retriever
                retriever = get_hybrid_retriever(PERSIST_DIR)
                
                # Run the chain pipeline
                result = run_qa_pipeline(
                    query=query,
                    chat_history=st.session_state.messages[:-1], # pass historical chat messages (excluding current query)
                    retriever=retriever,
                    groq_api_key=st.session_state.groq_api_key,
                    model_name=model_option
                )
                
                answer = result["answer"]
                docs = result["docs"]
                is_safe = result["safe"]
            
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.last_response_context = docs
            st.session_state.last_response_safe = is_safe
            
            # If prompt was safe, perform RAGAs evaluation assessment
            if is_safe and docs:
                with st.spinner("Calculating grounding & quality metrics via RAGAs..."):
                    metrics = evaluate_rag_response(
                        question=query,
                        contexts=docs,
                        answer=answer,
                        groq_api_key=st.session_state.groq_api_key,
                        model_name=model_option
                    )
                    st.session_state.last_response_metrics = metrics
            else:
                st.session_state.last_response_metrics = {}

# 4. Displaying Collapsible Context/Score Containers
if st.session_state.last_response_safe and st.session_state.last_response_context:
    st.markdown("---")
    
    # Expander 1: Supporting Document Sources
    with st.expander("🔍 Supporting Context & Sources", expanded=False):
        for idx, doc in enumerate(st.session_state.last_response_context, 1):
            source_name = doc.metadata.get("source", "Unknown Document")
            page_num = doc.metadata.get("page", 1)
            st.markdown(f"**Chunk {idx}** | Source: `{source_name}` (Page {page_num})")
            st.info(doc.page_content)
            
    # Expander 2: RAGAs System Quality Metrics
    if st.session_state.last_response_metrics:
        with st.expander("📈 System Reliability Metrics (RAGAs Assessment)", expanded=True):
            metrics = st.session_state.last_response_metrics
            
            if "error" in metrics:
                st.warning(f"Failed to generate automated scores: {metrics['error']}")
            else:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        label="Faithfulness (Groundedness)", 
                        value=f"{metrics['faithfulness']:.2f}",
                        help="Measures whether the generated answer is strictly based on context. 1.0 means no hallucinations."
                    )
                with col2:
                    st.metric(
                        label="Answer Relevance", 
                        value=f"{metrics['answer_relevance']:.2f}",
                        help="Measures if the answer directly answers the query. High values mean no off-topic rambling."
                    )
                with col3:
                    st.metric(
                        label="Context Precision", 
                        value=f"{metrics['context_precision']:.2f}",
                        help="Measures if the retriever loaded relevant chunks first. High values represent search accuracy."
                    )
                
                # Visual Indicator
                avg_score = (metrics['faithfulness'] + metrics['answer_relevance'] + metrics['context_precision']) / 3.0
                if avg_score >= 0.8:
                    st.success("✔️ RAG System outputs are verified reliable and fully grounded in context.")
                elif avg_score >= 0.5:
                    st.warning("⚠️ Review answer: retrieval contexts might have low relevance or precision.")
                else:
                    st.error("❌ High hallucination risk. Try uploading clearer documents or check key phrases.")
elif not st.session_state.last_response_safe:
    st.markdown("---")
    st.error("⚠️ System halted pipeline: Guardrail violation detected. Sources and RAGAs evaluation suppressed.")
