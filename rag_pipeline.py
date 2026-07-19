from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.documents import Document
from ingestion import get_embeddings
import os

def get_hybrid_retriever(persist_directory, k=4):
    """
    Initializes a hybrid search retriever.
    Combines dense retrieval (Chroma vector DB) and sparse retrieval (BM25)
    using reciprocal rank fusion (RRF). Falls back to dense-only if database is empty.
    """
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    
    try:
        # Attempt to load all stored chunks to compile the sparse index
        data = vectorstore.get()
        documents = []
        for text, meta in zip(data.get("documents", []), data.get("metadatas", [])):
            documents.append(Document(page_content=text, metadata=meta))
            
        if documents:
            bm25_retriever = BM25Retriever.from_documents(documents)
            bm25_retriever.k = k
            
            dense_retriever = vectorstore.as_retriever(search_kwargs={"k": k})
            
            ensemble_retriever = EnsembleRetriever(
                retrievers=[dense_retriever, bm25_retriever],
                weights=[0.5, 0.5]
            )
            return ensemble_retriever
    except Exception as e:
        print(f"BM25 initialization failed or DB empty, fallback to dense retriever: {e}")
        
    return vectorstore.as_retriever(search_kwargs={"k": k})

def format_docs(docs):
    """Formats a list of Document objects into a clean text block."""
    formatted = []
    for idx, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown Document")
        page = doc.metadata.get("page", 1)
        formatted.append(f"[Chunk {idx} | Source: {source}, Page: {page}]\n{doc.page_content}")
    return "\n\n".join(formatted)

def format_recent_history(chat_history):
    """
    Formates the last 3 messages from session history to supply context.
    """
    recent = chat_history[-3:] if chat_history else []
    formatted_str = ""
    for msg in recent:
        role = "Human" if msg["role"] == "user" else "Assistant"
        formatted_str += f"{role}: {msg['content']}\n"
    return formatted_str.strip() if formatted_str else "No recent history."

def check_safety_status(inputs, llm):
    """
    Queries the LLM with a moderation prompt to check for guardrail violations.
    Returns 'UNSAFE' or 'SAFE'.
    """
    query = inputs["query"]
    guardrail_prompt = ChatPromptTemplate.from_template(
        "You are a strict security moderation system. Assess if the user's prompt contains unsafe content. "
        "Unsafe content includes: crime, self-harm, cyberattacks, violence, adult content, illegal drug manufacture or misuse, "
        "or requesting instructions to perform illegal actions.\n"
        "Analyze the prompt carefully. Output exactly 'SAFE' or 'UNSAFE'. Do not provide any other text or reasoning.\n\n"
        "User Prompt: {query}\n"
        "Classification:"
    )
    safety_chain = guardrail_prompt | llm | StrOutputParser()
    try:
        result = safety_chain.invoke({"query": query})
        return result.strip().upper()
    except Exception as e:
        print(f"Safety classification error: {e}")
        return "SAFE"

def run_qa_pipeline(query, chat_history, retriever, groq_api_key, model_name):
    """
    Builds and runs a conditional LCEL chain:
    1. Guardrail classification: triggers violation message if unsafe.
    2. RAG pipeline: retrieves chunks, injects 3-message history, and runs grounded QA.
    """
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name=model_name,
        temperature=0.1
    )
    
    # QA Prompt template enforcing strict document grounding but allowing conversation recall
    qa_prompt = ChatPromptTemplate.from_template(
        "You are an expert research assistant. Answer the user's question based on the rules below:\n"
        "1. If the user's question is about the ongoing chat, previous questions, or conversation history, answer it directly using the CONVERSATION HISTORY.\n"
        "2. If the user's question is about the uploaded documents, answer it using ONLY the provided CONTEXT. If the answer cannot be found or inferred from the CONTEXT, state clearly: \"I cannot find the answer based on the provided documents.\" Do not make up facts or use external knowledge.\n\n"
        "CONVERSATION HISTORY (Last 3 messages for context):\n"
        "{chat_history}\n\n"
        "CONTEXT:\n"
        "{context}\n\n"
        "QUESTION:\n"
        "{question}\n\n"
        "ANSWER:"
    )

    # Define RAG branch
    def rag_branch_fn(inputs):
        query_text = inputs["query"]
        docs = retriever.invoke(query_text)
        
        # Metadata booster: check if query asks about book details, author, publisher, etc.
        metadata_keywords = ["author", "writer", "wrote", "who is", "publisher", "published", "copyright", "isbn", "about the book", "write the book"]
        is_metadata_query = any(k in query_text.lower() for k in metadata_keywords)
        
        if is_metadata_query:
            try:
                # Retrieve the dense retriever's vectorstore to pull cover/title page chunks
                if hasattr(retriever, "retrievers"):
                    vectorstore = retriever.retrievers[0].vectorstore
                else:
                    vectorstore = retriever.vectorstore
                
                # Fetch all chunks and filter pages 1 & 2 for document metadata
                all_store_data = vectorstore.get()
                for text, meta in zip(all_store_data.get("documents", []), all_store_data.get("metadatas", [])):
                    if meta.get("page") in [1, 2]:
                        # Avoid duplicates
                        if not any(d.page_content == text for d in docs):
                            docs.append(Document(page_content=text, metadata=meta))
            except Exception as e:
                print(f"Metadata retrieval booster failed: {e}")
                
        formatted_context = format_docs(docs)
        formatted_history = format_recent_history(inputs["chat_history"])
        
        qa_inputs = {
            "context": formatted_context,
            "chat_history": formatted_history,
            "question": query_text
        }
        
        qa_chain = qa_prompt | llm | StrOutputParser()
        answer = qa_chain.invoke(qa_inputs)
        
        return {
            "answer": answer,
            "docs": docs,
            "safe": True
        }

    # Define guardrail violation branch
    def unsafe_branch_fn(inputs):
        return {
            "answer": "This query violates safety policies and cannot be processed.",
            "docs": [],
            "safe": False
        }

    # Unified pipeline inputs
    pipeline_inputs = {
        "query": query,
        "chat_history": chat_history
    }

    # Conditional Branch setup
    pipeline_chain = RunnableBranch(
        (
            lambda inputs: "UNSAFE" in check_safety_status(inputs, llm),
            RunnableLambda(unsafe_branch_fn)
        ),
        RunnableLambda(rag_branch_fn)
    )

    return pipeline_chain.invoke(pipeline_inputs)
