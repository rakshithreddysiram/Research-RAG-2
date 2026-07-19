import os
import pandas as pd
import sys
from unittest.mock import MagicMock

# Dynamic mock injection to fix RAGAs import error for missing vertexai module in newer langchain versions
sys.modules['langchain_community.chat_models.vertexai'] = MagicMock()

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from ingestion import get_embeddings

def evaluate_rag_response(question, contexts, answer, groq_api_key, model_name="llama-3.1-8b-instant"):
    """
    Evaluates the quality of a RAG generation in real time using RAGAs and Groq.
    Measures Faithfulness, Answer Relevance, and Context Precision using legacy metrics
    compatible with LangchainLLMWrapper and LangchainEmbeddingsWrapper.
    """
    try:
        # Wrap LLM for RAGAs compatibility
        evaluator_llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name=model_name,
            temperature=0.0
        )
        
        # Local Hugging Face embeddings wrapper
        evaluator_embeddings = get_embeddings()
        
        ragas_llm = LangchainLLMWrapper(evaluator_llm)
        ragas_embeddings = LangchainEmbeddingsWrapper(evaluator_embeddings)
        
        # Configure the legacy metric instances
        faithfulness.llm = ragas_llm
        
        answer_relevancy.llm = ragas_llm
        answer_relevancy.embeddings = ragas_embeddings
        
        context_precision.llm = ragas_llm
        context_precision.embeddings = ragas_embeddings

        # Format context strings for RAGAs input
        context_texts = [c.page_content for c in contexts]

        # Prepare payload (using answer as reference proxy for context precision reference-free check)
        data = {
            "question": [question],
            "contexts": [context_texts],
            "answer": [answer],
            "reference": [answer]
        }
        
        dataset = Dataset.from_dict(data)
        
        # Run assessment
        score_results = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision]
        )
        
        # Get the average scores dictionary from EvaluationResult._repr_dict
        scores = getattr(score_results, "_repr_dict", {})
        return {
            "faithfulness": float(scores.get("faithfulness", 0.0)),
            "answer_relevance": float(scores.get("answer_relevancy", 0.0)),
            "context_precision": float(scores.get("context_precision", 0.0))
        }

    except Exception as e:
        print(f"RAGAs Evaluation Error: {e}")
        # Fallback values if API limit or other issue is encountered
        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "context_precision": 0.0,
            "error": str(e)
        }
