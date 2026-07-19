import os
import shutil
import tempfile
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def get_embeddings():
    """
    Initializes and returns local HuggingFace embeddings.
    Uses sentence-transformers/all-MiniLM-L6-v2 for fast, high-quality, local vector generation.
    """
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {'normalize_embeddings': True}
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

def process_document(uploaded_file, persist_directory):
    """
    Processes a Streamlit uploaded file:
    1. Saves the file bytes to a temporary directory.
    2. Uses PyPDFLoader or TextLoader based on file type.
    3. Splits text using RecursiveCharacterTextSplitter.
    4. Attaches file metadata (source and page).
    5. Saves chunks to ChromaDB.
    """
    # Create persistent directory if it doesn't exist
    os.makedirs(persist_directory, exist_ok=True)
    
    # Save uploaded file to temp file
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.read())
        temp_path = temp_file.name

    try:
        # Choose loader
        if suffix.lower() == '.pdf':
            loader = PyPDFLoader(temp_path)
            docs = loader.load()
        elif suffix.lower() in ['.txt', '.md']:
            loader = TextLoader(temp_path, encoding='utf-8')
            docs = loader.load()
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

        # Chunk documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            add_start_index=True
        )
        chunks = text_splitter.split_documents(docs)

        # Enforce metadata structure
        for chunk in chunks:
            chunk.metadata["source"] = uploaded_file.name
            if "page" not in chunk.metadata:
                chunk.metadata["page"] = 1

        # Persistent Indexing into ChromaDB
        embeddings = get_embeddings()
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_directory
        )
        return len(chunks)

    finally:
        # Clean up temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)

def clear_vector_store(persist_directory):
    """
    Recursively deletes the local Chroma database directory to reset memory.
    """
    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)
        return True
    return False
