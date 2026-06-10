from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline
import torch

def load_documents(docs_folder="docs/"):
    loader = DirectoryLoader(docs_folder, glob="*.txt", loader_cls=TextLoader)
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s).")
    return documents

def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")
    return chunks

def build_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local("faiss_index")
    print("Vector store built and saved.")
    return vector_store

def load_vector_store():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

def load_llm():
    device = 0 if torch.cuda.is_available() else -1
    qa_pipeline = pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        device=device,
        max_new_tokens=200,
        do_sample=False
    )
    print("LLM loaded.")
    return qa_pipeline

def build_prompt(question, context_chunks):
    context = "\n\n".join([doc.page_content for doc in context_chunks])
    prompt = f"""You are an expert industrial assistant.
Use ONLY the information below to answer the question.
If the answer is not in the context, say "I don't have that information."

Context:
{context}

Question: {question}

Answer:"""
    return prompt

def answer_question(question, vector_store, llm):
    relevant_docs = vector_store.similarity_search(question, k=3)
    prompt = build_prompt(question, relevant_docs)
    result = llm(prompt)[0]["generated_text"]
    if "Answer:" in result:
        answer = result.split("Answer:")[-1].strip()
    else:
        answer = result.strip()
    return answer, relevant_docs