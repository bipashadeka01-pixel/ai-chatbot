import os
from chatbot import (load_documents, chunk_documents,
                     build_vector_store, load_vector_store,
                     load_llm, answer_question)

def main():
    print("=" * 50)
    print("  Industrial Chatbot — CLI Mode")
    print("=" * 50)

    if not os.path.exists("faiss_index"):
        print("\nBuilding knowledge base for the first time...")
        docs = load_documents()
        chunks = chunk_documents(docs)
        vector_store = build_vector_store(chunks)
    else:
        print("\nLoading existing knowledge base...")
        vector_store = load_vector_store()

    llm = load_llm()
    print("\nChatbot ready! Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        if not question:
            continue

        answer, sources = answer_question(question, vector_store, llm)
        print(f"\nBot: {answer}")
        print(f"\n[Sources used: {len(sources)} chunk(s)]")
        print("-" * 40 + "\n")

if __name__ == "__main__":
    main()