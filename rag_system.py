
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from llama_cpp import Llama
import os
import sqlite3
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import initialize_agent, AgentType

# Step 1: Load and split documents
def load_and_split_documents():
    all_docs = []
    docs_path = "docs"
    
    # Only load PDFs and txt files that actually exist in docs/
    if os.path.exists(docs_path):
        for file in os.listdir(docs_path):
            full_path = os.path.join(docs_path, file)
            if file.endswith(".txt"):
                try:
                    text_loader = TextLoader(full_path, encoding="utf-8")
                    all_docs.extend(text_loader.load())
                except Exception as e:
                    print(f"Error loading txt {file}: {e}")
            elif file.endswith(".pdf"):
                try:
                    pdf_loader = PyPDFLoader(full_path)
                    all_docs.extend(pdf_loader.load())
                except Exception as e:
                    print(f"Error loading pdf {file}: {e}")
    
    # If no documents, return empty list (FAISS can handle it)
    if not all_docs:
        print("No documents found in docs/ folder. Index will be empty until files are uploaded.")
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = text_splitter.split_documents(all_docs)
    return chunks

# Step 2: Create embeddings and FAISS index
def create_vector_store(chunks):
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embedding_model)
    vector_store.save_local("faiss_index")
    return vector_store

# Step 3: Set up SQLite database for logging
def init_db():
    conn = sqlite3.connect("query_log.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS queries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            answer TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

# Step 4: Log query to SQLite
def log_query(question, answer):
    conn = sqlite3.connect("query_log.db")
    cursor = conn.cursor()
    cursor.execute("INSERT INTO queries (question, answer) VALUES (?, ?)", (question, answer))
    conn.commit()
    conn.close()

# Step 5: Set up the language model (Qwen2-7B-Instruct wrapped in LangChain)
from langchain_community.llms import LlamaCpp

llm = LlamaCpp(
    model_path="C:/Users/user/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct-GGUF/snapshots/c3024c6fff0a02d52119ecee024bbb93d4b4b8e4/qwen2-7b-instruct-q4_k_m.gguf",
    n_ctx=4096,
    n_batch=128,
    n_threads=4,
    temperature=0.1,
    max_tokens=500,
    verbose=False  # Less console spam
)

# Replace 'generator' with 'llm' everywhere in answer_question


# Step 6: Function to answer questions
def answer_question(question, vector_store):
    # Retrieve top 6 relevant chunks
    docs = vector_store.similarity_search(question, k=8)
    context = " ".join([doc.page_content for doc in docs])
    
    # Optimized prompt
    prompt = f"[INST] Context: {context}\n\nQuestion: {question}\n\nAnswer using only the provided context. For list-based questions, provide each item in bullet points, including a one-line description if explicitly requested. Be complete, concise, and accurate. If the context lacks relevant information, respond with: 'Not enough information in the provided context.' [/INST]"
    
    # Generate answer
    response = llm.invoke(prompt)  # ← use .invoke() for LangChain compatibility
    answer = response.strip()
    
    # Fallback to web search if context is insufficient
    # In answer_question function, replace the fallback block with:
    if 'Not enough information' in answer:
        print("Trying web search...")
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = [r for r in ddgs.text(question, max_results=5)]  # ← remove "Search for:"
                if results:
                    answer += "\n\nWeb search results:\n" + "\n".join([f"- {r['title']}: {r['body'][:300]}" for r in results])
                else:
                    answer += "\n\nNo web results found."
        except Exception as e:
            print(f"Web search failed: {e}")
            answer += "\n\n(Web search unavailable - please try again later.)"
    
    # Log query
    log_query(question, answer)
    return answer

# Main execution
if __name__ == "__main__":
    print("Initializing database...")
    init_db()
    
    print("Loading and processing documents...")
    chunks = load_and_split_documents()
    
    print("Creating or loading vector store...")
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    if os.path.exists("faiss_index"):
        vector_store = FAISS.load_local("faiss_index", embedding_model, allow_dangerous_deserialization=True)
        print("Loaded existing FAISS index.")
    else:
        vector_store = create_vector_store(chunks)
        print("Created new FAISS index.")
    
    # Interactive question loop
    while True:
        question = input("Enter your question (or 'exit' to quit): ")
        if question.lower() == 'exit':
            break
        if not question.strip():
            print("Please enter a valid question.")
            continue
        print("Generating answer...")
        answer = answer_question(question, vector_store)
        print(f"Question: {question}\nAnswer: {answer}\n")