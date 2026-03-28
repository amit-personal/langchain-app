from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
import os

# STEP 1: Load PDF
pdf_path = "sample.pdf"
loader = PyPDFLoader(pdf_path)
docs = loader.load()

# STEP 2: Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# STEP 3: Create embeddings (local, free)
embeddings = OllamaEmbeddings(model="llama3")

# STEP 4: Store or load vector DB with auto-refresh
index_path = "faiss_index"

if os.path.exists(index_path):
    pdf_modified_time = os.path.getmtime(pdf_path)
    index_modified_time = os.path.getmtime(index_path)

    if pdf_modified_time > index_modified_time:
        print("PDF updated. Recreating FAISS index...")
        db = FAISS.from_documents(splits, embeddings)
        db.save_local(index_path)
    else:
        print("Loading existing FAISS index...")
        db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
else:
    print("Creating new FAISS index...")
    db = FAISS.from_documents(splits, embeddings)
    db.save_local(index_path)

# STEP 5: Retriever
retriever = db.as_retriever()

# STEP 6: LLM
llm = OllamaLLM(model="llama3")

# STEP 7: Prompt
prompt = ChatPromptTemplate.from_template(
    """Answer the question based only on the context below:

{context}

Question: {question}
"""
)

# STEP 8: RAG chain

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


while True:
    question = input("\nAsk from PDF (type 'exit' to quit): ")
    if question.lower() == "exit":
        break

    docs = retriever.invoke(question)
    context = format_docs(docs)

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    print("\nAnswer:\n", response)