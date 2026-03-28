from typing import TypedDict
from langgraph.graph import StateGraph

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM, OllamaEmbeddings

import os

# ---------------------------
# STEP 1: LOAD + INDEX PDF
# ---------------------------
pdf_path = "sample.pdf"
loader = PyPDFLoader(pdf_path)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="llama3")

index_path = "faiss_index"

if os.path.exists(index_path):
    db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
else:
    db = FAISS.from_documents(splits, embeddings)
    db.save_local(index_path)

retriever = db.as_retriever()

# ---------------------------
# STEP 2: DEFINE STATE
# ---------------------------
class RAGState(TypedDict):
    question: str
    context: str
    answer: str
    final: str

llm = OllamaLLM(model="llama3")

# ---------------------------
# AGENT 1: RETRIEVER
# ---------------------------
def retrieve_agent(state: RAGState):
    docs = retriever.invoke(state["question"])
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"context": context}

# ---------------------------
# AGENT 2: ANSWER GENERATOR
# ---------------------------
def answer_agent(state: RAGState):
    prompt = f"""
Answer the question using ONLY the context below:

{state['context']}

Question: {state['question']}
"""
    response = llm.invoke(prompt)
    return {"answer": response}

# ---------------------------
# AGENT 3: REVIEWER
# ---------------------------
def reviewer_agent(state: RAGState):
    prompt = f"""
Improve clarity and correctness of this answer:

{state['answer']}
"""
    response = llm.invoke(prompt)
    return {"final": response}

# ---------------------------
# STEP 3: BUILD GRAPH
# ---------------------------
builder = StateGraph(RAGState)

# Adding nodes
builder.add_node("retrieve", retrieve_agent)
builder.add_node("answer", answer_agent)
builder.add_node("review", reviewer_agent)

# Defining flow
builder.set_entry_point("retrieve")
builder.add_edge("retrieve", "answer")
builder.add_edge("answer", "review")

graph = builder.compile()

# ---------------------------
# RUN LOOP
# ---------------------------
if __name__ == "__main__":
    while True:
        question = input("\nAsk from PDF (type 'exit'): ")
        if question.lower() == "exit":
            break

        result = graph.invoke({"question": question})

        print("\nFinal Answer:\n", result["final"])