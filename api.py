from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from typing import TypedDict
from langgraph.graph import StateGraph

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM, OllamaEmbeddings

import os

# ---------------------------
# INIT FASTAPI
# ---------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for dev only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# LOAD + INDEX (RUNS ON START)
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

retriever = db.as_retriever(search_kwargs={"k": 3})

llm = OllamaLLM(model="llama3")

# ---------------------------
# STATE
# ---------------------------
class RAGState(TypedDict):
    question: str
    context: str
    answer: str
    final: str

# ---------------------------
# AGENTS
# ---------------------------
def retrieve_agent(state: RAGState):
    docs = retriever.invoke(state["question"])
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"context": context}

def answer_agent(state: RAGState):
    prompt = f"""
Answer the question using ONLY the context below.
If not found, say you don't know.

{state['context']}

Question: {state['question']}
"""
    response = llm.invoke(prompt)
    return {"answer": response}

def reviewer_agent(state: RAGState):
    prompt = f"""
Improve clarity and correctness:

{state['answer']}
"""
    response = llm.invoke(prompt)
    return {"final": response}

# ---------------------------
# GRAPH
# ---------------------------
builder = StateGraph(RAGState)

builder.add_node("retrieve", retrieve_agent)
builder.add_node("answer", answer_agent)
builder.add_node("review", reviewer_agent)

builder.set_entry_point("retrieve")
builder.add_edge("retrieve", "answer")
builder.add_edge("answer", "review")

graph = builder.compile()

# ---------------------------
# REQUEST MODEL
# ---------------------------
class QueryRequest(BaseModel):
    question: str

# ---------------------------
# API ENDPOINT
# ---------------------------
@app.post("/ask")
def ask_question(request: QueryRequest):
    result = graph.invoke({"question": request.question})
    return {"answer": result["final"]}