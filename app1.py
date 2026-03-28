# OPENAI SETUP

# from dotenv import load_dotenv
# import os

# from langchain_openai import ChatOpenAI
# from langchain_core.prompts import ChatPromptTemplate

# # Load API key
# load_dotenv()

# # Initialize model
# llm = ChatOpenAI(model="gpt-4.1-mini")

# # Create prompt template
# prompt = ChatPromptTemplate.from_template(
#     "Answer the following question clearly:\n{question}"
# )

# # Create chain
# chain = prompt | llm

# # Run app
# if __name__ == "__main__":
#     question = input("Ask something: ")
#     response = chain.invoke({"question": question})
#     print("\nAnswer:\n", response.content)
    
    

# ollamma setup
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate

# Initialize local Ollama model
llm = Ollama(model="llama3")   # you can also use "mistral"

# Create prompt template
prompt = ChatPromptTemplate.from_template(
    "Answer the following question clearly:\n{question}"
)

# Create chain
chain = prompt | llm

# Run app
if __name__ == "__main__":
    while True:
        question = input("\nAsk something (type 'exit' to quit): ")
        
        if question.lower() == "exit":
            break
        
        response = chain.invoke({"question": question})
        
        print("\nAnswer:\n", response)