from langchain_core.prompts import ChatPromptTemplate
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
llm = ChatGroq(model="openai/gpt-oss-120b", groq_api_key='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')
prompt = ChatPromptTemplate(
    [
        ("system","You are a virtual doctor assistand help with medical suggestions"),
        ("user","Question:{question}")
    ]
)
st.title("Langchain Project with gemma Model")
input_text = st.text_input("what question in your mind?")
output_parser = StrOutputParser()
chain = prompt|llm|output_parser
if input_text:
    st.write(chain.invoke({"question":input_text}))