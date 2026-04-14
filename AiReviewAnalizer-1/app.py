from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI()

prompt = ChatPromptTemplate.from_template("""
Analyze the following product review and return:
1. summary
2. sentiment(positive,negative, neutral)
3. pros(comma seperate )
4. cons(comma seperated)
5. key Theme (comma seperated)
                            
Review:
{review}
""")

parser = StrOutputParser()

chain = prompt | model | parser

st.title("AI Review Analyze")
review = st.text_area("Enter product review:")
if st.button("Analyze"):
    result = chain.invoke({"review": review})
    st.write(result)


