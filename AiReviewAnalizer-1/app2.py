from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

class ReviewAnalysis(BaseModel):
    summary: str
    sentiment: str
    pros: List[str]
    cons: List[str]
    key_themes: List[str]

model = ChatOpenAI(model="gpt-4o-mini")

# Structured Model (NEW 🔥)
structured_model = model.with_structured_output(ReviewAnalysis)

# Prompt
prompt = ChatPromptTemplate.from_template("""
Analyze the following product review and return:

1. Summary
2. Sentiment (positive, negative, neutral)
3. Pros (as a list)
4. Cons (as a list)
5. Key Themes (as a list)

Review:
{review}
""")

chain = prompt | structured_model
# UI
st.title("AI Review Analyzer - Version 2")

review = st.text_area("Enter product review:")

if st.button("Analyze"):
    result = chain.invoke({"review": review})

    st.subheader("📄 Summary")
    st.write(result.summary)

    st.subheader("😊 Sentiment")
    st.write(result.sentiment)

    st.subheader("👍 Pros")
    st.write(result.pros)

    st.subheader("👎 Cons")
    st.write(result.cons)

    st.subheader("🔑 Key Themes")
    st.write(result.key_themes)