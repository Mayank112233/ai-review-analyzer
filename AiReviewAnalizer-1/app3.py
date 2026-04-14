# app_v3.py

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List
import streamlit as st
from dotenv import load_dotenv
import pandas as pd

load_dotenv()


class ReviewAnalysis(BaseModel):
    summary: str
    sentiment: str
    pros: List[str]
    cons: List[str]
    key_themes: List[str]


model = ChatOpenAI(model="gpt-4o-mini")

structured_model = model.with_structured_output(ReviewAnalysis)


prompt = ChatPromptTemplate.from_template("""
Analyze the following list of product reviews and return:

1. Overall Summary
2. Overall Sentiment (positive, negative, neutral)
3. Common Pros (as a list)
4. Common Cons (as a list)
5. Key Themes (as a list)

Reviews:
{reviews}
""")


chain = prompt | structured_model


st.title("🤖 AI Review Analyzer - Version 3")

st.write("Analyze multiple reviews using AI (manual input or CSV upload)")

# File Upload
uploaded_file = st.file_uploader(" Upload CSV file (must contain 'review' column)", type=["csv"])

# Manual Input
reviews_text = st.text_area("Or enter multiple reviews (one per line):", height=150)

# Analyze Button
if st.button("🔍 Analyze Reviews"):

    # Case 1: File uploaded
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        if "review" not in df.columns:
            st.error("CSV must contain a 'review' column")
            st.stop()

        reviews_list = df["review"].dropna().tolist()

    # Case 2: Manual input
    elif reviews_text.strip():
        reviews_list = [r.strip() for r in reviews_text.split("\n") if r.strip()]

    else:
        st.warning("⚠️ Please upload a file or enter reviews.")
        st.stop()

    # Combine reviews into single string
    combined_reviews = "\n".join(reviews_list)

    # Run model
    with st.spinner("Analyzing reviews..."):
        result = chain.invoke({"reviews": combined_reviews})


    st.subheader("📄 Overall Summary")
    st.write(result.summary)

    st.subheader("😊 Overall Sentiment")
    st.write(result.sentiment)

    st.subheader("👍 Common Pros")
    st.write(result.pros)

    st.subheader("👎 Common Cons")
    st.write(result.cons)

    st.subheader("🔑 Key Themes")
    st.write(result.key_themes)