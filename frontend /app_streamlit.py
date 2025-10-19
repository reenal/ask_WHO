import streamlit as st
import requests
import os

BACKEND_URL = os.environ.get('BACKEND_URL', 'http://0.0.0.0:8000/api/query')

st.title("WHO RAG — QA")

query = st.text_area("Enter your query:", height=150)

top_k = st.number_input("Top K results:", min_value=1, max_value=10, value=3)

if st.button("Submit") and query:
    with st.spinner("Fetching summary..."):
        response = requests.post(
            BACKEND_URL,
            json={"query": query, "top_k": top_k}
        )
        if response.status_code == 200:
            summary = response.json().get("summary", "")
            st.subheader("Summary")
            st.text_area("", summary, height=1000)
        else:
            st.error(f"Error: {response.status_code} - {response.text}")