import streamlit as st
import tempfile
from ingestion.pdf_ingest import ingest_pdf
from main import run_agentic_rag

st.set_page_config("Agentic RAG (Docs + Web)", layout="wide")
st.title("🧠 Agentic RAG with PDF + Web Search")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        ingest_pdf(tmp.name)
    st.success("PDF ingested into vector database")

query = st.text_input("Ask a question")
if st.button("Ask"):
    if query.strip():
        with st.spinner("Agents thinking..."):
            answer = run_agentic_rag(query)
            st.markdown("### ✅ Answer")
            st.write(answer)
    else:
        st.warning("Please enter a question")
