import os
import tempfile
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

st.set_page_config(page_title="Enterprise AI Hub")
st.title("🏭 Enterprise AI Hub")

uploaded_file = st.file_uploader(
    "Upload a PDF Document",
    type=["pdf"]
)

if uploaded_file:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    if st.button("Process Document"):

        with st.spinner("Processing PDF..."):

            st.write("Step 1: Loading PDF")

            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

            st.write(f"Pages Loaded: {len(documents)}")

            st.write("Step 2: Creating Chunks")

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = splitter.split_documents(documents)

            st.write(f"Chunks Created: {len(chunks)}")

            st.write("Step 3: Loading Embedding Model")

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            st.write("Step 4: Creating FAISS Database")

            vector_db = FAISS.from_documents(
                chunks,
                embeddings
            )

            st.session_state["vector_db"] = vector_db

            st.success("✅ PDF Processed Successfully")

if "vector_db" in st.session_state:

    st.subheader("Ask Questions")

    question = st.text_input(
        "Ask a question about the uploaded PDF"
    )

    if question:

        st.write("Question received:", question)

        docs = st.session_state["vector_db"].similarity_search(
            question,
            k=3
        )

        st.write("Documents found:", len(docs))

        st.subheader("Answer")

        answer = ""

        for doc in docs:
            answer += doc.page_content + "\n\n"

        st.write(answer[:3000])