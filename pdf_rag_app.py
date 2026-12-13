
import streamlit as st
import numpy as np
from pypdf import PdfReader
from google import genai

# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="PDF Chat Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF Chat Assistant")
st.caption("Upload your PDFs and ask questions using Gemini AI + RAG.")

# ==============================
# MODEL CONFIGURATION
# ==============================

GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

# ==============================
# SESSION STATE
# ==============================

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed" not in st.session_state:
    st.session_state.processed = False

# ==============================
# TEXT EXTRACTION
# ==============================

def extract_text_from_pdf(uploaded_file):

    reader = PdfReader(uploaded_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "text": text,
                "page": page_number
            })

    return pages


# ==============================
# TEXT CHUNKING
# ==============================

def create_chunks(pages, pdf_name, chunk_size=1000):

    chunks = []

    for page in pages:

        text = page["text"]

        for start in range(0, len(text), chunk_size):

            chunk_text = text[start:start + chunk_size]

            if chunk_text.strip():

                chunks.append({
                    "text": chunk_text,
                    "pdf": pdf_name,
                    "page": page["page"]
                })

    return chunks


# ==============================
# GENERATE EMBEDDINGS
# ==============================

def generate_embedding(client, text):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text
    )

    return response.embeddings[0].values


# ==============================
# PROCESS PDF FILES
# ==============================

def process_pdfs(client, uploaded_files):

    all_chunks = []

    progress = st.progress(0)
    status = st.empty()

    total_files = len(uploaded_files)

    for index, uploaded_file in enumerate(uploaded_files):

        status.write(f"Reading {uploaded_file.name}...")

        pages = extract_text_from_pdf(uploaded_file)

        if not pages:
            raise ValueError(
                f"No readable text found in {uploaded_file.name}."
            )

        pdf_chunks = create_chunks(
            pages,
            uploaded_file.name
        )

        all_chunks.extend(pdf_chunks)

        progress.progress((index + 1) / total_files)

    if not all_chunks:
        raise ValueError("No text chunks were created.")

    status.write("Generating embeddings...")

    for index, chunk in enumerate(all_chunks):

        chunk["embedding"] = generate_embedding(
            client,
            chunk["text"]
        )

    progress.progress(1.0)
    status.success("PDFs processed successfully!")

    return all_chunks


# ==============================
# SEMANTIC SEARCH
# ==============================

def search_documents(client, question, chunks, top_k=4):

    question_embedding = np.array(
        generate_embedding(client, question)
    )

    embeddings = np.array([
        chunk["embedding"] for chunk in chunks
    ])

    # Cosine similarity
    question_norm = np.linalg.norm(question_embedding)
    embedding_norms = np.linalg.norm(
        embeddings, axis=1
    )

    similarities = np.dot(
        embeddings, question_embedding
    ) / (embedding_norms * question_norm + 1e-10)

    best_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in best_indices:
        results.append(chunks[index])

    return results


# ==============================
# GEMINI QUESTION ANSWERING
# ==============================

def ask_gemini(client, question, relevant_chunks):

    context = ""

    for chunk in relevant_chunks:

        context += (
            f"\nPDF: {chunk['pdf']}\n"
            f"Page: {chunk['page']}\n"
            f"Content: {chunk['text']}\n"
        )

    prompt = f"""
You are a helpful PDF question-answering assistant.

Answer the user's question using the provided PDF context.

Rules:
1. Use the PDF content as your primary source.
2. Do not invent information.
3. If the answer is not available in the documents,
   clearly say that it is not mentioned in the uploaded PDFs.
4. Explain answers in simple and clear language.
5. Mention the PDF name and page number when possible.

PDF CONTEXT:
{context}

USER QUESTION:
{question}
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    return response.text


# ==============================
# SIDEBAR
# ==============================

with st.sidebar:

    st.header("⚙️ Configuration")

    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Paste your Gemini API key"
    )

    st.caption("Get your API key from Google AI Studio.")

    st.divider()

    st.header("📂 Upload PDFs")

    uploaded_files = st.file_uploader(
        "Choose up to 2 PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files and len(uploaded_files) > 2:

        st.warning("Please upload a maximum of 2 PDFs.")

    process_button = st.button(
        "🚀 Process PDFs",
        use_container_width=True,
        disabled=not api_key or not uploaded_files
    )

    if process_button:

        try:

            client = genai.Client(api_key=api_key)

            with st.spinner("Processing your PDFs..."):

                st.session_state.chunks = process_pdfs(
                    client,
                    uploaded_files
                )

                st.session_state.processed = True
                st.session_state.chat_history = []

            st.success("Your PDFs are ready!")

        except Exception as error:

            st.session_state.processed = False
            st.error(f"Processing failed: {error}")


# ==============================
# MAIN DASHBOARD
# ==============================

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "PDFs Uploaded",
        len(uploaded_files) if uploaded_files else 0
    )

with col2:

    st.metric(
        "Document Chunks",
        len(st.session_state.chunks)
    )

st.divider()

st.subheader("💬 Ask Questions About Your PDFs")

if st.session_state.processed:

    # Display previous conversation
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask something about your uploaded PDFs..."
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                client = genai.Client(api_key=api_key)

                with st.spinner("Searching your PDFs..."):

                    relevant_chunks = search_documents(
                        client,
                        question,
                        st.session_state.chunks
                    )

                    answer = ask_gemini(
                        client,
                        question,
                        relevant_chunks
                    )

                st.markdown(answer)

                st.markdown("**Sources:**")

                for chunk in relevant_chunks:

                    st.caption(
                        f"{chunk['pdf']} — Page {chunk['page']}"
                    )

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:

                st.error(f"Error: {error}")

else:

    st.info(
        "👈 Enter your Gemini API key, upload your PDFs "
        "and click Process PDFs to get started."
    )
