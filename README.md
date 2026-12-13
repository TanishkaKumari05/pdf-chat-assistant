
# 📄 PDF Chat Assistant

AI-powered RAG chatbot – upload up to 2 PDFs and ask anything about them.

Built with Python, Streamlit, and the Gemini API.

---

## Features

- Upload up to 2 PDFs and ask questions about their content.
- Answers generated using Retrieval-Augmented Generation (RAG).
- Retrieves relevant information from uploaded documents.
- Shows which PDF and document chunks were used to generate answers.
- Interactive dark-themed user interface.
- Supports document-based question answering using Gemini AI.

---

## Tech Stack

- **Programming Language:** Python
- **Frontend:** Streamlit
- **AI Model:** Google Gemini API
- **AI Architecture:** Retrieval-Augmented Generation (RAG)
- **PDF Processing:** PyPDF
- **Libraries:** Python libraries listed in `requirements.txt`

---

## Project Workflow

1. Upload PDF documents.
2. Extract text from uploaded PDFs.
3. Split extracted text into smaller chunks.
4. Retrieve relevant chunks based on the user's question.
5. Send the retrieved context to Gemini AI.
6. Generate answers based on the document content.
7. Display relevant document sources.

---

## Project Structure

```text
pdf-chat-assistant/
│
├── pdf_rag_app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Gemini API

- Visit [Google AI Studio](https://aistudio.google.com/).
- Generate a Gemini API key.
- Enter your API key in the application's sidebar.

### 3. Run the Application

```bash
streamlit run pdf_rag_app.py
```

---

## Use Cases

- Understanding academic notes and study materials.
- Summarising lengthy PDF documents.
- Finding information in research papers.
- Understanding technical documentation.
- Extracting relevant information from multiple PDFs.

---

## Future Enhancements

- Support for additional document formats.
- Chat history and conversation memory.
- Improved document retrieval.
- Export AI-generated summaries.

---

## Project Information

- **Project Name:** PDF Chat Assistant
- **Domain:** Generative AI
- **Category:** AI-Powered Document Question Answering

**Developed using Python, Streamlit, Google Gemini API, and RAG.**
