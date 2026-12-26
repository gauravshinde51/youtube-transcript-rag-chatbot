# 🎥 YouTube Transcript RAG Chatbot

An AI-powered chatbot that allows users to interact with YouTube video content by asking questions and receiving context-aware answers based on video transcripts.

Built using **Python, Streamlit, LangChain, Ollama, FAISS, and Nomic Embeddings**.

## ✨ Features

- 🎬 **YouTube Transcript Extraction:** Extracts transcripts from YouTube videos.
- 🤖 **AI-Powered Q&A:** Ask questions about video content using a local LLM.
- 🔍 **Semantic Search:** Retrieves relevant transcript chunks using vector similarity search.
- 🧠 **Retrieval-Augmented Generation (RAG):** Generates answers grounded in retrieved transcript context.
- ⚡ **Local LLM Integration:** Uses Ollama to run models locally.
- 🎨 **Streamlit Interface:** Simple and interactive web application.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| LangChain | RAG pipeline orchestration |
| YouTube Transcript API | Transcript extraction |
| Ollama | Local LLM inference |
| Mistral | Language model |
| Nomic Embed Text | Text embeddings |
| FAISS | Vector similarity search |

## 🏗️ Architecture

```text
YouTube Video URL
       |
       ▼
Transcript Extraction
       |
       ▼
Text Cleaning & Chunking
       |
       ▼
Nomic Embeddings
       |
       ▼
FAISS Vector Database
       |
       ▼
User Question
       |
       ▼
Semantic Retrieval
       |
       ▼
Relevant Context + Question
       |
       ▼
Ollama (Mistral LLM)
       |
       ▼
Context-Aware Answer
```

## 📁 Project Structure

```text
youtube-transcript-rag-chatbot/
│
├── app.py              # Streamlit application
├── rag_pipeline.py     # RAG processing and retrieval
├── requirements.txt    # Python dependencies
├── assets/
│   └── background.png  # Application background
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/gauravshinde51/youtube-transcript-rag-chatbot.git

cd youtube-transcript-rag-chatbot
```

### 2. Create a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Download Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull mistral
ollama pull nomic-embed-text
```

Make sure Ollama is running locally.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## 💡 How It Works

1. The user provides a YouTube video URL.
2. The application extracts the video's transcript.
3. The transcript is split into smaller text chunks.
4. Nomic Embeddings converts the chunks into vector representations.
5. FAISS indexes the vectors for efficient similarity search.
6. When a user asks a question, relevant transcript chunks are retrieved.
7. The retrieved context is passed to the Mistral LLM through Ollama.
8. The chatbot generates an answer based on the retrieved information.

## 🔮 Future Enhancements

- Support for multiple YouTube videos in a single knowledge base.
- Source timestamps and transcript references in answers.
- Conversation memory for follow-up questions.
- Support for PDF and document ingestion.
- Cloud-based deployment.
- Improved retrieval using hybrid search and reranking.

## 👨‍💻 Author

**Gaurav Shinde**

- GitHub: https://github.com/gauravshinde51
- Project Repository: https://github.com/gauravshinde51/youtube-transcript-rag-chatbot

---

⭐ If you find this project useful, consider giving it a star!
