# 🔍 Wikipedia RAG - Retrieval-Augmented Generation

A powerful Question & Answer system that leverages Wikipedia as a knowledge source, combining LangChain, HuggingFace models, and ChromaDB for intelligent, context-aware responses.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-1.2.6-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.53.1-red.svg)

## ✨ Features

- **Dynamic Knowledge Base**: Fetch and index Wikipedia articles on any topic
- **Semantic Search**: Find relevant information using vector similarity search
- **AI-Powered Responses**: Generate contextual answers using HuggingFace LLMs
- **Interactive Chat Interface**: Beautiful Streamlit-based UI with chat history
- **Persistent Storage**: ChromaDB vector store for fast retrieval
- **Configurable Settings**: Customize chunk sizes, model selection, and more

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Framework | LangChain |
| Embeddings | HuggingFace (Qwen/Qwen3-Embedding-8B) |
| LLM | DeepSeek-V3.1 |
| Vector Store | ChromaDB |
| UI | Streamlit |
| Data Source | Wikipedia |

## 📁 Project Structure

```
WikiRag/
├── wikirag.py           # Core RAG implementation with Streamlit UI
├── wikirag_chain.py     # LangChain LCEL chain implementation
├── withUI.py            # Enhanced UI version with advanced features
├── requirements.txt     # Python dependencies
├── .env                 # Environment variables (HuggingFace API key)
└── chroma_db_*/         # Persisted vector stores (auto-generated)
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- HuggingFace API token

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Vikaskanturi/Wikipedia-based-RAG-.git
   cd WikiRag
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   
   Create a `.env` file in the project root:
   ```env
   HUGGINGFACEHUB_API_TOKEN=your_huggingface_api_token_here
   ```

### Running the Application

**Basic RAG Interface:**
```bash
streamlit run wikirag.py
```

**Enhanced UI Version (Recommended):**
```bash
streamlit run withUI.py
```

**Command-line Chain (for testing):**
```bash
python wikirag_chain.py
```

## 💡 Usage

1. **Initialize Knowledge Base**: Enter a topic (e.g., "Machine Learning") and click "Initialize Knowledge Base"
2. **Ask Questions**: Type your questions in the chat interface
3. **View Sources**: Expand retrieved context to see source documents
4. **Adjust Settings**: Use the sidebar to configure models and parameters

### Configuration Options

| Setting | Description | Default |
|---------|-------------|---------|
| Chunk Size | Size of text chunks for processing | 1000 |
| Chunk Overlap | Overlap between chunks | 200 |
| Number of Results | Documents to retrieve per query | 4 |
| Embedding Model | Model for text embeddings | Qwen3-Embedding-8B |
| LLM Model | Language model for generation | DeepSeek-V3.1 |

## 🏗️ Architecture

```mermaid
flowchart LR
    A[User Query] --> B[Wikipedia Retriever]
    B --> C[Text Splitter]
    C --> D[Embedding Model]
    D --> E[ChromaDB Vector Store]
    A --> F[Similarity Search]
    E --> F
    F --> G[Retrieved Context]
    G --> H[Prompt Template]
    A --> H
    H --> I[LLM - DeepSeek]
    I --> J[Generated Answer]
```

## 📝 Available Scripts

| Script | Description |
|--------|-------------|
| `wikirag.py` | Main Streamlit application with chat interface |
| `wikirag_chain.py` | Standalone LangChain LCEL chain implementation |
| `withUI.py` | Enhanced version with topic-specific vector stores and advanced UI |

## 🔧 Troubleshooting

- **API Token Issues**: Ensure your HuggingFace API token is valid and has the required permissions
- **Memory Errors**: Reduce chunk size or number of retrieved documents
- **Empty Vector Store**: Click "Force Recreate" to rebuild the knowledge base

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- [LangChain](https://langchain.com/) for the RAG framework
- [HuggingFace](https://huggingface.co/) for embedding and LLM models
- [ChromaDB](https://www.trychroma.com/) for vector storage
- [Streamlit](https://streamlit.io/) for the web interface
- [Wikipedia](https://www.wikipedia.org/) as the knowledge source

---

<p align="center">
  Built with ❤️ using LangChain, HuggingFace, and Streamlit
</p>
