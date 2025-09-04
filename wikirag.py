import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.retrievers import WikipediaRetriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_huggingface.embeddings import HuggingFaceEndpointEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Streamlit page configuration
st.set_page_config(
    page_title="RAG Question Answering System",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG-Powered Q&A System")
st.markdown("Ask questions and get answers from Wikipedia using advanced AI!")

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'embedding' not in st.session_state:
    st.session_state.embedding = None
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Topic selection for vector store
    topic = st.text_input(
        "Knowledge Base Topic", 
        value="Machine Learning",
        help="Enter a topic to build the knowledge base from Wikipedia"
    )
    
    # Advanced settings
    with st.expander("Advanced Settings"):
        chunk_size = st.slider("Chunk Size", 500, 2000, 1000)
        chunk_overlap = st.slider("Chunk Overlap", 50, 500, 200)
        k_results = st.slider("Number of Retrieved Documents", 1, 10, 4)
    
    # Initialize/Reset button
    if st.button("🔄 Initialize/Reset Knowledge Base", type="primary"):
        with st.spinner("Initializing knowledge base..."):
            try:
                # Clear existing vector store
                if os.path.exists("./chroma_db"):
                    import shutil
                    shutil.rmtree("./chroma_db")
                
                st.session_state.vector_store = None
                st.session_state.embedding = None
                st.success("Knowledge base reset successfully!")
            except Exception as e:
                st.error(f"Error resetting knowledge base: {e}")

# Helper functions
@st.cache_data
def safe_fetch_wikipedia_docs(query, _chunk_size, _chunk_overlap):
    """Fetch and split Wikipedia documents"""
    try:
        retriever = WikipediaRetriever()
        docs = retriever.invoke(query)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=_chunk_size, 
            chunk_overlap=_chunk_overlap
        )
        documents = text_splitter.split_documents(docs)
        return documents, len(docs)
    except Exception as e:
        st.error(f"Error retrieving documents: {e}")
        return [], 0

@st.cache_resource
def get_embedding_model():
    """Initialize embedding model"""
    return HuggingFaceEndpointEmbeddings(
        model="Qwen/Qwen3-Embedding-8B",
        task="feature-extraction"
    )

def create_or_load_vectorstore(embedding, query, chunk_size, chunk_overlap):
    """Create or load vector store"""
    persistence_dir = "./chroma_db"
    
    if os.path.exists(persistence_dir) and os.listdir(persistence_dir):
        st.info("Loading existing vector store...")
        return Chroma(
            persist_directory=persistence_dir,
            embedding_function=embedding
        ), 0
    else:
        st.info("Creating new vector store...")
        documents, doc_count = safe_fetch_wikipedia_docs(query, chunk_size, chunk_overlap)
        
        if not documents:
            return None, 0
        
        vector_store = Chroma.from_documents(
            documents,
            embedding,
            persist_directory=persistence_dir
        )
        return vector_store, doc_count

@st.cache_resource
def get_llm_model():
    """Initialize LLM model"""
    llm = HuggingFaceEndpoint(
        repo_id="deepseek-ai/DeepSeek-V3.1",
        task="text-generation"
    )
    return ChatHuggingFace(llm=llm)

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("💬 Chat Interface")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask your question here..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Processing your question..."):
                try:
                    # Initialize components if needed
                    if st.session_state.embedding is None:
                        st.session_state.embedding = get_embedding_model()
                    
                    if st.session_state.vector_store is None:
                        vector_store, doc_count = create_or_load_vectorstore(
                            st.session_state.embedding, 
                            topic, 
                            chunk_size, 
                            chunk_overlap
                        )
                        st.session_state.vector_store = vector_store
                        
                        if doc_count > 0:
                            st.success(f"Knowledge base created with {doc_count} documents!")
                    
                    if st.session_state.vector_store is None:
                        st.error("Failed to create vector store. Please try again.")
                        st.stop()
                    
                    # Retrieve relevant documents
                    retriever = st.session_state.vector_store.as_retriever(
                        search_type="similarity", 
                        search_kwargs={"k": k_results}
                    )
                    retrieved_docs = retriever.invoke(prompt)
                    
                    # Prepare context
                    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
                    
                    # Create prompt
                    prompt_template = PromptTemplate.from_template(
                        """
                        You are a helpful assistant.
                        Answer ONLY from the provided context.
                        If the context is insufficient, just say you don't know.

                        Context: {context}
                        Question: {question}
                        
                        Answer:
                        """
                    )
                    
                    final_prompt = prompt_template.invoke({
                        "context": context_text, 
                        "question": prompt
                    })
                    
                    # Get LLM response
                    model = get_llm_model()
                    answer = model.invoke(final_prompt)
                    
                    response = answer.content
                    st.markdown(response)
                    
                    # Store retrieved docs for sidebar display
                    st.session_state.last_retrieved_docs = retrieved_docs
                    
                    # Add assistant response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"Error processing question: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

with col2:
    st.header("📊 Information Panel")
    
    # System status
    with st.expander("🔍 System Status", expanded=True):
        if st.session_state.vector_store is not None:
            st.success("✅ Vector Store: Ready")
        else:
            st.warning("⏳ Vector Store: Not initialized")
        
        if st.session_state.embedding is not None:
            st.success("✅ Embedding Model: Ready")
        else:
            st.warning("⏳ Embedding Model: Not initialized")
    
    # Show retrieved documents
    if hasattr(st.session_state, 'last_retrieved_docs') and st.session_state.last_retrieved_docs:
        with st.expander("📄 Retrieved Context", expanded=False):
            for i, doc in enumerate(st.session_state.last_retrieved_docs):
                st.write(f"**Document {i+1}:**")
                st.write(doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content)
                st.write("---")
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Powered by LangChain, HuggingFace, and ChromaDB | Built with ❤️ using Streamlit</p>
    </div>
    """, 
    unsafe_allow_html=True
)
