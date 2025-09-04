import streamlit as st
import os
import shutil
from dotenv import load_dotenv
from langchain_community.retrievers import WikipediaRetriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_huggingface.embeddings import HuggingFaceEndpointEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import time
import hashlib

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG with Wikipedia & HuggingFace",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stExpander {
        background-color: #f0f2f6;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .success-box {
        padding: 1rem;
        border-radius: 10px;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# App title
st.markdown('<h1 class="main-header">🔍 RAG Application with Wikipedia & HuggingFace</h1>', unsafe_allow_html=True)
st.markdown("**Retrieval-Augmented Generation using LangChain, Wikipedia, and HuggingFace Models**")

# Sidebar for configuration
st.sidebar.header("⚙️ Configuration")
st.sidebar.markdown("---")

# Model selection
embedding_model = st.sidebar.selectbox(
    "📊 Embedding Model",
    ["sentence-transformers/all-MiniLM-L6-v2", "Qwen/Qwen3-Embedding-8B"],
    index=1
)

llm_model = st.sidebar.selectbox(
    "🤖 Language Model",
    ["deepseek-ai/DeepSeek-V3.1", "microsoft/DialoGPT-medium", "HuggingFaceH4/zephyr-7b-beta"],
    index=0
)

chunk_size = st.sidebar.slider("📝 Chunk Size", 500, 2000, 1000, 100)
chunk_overlap = st.sidebar.slider("🔄 Chunk Overlap", 50, 500, 200, 50)
num_results = st.sidebar.slider("📋 Number of Results", 2, 10, 4)

st.sidebar.markdown("---")
st.sidebar.info("💡 **Tip**: Larger chunk sizes provide more context but may be slower to process.")

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'chain_initialized' not in st.session_state:
    st.session_state.chain_initialized = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'current_topic' not in st.session_state:
    st.session_state.current_topic = ""

def get_topic_hash(topic):
    """Generate a hash for the topic to create unique directory names"""
    return hashlib.md5(topic.lower().strip().encode()).hexdigest()[:8]

def safe_fetch_wikipedia_docs(query, chunk_size, chunk_overlap):
    """Fetch and split Wikipedia documents - removed caching to allow topic changes"""
    try:
        with st.spinner(f"🔍 Fetching Wikipedia articles for: {query}..."):
            retriever = WikipediaRetriever(top_k_results=3, doc_content_chars_max=2000)
            docs = retriever.invoke(query)
            
            if not docs:
                st.warning("⚠️ No Wikipedia articles found for this topic. Try a different search term.")
                return []
            
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, 
                chunk_overlap=chunk_overlap
            )
            documents = text_splitter.split_documents(docs)
            
            st.success(f"✅ Successfully retrieved {len(documents)} document chunks from {len(docs)} articles!")
            return documents
    except Exception as e:
        st.error(f"❌ Error retrieving documents: {str(e)}")
        return []

def create_or_load_vectorstore(embedding, topic, chunk_size, chunk_overlap, force_recreate=False):
    """Create or load vector store with topic-specific directories"""
    topic_hash = get_topic_hash(topic)
    persistence_dir = f"./chroma_db_{topic_hash}"
    
    # Check if we need to recreate (topic changed or forced)
    if force_recreate and os.path.exists(persistence_dir):
        st.info("🔄 Removing old vector store for topic change...")
        shutil.rmtree(persistence_dir)
    
    # Try to load existing vector store
    if os.path.exists(persistence_dir) and os.listdir(persistence_dir):
        try:
            with st.spinner("📚 Loading existing vector store..."):
                vector_store = Chroma(
                    persist_directory=persistence_dir,
                    embedding_function=embedding
                )
                
                # Test the vector store
                test_docs = vector_store.similarity_search("test", k=1)
                if test_docs:
                    st.success(f"✅ Vector store loaded successfully for topic: {topic}")
                    return vector_store
                else:
                    st.warning("⚠️ Vector store exists but appears empty. Recreating...")
                    shutil.rmtree(persistence_dir)
        except Exception as e:
            st.warning(f"⚠️ Could not load existing vector store: {str(e)}")
            st.info("🔄 Creating a new vector store...")
            if os.path.exists(persistence_dir):
                shutil.rmtree(persistence_dir)
    
    # Create new vector store
    documents = safe_fetch_wikipedia_docs(topic, chunk_size, chunk_overlap)
    
    if documents:
        try:
            with st.spinner("🏗️ Creating vector store from documents..."):
                vector_store = Chroma.from_documents(
                    documents,
                    embedding,
                    persist_directory=persistence_dir
                )
                
                # Test the newly created vector store
                test_docs = vector_store.similarity_search(topic, k=1)
                if test_docs:
                    st.success(f"✅ Vector store created successfully for topic: {topic}")
                    st.info(f"📊 Vector store contains {len(documents)} document chunks")
                    return vector_store
                else:
                    st.error("❌ Vector store created but appears to be empty")
                    return None
        except Exception as e:
            st.error(f"❌ Error creating vector store: {str(e)}")
            return None
    else:
        st.error("❌ No documents retrieved. Cannot create vector store.")
    
    return None

def format_docs(retrieved_docs):
    """Format retrieved documents for context"""
    if not retrieved_docs:
        return "No relevant context found."
    
    context_text = "\n\n".join([
        f"Document {i+1}: {doc.page_content}" 
        for i, doc in enumerate(retrieved_docs)
    ])
    return context_text

# Main application layout
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📖 Knowledge Base Setup")
    
    # Topic input for knowledge base
    topic = st.text_input(
        "🎯 Enter a topic to build knowledge base:",
        value="Artificial Intelligence",
        help="This will fetch Wikipedia articles about your topic"
    )
    
    # Check if topic changed
    topic_changed = (topic.strip().lower() != st.session_state.current_topic.lower())
    
    if topic_changed and topic.strip():
        st.info(f"🔄 Topic changed to: **{topic}**. Click 'Initialize Knowledge Base' to update.")
    
    # Initialize button
    col_init, col_force = st.columns([2, 1])
    
    with col_init:
        initialize_clicked = st.button("🚀 Initialize Knowledge Base", type="primary", use_container_width=True)
    
    with col_force:
        force_recreate = st.button("🔄 Force Recreate", help="Force recreation even if vector store exists", use_container_width=True)
    
    if (initialize_clicked or force_recreate) and topic.strip():
        try:
            # Clear previous state if topic changed
            if topic_changed or force_recreate:
                st.session_state.chain_initialized = False
                st.session_state.vector_store = None
                if topic_changed:
                    st.session_state.chat_history = []  # Clear chat history for new topic
            
            # Initialize embedding model
            with st.spinner("🔧 Initializing embedding model..."):
                embedding = HuggingFaceEndpointEmbeddings(
                    model=embedding_model,
                    task="feature-extraction"
                )
            
            # Create vector store
            vector_store = create_or_load_vectorstore(
                embedding, topic, chunk_size, chunk_overlap, 
                force_recreate=(topic_changed or force_recreate)
            )
            
            if vector_store:
                st.session_state.vector_store = vector_store
                st.session_state.current_topic = topic.strip()
                
                # Initialize LLM and chain
                with st.spinner("🤖 Setting up language model and chain..."):
                    llm = HuggingFaceEndpoint(
                        repo_id=llm_model,
                        task="text-generation",
                        max_new_tokens=512,
                        temperature=0.7
                    )
                    model = ChatHuggingFace(llm=llm)
                    
                    # Create retriever
                    retriever = vector_store.as_retriever(
                        search_type="similarity", 
                        search_kwargs={"k": num_results}
                    )
                    
                    # Define prompt template
                    prompt = PromptTemplate.from_template(
                        """You are a helpful assistant with expertise in {topic}.
                        Answer the question based on the provided context below.
                        If the context doesn't contain enough information, say so clearly.
                        Provide detailed and informative answers when the context supports it.

                        Context:
                        {context}

                        Question: {question}
                        
                        Answer:"""
                    )
                    
                    # Create parallel chain with topic injection
                    parallel_chain = RunnableParallel({
                        'context': retriever | RunnableLambda(format_docs),
                        'question': RunnablePassthrough(),
                        'topic': RunnableLambda(lambda _: topic)
                    })
                    
                    # Create main chain
                    parser = StrOutputParser()
                    st.session_state.main_chain = parallel_chain | prompt | model | parser
                    st.session_state.retriever = retriever
                    st.session_state.chain_initialized = True
                
                st.markdown(f'<div class="success-box">🎉 <strong>System Ready!</strong> Knowledge base created for "{topic}". You can now ask questions.</div>', unsafe_allow_html=True)
            else:
                st.error("❌ Failed to create vector store. Please try again with a different topic.")
                
        except Exception as e:
            st.error(f"❌ Error initializing system: {str(e)}")
            st.error("Please check your HuggingFace API token and internet connection.")
    
    elif (initialize_clicked or force_recreate) and not topic.strip():
        st.warning("⚠️ Please enter a topic first!")

with col2:
    st.header("📊 System Status")
    
    if st.session_state.vector_store:
        st.success("✅ Vector Store: Ready")
        if st.session_state.current_topic:
            st.info(f"📖 Current Topic: {st.session_state.current_topic}")
    else:
        st.warning("⏳ Vector Store: Not initialized")
    
    if st.session_state.chain_initialized:
        st.success("✅ RAG Chain: Ready")
    else:
        st.warning("⏳ RAG Chain: Not initialized")
    
    # Display current settings
    with st.expander("🔧 Current Settings"):
        st.write(f"**Embedding Model:** {embedding_model}")
        st.write(f"**LLM Model:** {llm_model}")
        st.write(f"**Chunk Size:** {chunk_size}")
        st.write(f"**Chunk Overlap:** {chunk_overlap}")
        st.write(f"**Results per Query:** {num_results}")

# Question-Answer Interface
st.header("💬 Ask Questions")

if st.session_state.chain_initialized:
    # Chat input
    user_question = st.text_input(
        "🤔 What would you like to know?",
        placeholder=f"e.g., What is {st.session_state.current_topic}? How does it work?"
    )
    
    col_ask, col_clear = st.columns([3, 1])
    
    with col_ask:
        ask_button = st.button("📤 Ask Question", type="primary", use_container_width=True)
    
    with col_clear:
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    
    # Process question
    if ask_button and user_question:
        try:
            with st.spinner("🧠 Thinking..."):
                start_time = time.time()
                
                # Test retriever first
                relevant_docs = st.session_state.retriever.invoke(user_question)
                
                if not relevant_docs:
                    st.warning("⚠️ No relevant documents found. Try rephrasing your question.")
                else:
                    # Get answer using the chain
                    answer = st.session_state.main_chain.invoke(user_question)
                    
                    end_time = time.time()
                    processing_time = round(end_time - start_time, 2)
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        'question': user_question,
                        'answer': answer,
                        'docs': relevant_docs,
                        'time': processing_time
                    })
            
        except Exception as e:
            st.error(f"❌ Error processing question: {str(e)}")
    
    # Display chat history
    if st.session_state.chat_history:
        st.header("💭 Chat History")
        
        for i, chat in enumerate(reversed(st.session_state.chat_history)):
            with st.expander(f"Q{len(st.session_state.chat_history)-i}: {chat['question'][:50]}...", expanded=(i==0)):
                st.markdown(f"**❓ Question:** {chat['question']}")
                st.markdown(f"**🤖 Answer:** {chat['answer']}")
                st.caption(f"⏱️ Processing time: {chat['time']}s | Documents found: {len(chat['docs'])}")
                
                # Show source documents
                with st.expander("📚 Source Documents"):
                    for j, doc in enumerate(chat['docs']):
                        st.markdown(f"**Source {j+1}:**")
                        st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
                        if hasattr(doc, 'metadata') and doc.metadata:
                            st.caption(f"Metadata: {doc.metadata}")
                        st.markdown("---")

else:
    st.info("🔄 Please initialize the knowledge base first to start asking questions.")
    if topic.strip() and topic.strip().lower() != st.session_state.current_topic.lower():
        st.warning(f"⚠️ Topic has changed to '{topic}'. Please initialize the knowledge base.")

# Footer
st.markdown("---")
st.markdown(
    "🔗 **Powered by**: LangChain • HuggingFace • Wikipedia • Chroma DB • Streamlit"
)
