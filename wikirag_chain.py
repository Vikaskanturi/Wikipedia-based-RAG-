from dotenv import load_dotenv
from langchain_community.retrievers import WikipediaRetriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_huggingface.embeddings import HuggingFaceEndpointEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
import os
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

retriever = WikipediaRetriever()

# Safely invoke the Wikipedia retriever


def safe_invokefetch_wikipedia_docs(query):
    try:
        retriever = WikipediaRetriever()
        docs = retriever.invoke(query)
        documents = split_documents(docs)
        return documents
    except Exception as e:
        print(f"Error retrieving documents: {e}")
        return []


# Splitting the documents into smaller chunks
def split_documents(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_documents(docs)

# print(len(documents))


def create_or_load_vectorstore(embedding, query):
    persistence_dir = "./chroma_db"
    if os.path.exists(persistence_dir) and os.listdir(persistence_dir):
        print("Loading existing vector store...")
        return Chroma(
            persist_directory="./chroma_db",
            embedding_function=embedding
        )
    else:
        print("Creating a vector store")
        documents = safe_invokefetch_wikipedia_docs(query)

        return Chroma.from_documents(
            documents,
            embedding,
            persist_directory="./chroma_db"
        )


# Initialize the embedding model
embedding = HuggingFaceEndpointEmbeddings(
    model="Qwen/Qwen3-Embedding-8B",
    task="feature-extraction"
)


# Create or load the vector store
vector_store = create_or_load_vectorstore(
    embedding, query="Machine Learning")


print(vector_store)
# Perform a similarity search
query = "What is machine learning?"


retriever = vector_store.as_retriever(
    search_type="similarity", search_kwargs={"k": 4})


prompt = PromptTemplate.from_template(
    """
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """
)


def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text



llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V3.1",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)


parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

parser = StrOutputParser()
# print(parallel_chain.invoke('what is machine learning?'))

main_chain = parallel_chain | prompt | model | parser

result = main_chain.invoke('Can you summarize the content?')

print("Final Answer:", result)