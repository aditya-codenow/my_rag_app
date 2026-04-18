from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings

# Use a local embedding model
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Use a local LLM via Ollama (run: ollama pull llama3 first)
Settings.llm = Ollama(model="gemma:2b", request_timeout=300.0)



import chromadb
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext

# 1. Reconnect to the existing ChromaDB
print("Reconnect to the existing ChromaDB")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = chroma_client.get_or_create_collection("my_knowledge_base")

# 2. Load the index from ChromaDB (no re-indexing needed)
print("Load the index from ChromaDB")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_vector_store(
    vector_store,
    storage_context=storage_context
)

# 3. Create a query engine
print("Create a query engine")
query_engine = index.as_query_engine(similarity_top_k=5)  # retrieve top 5 chunks

# 4. Ask a question
print("Ask a question")
#response = query_engine.query("HOW TO IMPROVE YOUR WIN RATIO BY SELLING VALUE INSTEAD OF PRICE?")
response = query_engine.query("Give list of Non-Starchy Vegetables")
print(response)

# # Use retriever instead of query engine to inspect chunks
# print("Use retriever instead of query engine to inspect chunks")
# retriever = index.as_retriever(similarity_top_k=5)
# nodes = retriever.retrieve("Give list of Non-Starchy Vegetables")

# print(f"\n--- Retrieved {len(nodes)} chunks ---\n")
# for i, node in enumerate(nodes):
#     print(f"Chunk {i+1} | Score: {node.score:.3f}")
#     print(f"File: {node.metadata.get('file_name', 'unknown')}")
#     print(f"Text: {node.text[:300]}")
#     print("-" * 50)