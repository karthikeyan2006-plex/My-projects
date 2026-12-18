import chromadb
import ollama

# STEP 1: Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# STEP 2: Create a collection
collection = client.get_or_create_collection(name="my_documents")

# STEP 3: Prepare documents
documents = [
    "Ollama runs AI models locally.",
    "Python is a programming language.",
    "ChromaDB stores vector embeddings."
]

# STEP 4: Generate embeddings using Ollama
response = ollama.embed(
    model="nomic-embed-text",
    input=documents
)

embeddings = response["embeddings"]

# STEP 5: Store documents in ChromaDB
collection.upsert(
    ids=["1", "2", "3"],
    documents=documents,
    embeddings=embeddings
)

print("Documents stored successfully!")

# STEP 6: Ask a question
question = "Which tool stores vector embeddings?"

# STEP 7: Convert question into embedding
query_response = ollama.embed(
    model="nomic-embed-text",
    input=question
)

query_embedding = query_response["embeddings"][0]

# STEP 8: Search ChromaDB
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

# STEP 9: Display the result
print("\nSearch Result:")
print(results["documents"][0][0])
