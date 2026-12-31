import chromadb
import ollama

# Step 1: Connect to existing persistent database
client = chromadb.PersistentClient(
    path="./vector_store"
)

# Step 2: Access existing collection
collection = client.get_collection(
    name="hr_documents"
)

# Step 3: User question
query = "How can I apply for leave?"

# Step 4: Generate query embedding
response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=query
)

query_embedding = response["embedding"]

# Step 5: Search ChromaDB
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

# Step 6: Display retrieved documents
print("\nUSER QUESTION:", query)

print("\nTOP 3 RETRIEVED DOCUMENTS\n")

for index in range(len(results["ids"][0])):

    print("Rank:", index + 1)

    print("Document ID:", results["ids"][0][index])

    print("Content:", results["documents"][0][index])

    print(
        "Distance:",
        round(results["distances"][0][index], 4)
    )

    print("-" * 60)