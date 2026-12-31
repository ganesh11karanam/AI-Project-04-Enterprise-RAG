import chromadb
import ollama

# Sample HR documents
documents = [
    "Employees can apply for leave through the HR portal.",
    "Salary revisions are communicated annually.",
    "Staff members must submit vacation requests online.",
    "Medical insurance is available to all eligible employees.",
    "Managers must approve employee leave requests."
]

document_ids = ["D1", "D2", "D3", "D4", "D5"]

query = "How can I apply for leave?"

# Generate document embeddings
document_embeddings = []

for document in documents:
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=document
    )

    document_embeddings.append(response["embedding"])

# Generate query embedding
query_response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=query
)

query_embedding = query_response["embedding"]

# Create three collections with different metrics
client = chromadb.PersistentClient(
    path="./vector_store"
)

metrics = ["l2", "cosine", "ip"]

for metric in metrics:

    collection_name = f"hr_{metric}_experiment"

    # Create collection with selected distance metric
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": metric}
    )

    # Insert documents
    collection.upsert(
        ids=document_ids,
        documents=documents,
        embeddings=document_embeddings
    )

    # Perform semantic search
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    print("\n" + "=" * 60)
    print("DISTANCE METRIC:", metric.upper())
    print("=" * 60)

    for index in range(len(results["ids"][0])):

        print("Rank:", index + 1)

        print("Document:", results["ids"][0][index])

        print("Content:", results["documents"][0][index])

        print(
            "Distance:",
            round(results["distances"][0][index], 4)
        )

        print("-" * 50)