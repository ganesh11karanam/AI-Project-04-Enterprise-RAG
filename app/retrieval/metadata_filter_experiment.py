import chromadb
import ollama

# Step 1: Connect to persistent ChromaDB
client = chromadb.PersistentClient(
    path="./vector_store"
)

# Step 2: Create a separate metadata experiment collection
collection = client.get_or_create_collection(
    name="hr_metadata_experiment",
    metadata={"hnsw:space": "cosine"}
)

# Step 3: Define documents
documents = [
    "Employees can apply for leave through the HR portal.",
    "Salary revisions are communicated annually.",
    "Staff members must submit vacation requests online.",
    "Medical insurance is available to all eligible employees.",
    "Managers must approve employee leave requests."
]

document_ids = ["D1", "D2", "D3", "D4", "D5"]

# Step 4: Define metadata
metadatas = [
    {"department": "HR", "category": "Leave"},
    {"department": "Finance", "category": "Salary"},
    {"department": "HR", "category": "Leave"},
    {"department": "Finance", "category": "Insurance"},
    {"department": "HR", "category": "Approval"}
]

# Step 5: Generate document embeddings
document_embeddings = []

for document in documents:

    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=document
    )

    document_embeddings.append(response["embedding"])

# Step 6: Insert documents and metadata
collection.upsert(
    ids=document_ids,
    documents=documents,
    embeddings=document_embeddings,
    metadatas=metadatas
)

print("Documents inserted:", collection.count())

# Step 7: Generate query embedding
query = "How can I apply for leave?"

query_response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=query
)

query_embedding = query_response["embedding"]


# Step 8: Define reusable search function
def perform_search(title, where_filter=None):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    search_parameters = {
        "query_embeddings": [query_embedding],
        "n_results": 5
    }

    if where_filter is not None:
        search_parameters["where"] = where_filter

    results = collection.query(**search_parameters)

    for index in range(len(results["ids"][0])):

        print("\nRank:", index + 1)

        print("Document ID:", results["ids"][0][index])

        print("Content:", results["documents"][0][index])

        print("Metadata:", results["metadatas"][0][index])

        print(
            "Distance:",
            round(results["distances"][0][index], 4)
        )

        print("-" * 50)


# Step 9: Normal semantic search
perform_search(
    "NORMAL SEMANTIC SEARCH"
)

# Step 10: Department-based filtering
perform_search(
    "HR DEPARTMENT FILTER",
    {"department": "HR"}
)

# Step 11: Combined filtering
perform_search(
    "HR DEPARTMENT + LEAVE CATEGORY FILTER",
    {
        "$and": [
            {"department": "HR"},
            {"category": "Leave"}
        ]
    }
)