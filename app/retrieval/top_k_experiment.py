import ollama
import numpy as np

# Step 1: User question
query = "How can I apply for leave?"

# Step 2: Sample HR documents
documents = {
    "D1": "Employees can apply for leave through the HR portal.",
    "D2": "Salary revisions are communicated annually.",
    "D3": "Staff members must submit vacation requests online.",
    "D4": "Medical insurance is available to all eligible employees.",
    "D5": "Managers must approve employee leave requests."
}

# Step 3: Generate embedding for user question
query_response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=query
)

query_vector = np.array(query_response["embedding"])

# Step 4: Cosine similarity function
def cosine_similarity(a, b):

    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

# Step 5: Generate document embeddings and calculate scores
results = []

for doc_id, content in documents.items():

    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=content
    )

    document_vector = np.array(response["embedding"])

    score = cosine_similarity(query_vector, document_vector)

    results.append({
        "id": doc_id,
        "content": content,
        "score": score
    })

# Step 6: Rank documents by similarity
ranked_results = sorted(
    results,
    key=lambda item: item["score"],
    reverse=True
)

# Step 7: Retrieve Top 3
top_k = 3

print("\nUSER QUESTION:", query)
print("\nTOP 3 RETRIEVED DOCUMENTS\n")

for rank, result in enumerate(ranked_results[:top_k], start=1):

    print(f"Rank: {rank}")
    print(f"Document ID: {result['id']}")
    print(f"Content: {result['content']}")
    print(f"Similarity Score: {result['score']:.4f}")
    print("-" * 60)