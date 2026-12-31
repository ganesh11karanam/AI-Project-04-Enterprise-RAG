from app.embeddings.embedding_service import EmbeddingService

service = EmbeddingService()

sample_texts = [
    "Employees can apply for leave through the HR portal.",
    "Managers must approve employee leave requests.",
    "Employees can check their leave balance online."
]

embeddings = service.generate_embeddings(sample_texts)

print("\nEMBEDDING TEST RESULTS")

print("Total Texts:", len(sample_texts))

print("Total Embeddings:", len(embeddings))

for index, embedding in enumerate(embeddings, start=1):

    print("\nDocument:", index)

    print("Vector Dimensions:", len(embedding))

    print("First 5 Values:", embedding[:5])

assert len(embeddings) == 3

assert all(len(vector) == 768 for vector in embeddings)

print("\nEMBEDDING VALIDATION: PASSED")