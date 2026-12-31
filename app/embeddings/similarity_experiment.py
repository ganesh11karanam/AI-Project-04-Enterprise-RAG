import ollama
import numpy as np

# Three example business sentences
sentences = [
    "Employees can apply for leave through the HR portal.",
    "Staff members should submit vacation requests online.",
    "The company provides medical insurance to employees."
]

# Generate embeddings
embeddings = []

for sentence in sentences:

    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=sentence
    )

    embeddings.append(response["embedding"])


# Convert embeddings into NumPy arrays
vector_a = np.array(embeddings[0])
vector_b = np.array(embeddings[1])
vector_c = np.array(embeddings[2])


# Cosine similarity function
def cosine_similarity(a, b):

    dot_product = np.dot(a, b)

    magnitude_a = np.linalg.norm(a)

    magnitude_b = np.linalg.norm(b)

    similarity = dot_product / (magnitude_a * magnitude_b)

    return similarity


# Compare sentences
print("\nA vs B:", cosine_similarity(vector_a, vector_b))

print("A vs C:", cosine_similarity(vector_a, vector_c))

print("B vs C:", cosine_similarity(vector_b, vector_c))