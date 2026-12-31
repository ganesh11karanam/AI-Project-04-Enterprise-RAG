import ollama


class EmbeddingService:

    def __init__(self, model="nomic-embed-text"):

        self.model = model

    def generate_embedding(self, text):

        response = ollama.embeddings(
            model=self.model,
            prompt=text
        )

        return response["embedding"]

    def generate_embeddings(self, texts):

        embeddings = []

        for text in texts:

            embedding = self.generate_embedding(text)

            embeddings.append(embedding)

        return embeddings