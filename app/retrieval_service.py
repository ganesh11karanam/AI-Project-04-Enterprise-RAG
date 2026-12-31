import chromadb

from app.embeddings.embedding_service import EmbeddingService


class RetrievalService:

    def __init__(self, top_k=3):

        self.embedding_service = EmbeddingService()
        self.top_k = top_k

        self.client = chromadb.PersistentClient(
            path="./vector_store"
        )

        self.collection = self.client.get_collection(
            name="enterprise_documents"
        )

    def search(self, question):

        # Step 1: Generate query embedding
        query_embedding = (
            self.embedding_service.generate_embedding(question)
        )

        # Step 2: Search ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=self.top_k
        )

        # Step 3: Prepare retrieval results
        retrieved_documents = []

        for index in range(len(results["ids"][0])):

            retrieved_documents.append({
                "id": results["ids"][0][index],
                "text": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "distance": results["distances"][0][index]
            })

        return retrieved_documents