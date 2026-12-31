import numpy as np

from app.embeddings.embedding_service import EmbeddingService


class SemanticEvidenceMatcher:

    def __init__(self):

        self.embedding_service = EmbeddingService()

    def calculate_similarity(self, claim, evidence):

        # Generate embeddings for claim and evidence.
        claim_embedding = self.embedding_service.generate_embedding(
            claim
        )

        evidence_embedding = self.embedding_service.generate_embedding(
            evidence
        )

        # Convert embeddings into NumPy arrays.
        claim_vector = np.array(claim_embedding)

        evidence_vector = np.array(evidence_embedding)

        # Calculate cosine similarity.
        numerator = np.dot(claim_vector, evidence_vector)

        denominator = (
            np.linalg.norm(claim_vector)
            * np.linalg.norm(evidence_vector)
        )

        if denominator == 0:

            return 0.0

        similarity = numerator / denominator

        return float(similarity)

    def compare_claim_with_evidence(self, claim, evidence):

        similarity = self.calculate_similarity(
            claim,
            evidence
        )

        return {
            "claim": claim,
            "evidence": evidence,
            "similarity_score": round(similarity, 4)
        }