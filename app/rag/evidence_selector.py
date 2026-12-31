import re


class EvidenceSelector:

    def __init__(
        self,
        minimum_matching_score=0.30,
        max_evidence_candidates=3
    ):

        self.minimum_matching_score = minimum_matching_score
        self.max_evidence_candidates = max_evidence_candidates

        self.stop_words = {
            "a", "an", "the", "is", "are", "was", "were",
            "be", "been", "being", "to", "of", "in", "on",
            "for", "and", "or", "by", "with", "from",
            "that", "this", "it", "as", "at"
        }

    def split_sentences(self, text):

        if not text or not text.strip():
            return []

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text.strip()
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def normalize_text(self, text):

        text = text.lower()

        text = re.sub(
            r"[^\w\s]",
            " ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    def extract_keywords(self, text):

        normalized_text = self.normalize_text(text)

        return {
            word
            for word in normalized_text.split()
            if word not in self.stop_words
        }

    def calculate_matching_score(self, claim, sentence):

        claim_words = self.extract_keywords(claim)

        sentence_words = self.extract_keywords(sentence)

        if not claim_words:
            return 0.0

        common_words = claim_words.intersection(sentence_words)

        return len(common_words) / len(claim_words)

    def prepare_documents(self, documents):

        # Backward compatibility:
        # Allow the previous plain context-string input.

        if isinstance(documents, str):

            return [
                {
                    "text": documents,
                    "metadata": {
                        "source": "Unknown",
                        "chunk_number": None
                    }
                }
            ]

        if not documents:
            return []

        return documents

    def select_evidence(self, claim, retrieved_documents):

        if not claim or not claim.strip():

            return {
                "selected_evidence": "",
                "evidence_count": 0,
                "evidence_candidates": []
            }

        retrieved_documents = self.prepare_documents(
            retrieved_documents
        )

        if not retrieved_documents:

            return {
                "selected_evidence": "",
                "evidence_count": 0,
                "evidence_candidates": []
            }

        scored_sentences = []

        for document in retrieved_documents:

            document_text = document.get("text", "")

            metadata = document.get("metadata", {})

            source = metadata.get("source", "Unknown")

            chunk_number = metadata.get("chunk_number")

            document_id = document.get("id")

            distance = document.get("distance")

            sentences = self.split_sentences(document_text)

            for sentence in sentences:

                score = self.calculate_matching_score(
                    claim,
                    sentence
                )

                if score < self.minimum_matching_score:
                    continue

                scored_sentences.append({

                    "sentence": sentence,

                    "source": source,

                    "chunk_number": chunk_number,

                    "document_id": document_id,

                    "distance": distance,

                    "matching_score": round(score, 4)

                })

        scored_sentences.sort(
            key=lambda item: item["matching_score"],
            reverse=True
        )

        evidence_candidates = scored_sentences[
            :self.max_evidence_candidates
        ]

        if not evidence_candidates:

            return {
                "selected_evidence": "",
                "evidence_count": 0,
                "evidence_candidates": []
            }

        best_evidence = evidence_candidates[0]

        return {

            "selected_evidence": best_evidence["sentence"],

            "evidence_count": len(evidence_candidates),

            "matching_score": best_evidence["matching_score"],

            "evidence_candidates": evidence_candidates

        }