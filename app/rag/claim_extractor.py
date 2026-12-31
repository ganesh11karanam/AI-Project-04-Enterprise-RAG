import re


class ClaimExtractor:

    def extract_claims(self, answer):

        if not answer or not answer.strip():
            return []

        # Split answer into individual sentences.
        sentences = re.split(r"(?<=[.!?])\s+", answer.strip())

        # Remove empty sentences.
        claims = [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

        return claims