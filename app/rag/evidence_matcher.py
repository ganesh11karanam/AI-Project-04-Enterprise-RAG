import re


class EvidenceMatcher:

    def normalize_text(self, text):

        text = text.lower()

        text = re.sub(r"[^\w\s]", " ", text)

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def match_claim(self, claim, context):

        normalized_claim = self.normalize_text(claim)

        normalized_context = self.normalize_text(context)

        if not normalized_claim:

            return {
                "claim": claim,
                "is_supported": False,
                "reason": "Claim is empty."
            }

        if normalized_claim in normalized_context:

            return {
                "claim": claim,
                "is_supported": True,
                "reason": "Exact claim found in evidence."
            }

        return {
            "claim": claim,
            "is_supported": False,
            "reason": "Exact claim not found in evidence."
        }

    def match_claims(self, claims, context):

        results = []

        for claim in claims:

            result = self.match_claim(claim, context)

            results.append(result)

        return results