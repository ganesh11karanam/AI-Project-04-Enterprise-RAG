from app.rag.claim_extractor import ClaimExtractor
from app.rag.evidence_matcher import EvidenceMatcher


class ClaimValidationService:

    def __init__(self):

        self.claim_extractor = ClaimExtractor()

        self.evidence_matcher = EvidenceMatcher()

    def validate_answer(self, answer, context):

        # Step 1: Extract individual claims
        claims = self.claim_extractor.extract_claims(answer)

        # Step 2: Handle empty answers
        if not claims:

            return {
                "is_fully_supported": False,
                "total_claims": 0,
                "supported_claims": 0,
                "unsupported_claims": 0,
                "claim_results": []
            }

        # Step 3: Match each claim against evidence
        claim_results = self.evidence_matcher.match_claims(
            claims,
            context
        )

        # Step 4: Count supported and unsupported claims
        supported_count = sum(
            1 for result in claim_results
            if result["is_supported"]
        )

        unsupported_count = len(claim_results) - supported_count

        # Step 5: Determine overall validation
        is_fully_supported = unsupported_count == 0

        return {
            "is_fully_supported": is_fully_supported,
            "total_claims": len(claim_results),
            "supported_claims": supported_count,
            "unsupported_claims": unsupported_count,
            "claim_results": claim_results
        }