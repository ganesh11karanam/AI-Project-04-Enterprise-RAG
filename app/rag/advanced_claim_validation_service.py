from app.rag.claim_extractor import ClaimExtractor
from app.rag.nli_evidence_validator import NLIEvidenceValidator
from app.rag.evidence_selector import EvidenceSelector


class AdvancedClaimValidationService:

    def __init__(self):

        self.claim_extractor = ClaimExtractor()

        self.nli_validator = NLIEvidenceValidator()

        self.evidence_selector = EvidenceSelector()

    def normalize_claim(self, question, claim, context):

        question_lower = question.lower()

        claim_clean = claim.strip().rstrip(".")

        # Rule 1: Normalize short frequency answers.

        if (
            "how frequently" in question_lower
            or "how often" in question_lower
        ):

            return (
                f"Employee salaries are processed "
                f"{claim_clean.lower()}."
            )

        # Rule 2: Normalize short salary slip location answers.

        if (
            "where" in question_lower
            and "salary slip" in question_lower
        ):

            return (
                f"Salary slips are available through "
                f"the {claim_clean.lower()}."
            )

        # Rule 3: Normalize short answers to leave approval questions.

        if (
            question_lower.startswith("who")
            and "approve" in question_lower
            and "leave" in question_lower
        ):

            return (
                f"{claim_clean} are responsible for reviewing "
                f"and approving leave requests."
            )

        return claim

    def validate_claim_against_evidence(
        self,
        normalized_claim,
        evidence_candidates
    ):

        nli_results = []

        for evidence in evidence_candidates:

            selected_evidence = evidence["sentence"]

            nli_result = self.nli_validator.validate_claim(
                selected_evidence,
                normalized_claim
            )

            nli_results.append({

                "evidence": evidence,

                "classification": nli_result["classification"],

                "confidence": nli_result["confidence"],

                "probabilities": nli_result["probabilities"]

            })

        if not nli_results:

            return {

                "selected_evidence": "",

                "classification": "neutral",

                "confidence": 0.0,

                "probabilities": {},

                "source": None,

                "chunk_number": None,

                "matching_score": 0.0,

                "evidence_candidates": []

            }

        # Prefer an entailment result over neutral or contradiction.

        entailment_results = [
            result
            for result in nli_results
            if result["classification"] == "entailment"
        ]

        if entailment_results:

            best_result = max(
                entailment_results,
                key=lambda item: item["confidence"]
            )

        else:

            # If no evidence entails the claim, retain the
            # highest-confidence candidate for diagnostics.

            best_result = max(
                nli_results,
                key=lambda item: item["confidence"]
            )

        best_evidence = best_result["evidence"]

        return {

            "selected_evidence": best_evidence["sentence"],

            "classification": best_result["classification"],

            "confidence": best_result["confidence"],

            "probabilities": best_result["probabilities"],

            "source": best_evidence["source"],

            "chunk_number": best_evidence["chunk_number"],

            "document_id": best_evidence.get("document_id"),

            "matching_score": best_evidence["matching_score"],

            "evidence_candidates": [

                {
                    "sentence": result["evidence"]["sentence"],

                    "source": result["evidence"]["source"],

                    "chunk_number": result["evidence"]["chunk_number"],

                    "matching_score": result["evidence"]["matching_score"],

                    "classification": result["classification"],

                    "confidence": result["confidence"]

                }

                for result in nli_results

            ]

        }

    def validate_answer(
        self,
        answer,
        context,
        question="",
        retrieved_documents=None
    ):

        claims = self.claim_extractor.extract_claims(answer)

        if not claims:

            return {

                "is_fully_supported": False,

                "total_claims": 0,

                "supported_claims": 0,

                "unsupported_claims": 0,

                "claim_results": []

            }

        # Backward compatibility:
        # If retrieved documents are not supplied,
        # the evidence selector can use the context string.

        evidence_documents = (
            retrieved_documents
            if retrieved_documents is not None
            else context
        )

        claim_results = []

        for claim in claims:

            normalized_claim = self.normalize_claim(
                question,
                claim,
                context
            )

            evidence_result = self.evidence_selector.select_evidence(
                normalized_claim,
                evidence_documents
            )

            evidence_candidates = evidence_result.get(
                "evidence_candidates",
                []
            )

            validation_result = self.validate_claim_against_evidence(
                normalized_claim,
                evidence_candidates
            )

            is_supported = (
                validation_result["classification"] == "entailment"
            )

            claim_results.append({

    "claim": claim,

    "original_claim": claim,

                "normalized_claim": normalized_claim,

                "selected_evidence": validation_result[
                    "selected_evidence"
                ],

                "evidence_matching_score": validation_result[
                    "matching_score"
                ],

                "source": validation_result["source"],

                "chunk_number": validation_result["chunk_number"],

                "classification": validation_result["classification"],

                "confidence": validation_result["confidence"],

                "is_supported": is_supported,

                "probabilities": validation_result["probabilities"],

                "evidence_candidates": validation_result[
                    "evidence_candidates"
                ]

            })

        supported_count = sum(
            1
            for result in claim_results
            if result["is_supported"]
        )

        unsupported_count = (
            len(claim_results) - supported_count
        )

        return {

            "is_fully_supported": unsupported_count == 0,

            "total_claims": len(claim_results),

            "supported_claims": supported_count,

            "unsupported_claims": unsupported_count,

            "claim_results": claim_results

        }