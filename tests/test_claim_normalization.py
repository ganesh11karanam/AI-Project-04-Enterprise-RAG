from app.rag.advanced_claim_validation_service import (
    AdvancedClaimValidationService
)


def run_manager_nli_test():

    service = AdvancedClaimValidationService()

    evidence = (
        "Managers are responsible for reviewing and "
        "approving leave requests."
    )

    question = "Who approves leave requests?"
    answer = "Managers"

    normalized_claim = service.normalize_claim(
        question,
        answer,
        evidence
    )

    result = service.nli_validator.validate_claim(
        evidence,
        normalized_claim
    )

    print("\nQUESTION:", question)
    print("ORIGINAL ANSWER:", answer)
    print("NORMALIZED CLAIM:", normalized_claim)
    print("\nEVIDENCE:", evidence)

    print("\nNLI CLASSIFICATION:", result["classification"])
    print("CONFIDENCE:", result["confidence"])
    print("PROBABILITIES:", result["probabilities"])


if __name__ == "__main__":
    run_manager_nli_test()