from app.rag.claim_validation_service import ClaimValidationService


def test_all_claims_supported():

    service = ClaimValidationService()

    context = (
        "Managers are responsible for reviewing and approving leave requests."
    )

    answer = (
        "Managers are responsible for reviewing and approving leave requests."
    )

    result = service.validate_answer(answer, context)

    assert result["is_fully_supported"] is True
    assert result["supported_claims"] == 1
    assert result["unsupported_claims"] == 0


def test_unsupported_claim():

    service = ClaimValidationService()

    context = (
        "Managers are responsible for reviewing and approving leave requests."
    )

    answer = (
        "Managers are responsible for reviewing and approving leave requests. "
        "Approval happens within 24 hours."
    )

    result = service.validate_answer(answer, context)

    assert result["is_fully_supported"] is False
    assert result["supported_claims"] == 1
    assert result["unsupported_claims"] == 1


def test_empty_answer():

    service = ClaimValidationService()

    result = service.validate_answer(
        "",
        "Some document context."
    )

    assert result["is_fully_supported"] is False
    assert result["total_claims"] == 0


if __name__ == "__main__":

    test_all_claims_supported()

    test_unsupported_claim()

    test_empty_answer()

    print("All claim validation service tests passed!")