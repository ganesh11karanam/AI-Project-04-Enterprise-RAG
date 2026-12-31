from app.rag.evidence_matcher import EvidenceMatcher


def test_supported_claim():

    matcher = EvidenceMatcher()

    context = (
        "Managers are responsible for reviewing "
        "and approving leave requests."
    )

    claim = (
        "Managers are responsible for reviewing "
        "and approving leave requests."
    )

    result = matcher.match_claim(claim, context)

    assert result["is_supported"] is True


def test_unsupported_claim():

    matcher = EvidenceMatcher()

    context = (
        "Managers are responsible for reviewing "
        "and approving leave requests."
    )

    claim = "Managers approve leave requests within 24 hours."

    result = matcher.match_claim(claim, context)

    assert result["is_supported"] is False


def test_multiple_claims():

    matcher = EvidenceMatcher()

    context = (
        "Managers are responsible for reviewing "
        "and approving leave requests. "
        "Employees can apply for leave through the HR portal."
    )

    claims = [
        "Managers are responsible for reviewing and approving leave requests.",
        "Employees can apply for leave through the HR portal.",
        "Leave requests are approved within 24 hours."
    ]

    results = matcher.match_claims(claims, context)

    assert len(results) == 3

    assert results[0]["is_supported"] is True

    assert results[1]["is_supported"] is True

    assert results[2]["is_supported"] is False


def test_empty_claim():

    matcher = EvidenceMatcher()

    result = matcher.match_claim("", "Some document context.")

    assert result["is_supported"] is False


if __name__ == "__main__":

    test_supported_claim()

    test_unsupported_claim()

    test_multiple_claims()

    test_empty_claim()

    print("All evidence matcher tests passed!")