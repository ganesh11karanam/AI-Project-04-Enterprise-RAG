from app.rag.claim_extractor import ClaimExtractor


def test_single_claim():

    extractor = ClaimExtractor()

    answer = "Managers approve leave requests."

    claims = extractor.extract_claims(answer)

    assert len(claims) == 1
    assert claims[0] == "Managers approve leave requests."


def test_multiple_claims():

    extractor = ClaimExtractor()

    answer = (
        "Managers approve leave requests. "
        "Employees receive monthly salaries."
    )

    claims = extractor.extract_claims(answer)

    assert len(claims) == 2


def test_empty_answer():

    extractor = ClaimExtractor()

    claims = extractor.extract_claims("")

    assert claims == []


def test_multiple_sentences():

    extractor = ClaimExtractor()

    answer = (
        "Managers approve leave requests. "
        "Approval happens within 24 hours. "
        "Employees receive notifications."
    )

    claims = extractor.extract_claims(answer)

    assert len(claims) == 3


if __name__ == "__main__":

    test_single_claim()
    test_multiple_claims()
    test_empty_answer()
    test_multiple_sentences()

    print("All claim extractor tests passed!")