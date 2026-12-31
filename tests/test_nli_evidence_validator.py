from app.rag.nli_evidence_validator import NLIEvidenceValidator


def run_nli_experiment():

    validator = NLIEvidenceValidator()

    evidence = (
        "Managers are responsible for reviewing "
        "and approving leave requests."
    )

    claims = [

        "Managers approve leave requests.",

        "Managers approve leave requests within 24 hours.",

        "Employees approve their own leave requests."

    ]

    print("\nNLI EVIDENCE VALIDATION EXPERIMENT")

    print("=" * 70)

    for claim in claims:

        result = validator.validate_claim(
            evidence,
            claim
        )

        print("\nCLAIM:")
        print(result["claim"])

        print("\nCLASSIFICATION:")
        print(result["classification"])

        print("\nCONFIDENCE:")
        print(result["confidence"])

        print("\nCLASS PROBABILITIES:")
        print(result["probabilities"])

        print("-" * 70)


if __name__ == "__main__":

    run_nli_experiment()