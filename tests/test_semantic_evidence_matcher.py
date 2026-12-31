from app.rag.semantic_evidence_matcher import SemanticEvidenceMatcher


def run_semantic_experiment():

    matcher = SemanticEvidenceMatcher()

    evidence = (
        "Managers are responsible for reviewing "
        "and approving leave requests."
    )

    claims = [
        "Managers approve leave requests.",
        "Employees receive their salaries monthly.",
        "Managers approve leave requests within 24 hours."
    ]

    print("\nSEMANTIC EVIDENCE MATCHING EXPERIMENT")
    print("=" * 70)

    for claim in claims:

        result = matcher.compare_claim_with_evidence(
            claim,
            evidence
        )

        print("\nCLAIM:", result["claim"])
        print("SIMILARITY:", result["similarity_score"])
        print("-" * 70)


if __name__ == "__main__":
    run_semantic_experiment()