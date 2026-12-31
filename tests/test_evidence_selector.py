from app.rag.evidence_selector import EvidenceSelector


def run_evidence_selector_test():

    selector = EvidenceSelector()

    context = """
    Employees can apply for leave through the HR portal.

    Managers are responsible for reviewing and approving leave requests.

    Employee salaries processed monthly.

    Salary slips available through employee self-service portal.
    """

    test_claims = [

        "Employees can apply for leave through the HR portal.",

        "Managers approve leave requests.",

        "Employee salaries are processed monthly.",

        "Salary slips are available through the employee self-service portal."

    ]

    for claim in test_claims:

        result = selector.select_evidence(
            claim,
            context
        )

        print("\nCLAIM:", claim)

        print("SELECTED EVIDENCE:", result["selected_evidence"])

        print("MATCHING SCORE:", result["matching_score"])

        print("TOTAL EVIDENCE SENTENCES:", result["evidence_count"])

        print("-" * 70)


if __name__ == "__main__":

    run_evidence_selector_test()