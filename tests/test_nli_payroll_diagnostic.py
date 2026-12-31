from app.rag.nli_evidence_validator import NLIEvidenceValidator


def run_diagnostic():

    validator = NLIEvidenceValidator()

    test_cases = [

        {
            "name": "Salary - Exact Evidence",
            "evidence": "Employee salaries processed monthly.",
            "claim": "Employee salaries processed monthly."
        },

        {
            "name": "Salary - Grammatical Expansion",
            "evidence": "Employee salaries processed monthly.",
            "claim": "Employee salaries are processed monthly."
        },

        {
            "name": "Salary - Alternative Wording",
            "evidence": "Employee salaries processed monthly.",
            "claim": "Employees receive their salaries every month."
        },

        {
            "name": "Salary Slips - Exact Evidence",
            "evidence": (
                "Salary slips available through employee "
                "self-service portal."
            ),
            "claim": (
                "Salary slips available through employee "
                "self-service portal."
            )
        },

        {
            "name": "Salary Slips - Grammatical Expansion",
            "evidence": (
                "Salary slips available through employee "
                "self-service portal."
            ),
            "claim": (
                "Salary slips are available through the employee "
                "self-service portal."
            )
        },

        {
            "name": "Salary Slips - Unsupported Claim",
            "evidence": (
                "Salary slips available through employee "
                "self-service portal."
            ),
            "claim": (
                "Salary slips are available through email."
            )
        }

    ]

    print("\nNLI PAYROLL DIAGNOSTIC RESULTS")

    print("=" * 75)

    for test in test_cases:

        print("\nTEST:", test["name"])

        print("EVIDENCE:", test["evidence"])

        print("CLAIM:", test["claim"])

        result = validator.validate_claim(
            test["evidence"],
            test["claim"]
        )

        print("CLASSIFICATION:", result["classification"])

        print("CONFIDENCE:", result["confidence"])

        print("PROBABILITIES:", result["probabilities"])

        print("-" * 75)


if __name__ == "__main__":

    run_diagnostic()