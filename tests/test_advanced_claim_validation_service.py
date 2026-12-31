from app.rag.advanced_claim_validation_service import (
    AdvancedClaimValidationService
)


def run_validation_experiment():

    service = AdvancedClaimValidationService()

    context = (
        "Managers are responsible for reviewing "
        "and approving leave requests."
    )

    test_answers = [

        "Managers approve leave requests.",

        (
            "Managers approve leave requests. "
            "Approval happens within 24 hours."
        ),

        "Employees approve their own leave requests."

    ]

    for index, answer in enumerate(test_answers, start=1):

        print("\n" + "=" * 70)

        print("TEST CASE:", index)

        print("GENERATED ANSWER:", answer)

        result = service.validate_answer(
            answer,
            context
        )

        print("\nVALIDATION RESULT:")

        print("Fully Supported:", result["is_fully_supported"])

        print("Total Claims:", result["total_claims"])

        print("Supported Claims:", result["supported_claims"])

        print("Unsupported Claims:", result["unsupported_claims"])

        for claim_result in result["claim_results"]:

            print("\nClaim:", claim_result["claim"])

            print("Classification:", claim_result["classification"])

            print("Confidence:", claim_result["confidence"])

            print("Supported:", claim_result["is_supported"])


if __name__ == "__main__":

    run_validation_experiment()