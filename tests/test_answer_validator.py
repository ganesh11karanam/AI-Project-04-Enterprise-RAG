from app.rag.answer_validator import AnswerValidator


validator = AnswerValidator()

context = """
Managers are responsible for reviewing and approving leave requests.

Salary slips are available through the employee self-service portal.

Employee salaries are processed monthly.
"""

test_cases = [

    {
        "answer": "Managers",
        "expected": True
    },

    {
        "answer": "Employee self-service portal",
        "expected": True
    },

    {
        "answer": "Managers approve leave within 24 hours",
        "expected": False
    },

    {
        "answer": "Employees receive free insurance",
        "expected": False
    },

    {
        "answer": "",
        "expected": False
    }
]


print("\nANSWER GROUNDING VALIDATION TEST")
print("=" * 70)

passed = 0
failed = 0

for index, test in enumerate(test_cases, start=1):

    result = validator.validate_answer(
        test["answer"],
        context
    )

    actual = result["is_supported"]
    expected = test["expected"]

    status = "PASS" if actual == expected else "FAIL"

    if status == "PASS":
        passed += 1
    else:
        failed += 1

    print(f"\nTest {index}: {status}")
    print("Answer:", test["answer"])
    print("Expected:", expected)
    print("Actual:", actual)
    print("Reason:", result["reason"])


print("\n" + "=" * 70)
print("VALIDATION SUMMARY")
print("=" * 70)
print("Total tests:", len(test_cases))
print("Passed:", passed)
print("Failed:", failed)