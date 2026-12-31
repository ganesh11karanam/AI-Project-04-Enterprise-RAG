from app.retrieval.retrieval_service import RetrievalService


test_cases = [
    {
        "question": "How do employees apply for leave?",
        "relevant_sources": {
            "Employee_Leave_Policy.txt",
            "Employee_Leave_Policy.pdf"
        }
    },
    {
        "question": "Who approves leave requests?",
        "relevant_sources": {
            "Employee_Leave_Policy.txt",
            "Employee_Leave_Policy.pdf"
        }
    },
    {
        "question": "How frequently are salaries processed?",
        "relevant_sources": {
            "Employee_Payroll_Policy.docx"
        }
    },
    {
        "question": "Where can employees download salary slips?",
        "relevant_sources": {
            "Employee_Payroll_Policy.docx"
        }
    }
]


top_k_values = [1, 2, 3, 5]

print("\nTOP-K RETRIEVAL OPTIMIZATION")
print("=" * 75)

for top_k in top_k_values:

    service = RetrievalService(top_k=top_k)

    precision_scores = []
    recall_scores = []
    mrr_scores = []

    print(f"\n\nEVALUATING TOP-K = {top_k}")
    print("-" * 75)

    for test_case in test_cases:

        results = service.search(test_case["question"])

        relevant_sources = test_case["relevant_sources"]

        retrieved_sources = [
            result["metadata"]["source"]
            for result in results
        ]

        unique_retrieved = set(retrieved_sources)

        relevant_retrieved = (
            unique_retrieved & relevant_sources
        )

        precision = (
            len(relevant_retrieved) / len(unique_retrieved)
            if unique_retrieved else 0
        )

        recall = (
            len(relevant_retrieved) / len(relevant_sources)
            if relevant_sources else 0
        )

        reciprocal_rank = 0

        for rank, source in enumerate(retrieved_sources, start=1):

            if source in relevant_sources:
                reciprocal_rank = 1 / rank
                break

        precision_scores.append(precision)
        recall_scores.append(recall)
        mrr_scores.append(reciprocal_rank)

    print(
        "Mean Precision:",
        round(sum(precision_scores) / len(precision_scores), 3)
    )

    print(
        "Mean Recall:",
        round(sum(recall_scores) / len(recall_scores), 3)
    )

    print(
        "MRR:",
        round(sum(mrr_scores) / len(mrr_scores), 3)
    )

print("\nTOP-K OPTIMIZATION COMPLETED")