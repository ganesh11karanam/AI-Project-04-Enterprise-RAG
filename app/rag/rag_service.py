from app.retrieval.retrieval_service import RetrievalService
from app.llm.llm_service import LLMService
from app.rag.question_validator import QuestionValidator

from app.rag.advanced_claim_validation_service import (
    AdvancedClaimValidationService
)


class RAGService:

    def __init__(
        self,
        top_k=2,
        relevance_threshold=0.35
    ):

        self.retrieval_service = RetrievalService(
            top_k=top_k
        )

        self.llm_service = LLMService()

        self.question_validator = QuestionValidator()

        self.claim_validation_service = (
            AdvancedClaimValidationService()
        )

        self.relevance_threshold = relevance_threshold

    # --------------------------------------------------
    # Build context for LLM
    # --------------------------------------------------

    def build_context(self, retrieved_documents):

        context_parts = []

        for index, document in enumerate(
            retrieved_documents,
            start=1
        ):

            metadata = document.get("metadata", {})

            source = metadata.get("source", "Unknown")

            chunk_number = metadata.get(
                "chunk_number",
                "Unknown"
            )

            content = document.get("text", "")

            context_parts.append(
                f"""
Document {index}
Source: {source}
Chunk: {chunk_number}
Content:
{content}
"""
            )

        return "\n".join(context_parts)

    # --------------------------------------------------
    # Hybrid relevance filtering
    # --------------------------------------------------

    def filter_relevant_documents(self, retrieved_documents):

        relevant_documents = []

        for document in retrieved_documents:

            distance = document.get("distance")

            keyword_coverage = document.get(
                "keyword_coverage",
                0
            )

            bm25_score = document.get(
                "bm25_score",
                0
            )

            semantic_match = (
                distance is not None
                and distance <= self.relevance_threshold
            )

            keyword_match = (
                keyword_coverage >= 0.40
                and bm25_score > 0
            )

            if semantic_match or keyword_match:

                relevant_documents.append(document)

        return relevant_documents

    # --------------------------------------------------
    # Build source references
    # --------------------------------------------------

    def build_sources(self, relevant_documents):

        sources = []

        for document in relevant_documents:

            metadata = document.get("metadata", {})

            distance = document.get("distance")

            sources.append({

                "source": metadata.get(
                    "source",
                    "Unknown"
                ),

                "chunk": metadata.get("chunk_number"),

                "distance": (
                    round(distance, 4)
                    if distance is not None
                    else None
                ),

                "bm25_score": round(
                    document.get("bm25_score", 0),
                    4
                ),

                "keyword_coverage": document.get(
                    "keyword_coverage",
                    0
                ),

                "rerank_score": document.get(
                    "rerank_score"
                )

            })

        return sources

    # --------------------------------------------------
    # Standard abstention response
    # --------------------------------------------------

    def abstention_response(
        self,
        question,
        is_relevant=False
    ):

        return {

            "question": question,

            "answer": (
                "The available documents do not contain sufficient "
                "information to answer this question."
            ),

            "sources": [],

            "validation": {

                "is_supported": False,

                "is_relevant": is_relevant,

                "claim_validation": None

            }

        }

    # --------------------------------------------------
    # Main RAG execution
    # --------------------------------------------------

    def generate_answer(self, question):

        # Step 1: Retrieve documents using Hybrid Retrieval.

        retrieved_documents = self.retrieval_service.search(
            question
        )

        if not retrieved_documents:

            return self.abstention_response(question)

        # Step 2: Apply hybrid relevance filtering.

        relevant_documents = self.filter_relevant_documents(
            retrieved_documents
        )

        if not relevant_documents:

            return self.abstention_response(question)

        # Step 3: Build context.

        context = self.build_context(
            relevant_documents
        )

        # Step 4: Build evidence-first prompt.

        prompt = f"""
You are an enterprise document question-answering system.

Your task is to extract factual answers from the supplied documents.

STRICT ANSWERING INSTRUCTIONS:

1. Answer using ONLY the information explicitly stated in the context.

2. Identify the exact sentence or phrase that answers the question.

3. Return the shortest complete answer that addresses the question.

4. Prefer the original wording used in the documents.

5. Do not expand the answer into additional explanations.

6. Do not invent or assume any process, condition, date, duration,
   number, responsibility or business rule.

7. Do not combine unrelated statements to create a new conclusion.

8. Do not use general knowledge or information outside the context.

9. If the context does not explicitly answer the question, return exactly:
   Information not available in the provided documents.

EXAMPLES:

Context:
Employees can apply for leave through the HR portal.

Question:
How can employees apply for leave?

Answer:
Employees can apply for leave through the HR portal.

Context:
Managers are responsible for reviewing and approving leave requests.

Question:
Who approves leave requests?

Answer:
Managers

Context:
Employee salaries are processed monthly.

Question:
How frequently are salaries processed?

Answer:
Monthly

Now answer the actual question using the supplied context.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

        # Step 5: Generate answer using LLM.

        answer = self.llm_service.generate_response(
            prompt
        )

        # Step 6: Handle empty response or explicit abstention.

        if (
            not answer
            or answer.strip().lower()
            == "information not available in the provided documents."
        ):

            return self.abstention_response(
                question,
                is_relevant=True
            )

        # Step 7: Validate individual claims using NLI.

        claim_validation_result = (
            self.claim_validation_service.validate_answer(

                answer=answer,

                context=context,

                question=question,

                retrieved_documents=relevant_documents

            )
        )

        # Step 8: Validate question-answer relevance.

        relevance_result = (
            self.question_validator.validate_answer(
                question,
                answer
            )
        )

        # Step 9: Determine answer acceptance.

        is_supported = (
            claim_validation_result["is_fully_supported"]
        )

        is_relevant = (
            relevance_result["is_relevant"]
        )

        if not is_supported or not is_relevant:

            answer = (
                "The generated answer could not be sufficiently "
                "validated against the question and retrieved documents."
            )

        # Step 10: Prepare source references.

        sources = self.build_sources(
            relevant_documents
        )

        # Step 11: Return final response.

        return {

            "question": question,

            "answer": answer,

            "sources": sources,

            "validation": {

                "is_supported": is_supported,

                "is_relevant": is_relevant,

                "grounding_method": (
                    "Hybrid Retrieval with Multi-candidate "
                    "NLI claim-level validation"
                ),

                "relevance_reason": relevance_result["reason"],

                "claim_validation": claim_validation_result

            }

        }