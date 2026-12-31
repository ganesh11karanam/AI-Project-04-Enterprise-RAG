
import re


class AnswerValidator:

    def normalize_text(self, text):

        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def validate_answer(self, answer, context):

        normalized_answer = self.normalize_text(answer)
        normalized_context = self.normalize_text(context)

        # Step 1: Check for empty answers
        if not normalized_answer:
            return {
                "is_supported": False,
                "reason": "Generated answer is empty."
            }

        # Step 2: Check whether the answer exists
        # directly in the retrieved context
        if normalized_answer in normalized_context:

            return {
                "is_supported": True,
                "reason": "Answer is directly supported by retrieved context."
            }

        # Step 3: Answer not found
        return {
            "is_supported": False,
            "reason": "Answer could not be directly verified against retrieved context."
        }
