
import re


class AnswerValidator:

    def normalize_text(self, text):

        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def validate_answer(self, answer, context):

        # Step 1: Normalize answer and context
        normalized_answer = self.normalize_text(answer)
        normalized_context = self.normalize_text(context)

        # Step 2: Debug information
        print("\n" + "=" * 70)
        print("ANSWER VALIDATOR DEBUG")
        print("=" * 70)

        print("\nNORMALIZED ANSWER:")
        print(repr(normalized_answer))

        print("\nNORMALIZED CONTEXT:")
        print(repr(normalized_context))

        # Step 3: Handle empty answers
        if not normalized_answer:

            return {
                "is_supported": False,
                "reason": "Generated answer is empty."
            }

        # Step 4: Exact text matching
        is_supported = normalized_answer in normalized_context

        print("\nEXACT TEXT MATCH:", is_supported)

        # Step 5: Return validation result
        if is_supported:

            return {
                "is_supported": True,
                "reason": "Answer is directly supported by retrieved context."
            }

        return {
            "is_supported": False,
            "reason": "Answer could not be directly verified against retrieved context."
        }
