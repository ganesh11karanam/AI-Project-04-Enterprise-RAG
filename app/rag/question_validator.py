
class QuestionValidator:

    def validate_answer(self, question, answer):

        question = question.lower().strip()
        answer = answer.lower().strip()

        if not answer:
            return {
                "is_relevant": False,
                "reason": "Answer is empty."
            }

        # Identify question intent
        if question.startswith("who"):

            if any(word in answer for word in [
                "manager",
                "managers",
                "employee",
                "employees",
                "finance",
                "team"
            ]):
                return {
                    "is_relevant": True,
                    "reason": "Answer appears to identify a person or role."
                }

            return {
                "is_relevant": False,
                "reason": "Question asks for a person or role."
            }

        if question.startswith("where"):

            if any(word in answer for word in [
                "portal",
                "system",
                "website",
                "application"
            ]):
                return {
                    "is_relevant": True,
                    "reason": "Answer appears to identify a location or system."
                }

            return {
                "is_relevant": False,
                "reason": "Question asks for a location or system."
            }

        if question.startswith("when") or question.startswith("how frequently"):

            if any(word in answer for word in [
                "daily",
                "weekly",
                "monthly",
                "annually",
                "yearly",
                "quarterly"
            ]):
                return {
                    "is_relevant": True,
                    "reason": "Answer appears to identify a frequency or time."
                }

            return {
                "is_relevant": False,
                "reason": "Question asks for a time or frequency."
            }

        return {
            "is_relevant": True,
            "reason": "No specialised question-intent rule applies."
        }
