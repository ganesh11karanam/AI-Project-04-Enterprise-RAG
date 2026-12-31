import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class NLIEvidenceValidator:

    def __init__(self):

        self.model_name = "cross-encoder/nli-deberta-v3-xsmall"

        # Use CPU for initial experimentation.
        self.device = torch.device("cpu")

        print("Loading NLI model...")

        # Load tokenizer.
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        # Load classification model.
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        )

        self.model.to(self.device)

        self.model.eval()

        # Read labels from model configuration.
        self.id2label = self.model.config.id2label

        print("NLI model loaded successfully!")

    def validate_claim(self, evidence, claim):

        # Tokenize premise and hypothesis.
        inputs = self.tokenizer(
            evidence,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # Perform model inference.
        with torch.no_grad():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )[0]

        # Identify the highest-scoring classification.
        predicted_index = torch.argmax(probabilities).item()

        predicted_label = self.id2label[predicted_index]

        # Prepare probability details.
        scores = {}

        for index, probability in enumerate(probabilities):

            label = self.id2label[index].lower()

            scores[label] = round(
                probability.item(),
                4
            )

        return {
            "claim": claim,
            "evidence": evidence,
            "classification": predicted_label.lower(),
            "confidence": round(
                probabilities[predicted_index].item(),
                4
            ),
            "probabilities": scores
        }