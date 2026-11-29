"""Natural-language inference scores for passage/claim pairs."""

from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class NLIVerifier:
    """Run a sequence-classification MNLI model on the available device."""

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli",
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.label_indices = self._resolve_label_indices(self.model.config.id2label)

    @staticmethod
    def _resolve_label_indices(id2label: dict[int, str]) -> dict[str, int]:
        indices: dict[str, int] = {}
        for index, label in id2label.items():
            normalized = label.lower()
            for canonical in ("entailment", "neutral", "contradiction"):
                if canonical in normalized:
                    indices[canonical] = int(index)
        missing = {"entailment", "neutral", "contradiction"} - indices.keys()
        if missing:
            raise ValueError(
                "The configured NLI model must expose entailment, neutral, and "
                f"contradiction labels; missing: {', '.join(sorted(missing))}"
            )
        return indices

    @torch.inference_mode()
    def predict(self, passages: list[str], claim: str) -> list[dict[str, float]]:
        """Score each passage as the premise and the claim as the hypothesis."""
        if not passages:
            return []

        output: list[dict[str, float]] = []
        for start in range(0, len(passages), 8):
            batch = passages[start : start + 8]
            encoded = self.tokenizer(
                batch,
                [claim] * len(batch),
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            logits = self.model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1).cpu()
            for row in probabilities:
                output.append(
                    {
                        label: float(row[index])
                        for label, index in self.label_indices.items()
                    }
                )
        return output
