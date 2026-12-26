
import math
import time

import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorForLanguageModeling


class PerplexityEvaluator:
    """Calculate language model loss and perplexity."""

    def __init__(
        self,
        model,
        tokenizer,
        dataset,
        batch_size=4,
        device=None
    ):
        if model is None:
            raise ValueError("A model must be provided.")

        if tokenizer is None:
            raise ValueError("A tokenizer must be provided.")

        if dataset is None or not hasattr(dataset, "__len__"):
            raise ValueError("A valid dataset must be provided.")

        if len(dataset) == 0:
            raise ValueError("Dataset must not be empty.")

        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise ValueError("Batch size must be a positive integer.")

        if batch_size <= 0:
            raise ValueError("Batch size must be a positive integer.")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        self.model = model
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.batch_size = batch_size
        self.device = torch.device(device)

        self.collator = None

        # Use Hugging Face collator only when tokenizer supports padding.
        if callable(getattr(tokenizer, "pad", None)):
            self.collator = DataCollatorForLanguageModeling(
                tokenizer=tokenizer,
                mlm=False
            )

    def _collate_batch(self, features):
        """Prepare a padded tensor batch."""

        if self.collator is not None:
            return self.collator(features)

        max_length = max(
            len(item["input_ids"])
            for item in features
        )

        pad_id = self.tokenizer.pad_token_id

        input_ids = []
        attention_masks = []

        for item in features:
            ids = list(item["input_ids"])
            mask = list(
                item.get("attention_mask", [1] * len(ids))
            )

            padding = max_length - len(ids)

            input_ids.append(ids + [pad_id] * padding)
            attention_masks.append(mask + [0] * padding)

        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_masks = torch.tensor(
            attention_masks,
            dtype=torch.long
        )

        labels = input_ids.clone()
        labels[attention_masks == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_masks,
            "labels": labels
        }

    def evaluate(self):
        """Calculate average loss and perplexity."""

        loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self._collate_batch
        )

        self.model.to(self.device)

        previous_mode = self.model.training
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0
        total_samples = 0

        start_time = time.perf_counter()

        try:
            with torch.no_grad():
                for batch in loader:
                    if not isinstance(batch, dict):
                        raise ValueError(
                            "Evaluation batch must be a dictionary."
                        )

                    batch = {
                        key: value.to(self.device)
                        for key, value in batch.items()
                    }

                    labels = batch["labels"]

                    output = self.model(**batch)
                    loss = output.loss

                    if not torch.isfinite(loss):
                        raise ValueError("Model returned invalid loss.")

                    valid_tokens = int(
                        (labels != -100).sum().item()
                    )

                    if valid_tokens == 0:
                        continue

                    total_loss += loss.item() * valid_tokens
                    total_tokens += valid_tokens
                    total_samples += labels.shape[0]

        finally:
            if previous_mode:
                self.model.train()
            else:
                self.model.eval()

        if total_tokens == 0:
            raise ValueError(
                "No valid tokens found during evaluation."
            )

        average_loss = total_loss / total_tokens

        try:
            perplexity = math.exp(average_loss)
        except OverflowError:
            perplexity = float("inf")

        elapsed_time = time.perf_counter() - start_time

        return {
            "loss": average_loss,
            "perplexity": perplexity,
            "total_tokens": total_tokens,
            "total_samples": total_samples,
            "evaluation_time_seconds": round(elapsed_time, 4)
        }

    @staticmethod
    def calculate_perplexity(loss):
        if (
            not isinstance(loss, (int, float))
            or isinstance(loss, bool)
            or not math.isfinite(loss)
            or loss < 0
        ):
            raise ValueError("Loss must be a finite non-negative number.")

        try:
            return math.exp(loss)
        except OverflowError:
            return float("inf")
