
import math
import time
from collections.abc import Mapping

import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorForLanguageModeling


class ModelEvaluator:
    """Evaluate a causal language model using loss and perplexity."""

    def __init__(
        self,
        model,
        tokenizer,
        eval_dataset,
        batch_size=4,
        device=None,
        data_collator=None
    ):
        if model is None:
            raise ValueError("A model must be provided.")

        if tokenizer is None:
            raise ValueError("A tokenizer must be provided.")

        if eval_dataset is None or not hasattr(eval_dataset, "__len__"):
            raise ValueError("A valid evaluation dataset must be provided.")

        if len(eval_dataset) == 0:
            raise ValueError("Evaluation dataset must not be empty.")

        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise ValueError("batch_size must be a positive integer.")

        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.model = model
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.batch_size = batch_size

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        self.data_collator = data_collator or (
            DataCollatorForLanguageModeling(
                tokenizer=tokenizer,
                mlm=False
            )
        )

        self.evaluation_metrics = None

    def evaluate(self):
        """Calculate average evaluation loss and perplexity."""

        loader = DataLoader(
            self.eval_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.data_collator
        )

        self.model.to(self.device)

        was_training = getattr(self.model, "training", False)
        self.model.eval()

        total_weighted_loss = 0.0
        total_tokens = 0
        total_samples = 0
        total_batches = 0

        start_time = time.perf_counter()

        try:
            with torch.no_grad():
                for batch in loader:

                    # Hugging Face may return a mapping-like batch
                    # rather than a plain Python dictionary.
                    if not isinstance(batch, Mapping):
                        raise ValueError(
                            "Each evaluation batch must be a mapping "
                            "containing model input tensors."
                        )

                    batch = dict(batch)

                    batch = {
                        key: value.to(self.device)
                        if isinstance(value, torch.Tensor)
                        else torch.as_tensor(value, device=self.device)
                        for key, value in batch.items()
                    }

                    if "input_ids" not in batch:
                        raise ValueError(
                            "Evaluation batch must contain input_ids."
                        )

                    if "labels" not in batch:
                        batch["labels"] = batch["input_ids"].clone()

                    labels = batch["labels"]

                    output = self.model(**batch)

                    loss = (
                        output.loss
                        if hasattr(output, "loss")
                        else output["loss"]
                    )

                    if not isinstance(loss, torch.Tensor):
                        loss = torch.tensor(
                            float(loss),
                            device=self.device
                        )

                    if not torch.isfinite(loss):
                        raise ValueError(
                            "Model returned a non-finite evaluation loss."
                        )

                    valid_tokens = int(
                        (labels != -100).sum().item()
                    )

                    if valid_tokens == 0:
                        continue

                    total_weighted_loss += (
                        loss.item() * valid_tokens
                    )

                    total_tokens += valid_tokens
                    total_samples += int(labels.shape[0])
                    total_batches += 1

        finally:
            if was_training:
                self.model.train()

        if total_tokens == 0:
            raise ValueError(
                "Evaluation produced no valid tokens."
            )

        average_loss = total_weighted_loss / total_tokens

        try:
            perplexity = math.exp(average_loss)
        except OverflowError:
            perplexity = float("inf")

        evaluation_time = time.perf_counter() - start_time

        self.evaluation_metrics = {
            "eval_loss": average_loss,
            "perplexity": perplexity,
            "num_samples": total_samples,
            "num_tokens": total_tokens,
            "num_batches": total_batches,
            "evaluation_time_seconds": round(
                evaluation_time, 4
            )
        }

        return self.evaluation_metrics

    def get_metrics(self):
        """Return the most recently calculated evaluation metrics."""

        if self.evaluation_metrics is None:
            return None

        return self.evaluation_metrics.copy()
