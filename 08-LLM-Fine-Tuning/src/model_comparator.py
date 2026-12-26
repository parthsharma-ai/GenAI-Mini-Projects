
import json
from pathlib import Path


class ModelComparator:
    """Compare the evaluation performance of two language models."""

    def __init__(self, base_metrics, finetuned_metrics):
        if not isinstance(base_metrics, dict):
            raise ValueError("base_metrics must be a dictionary.")

        if not isinstance(finetuned_metrics, dict):
            raise ValueError("finetuned_metrics must be a dictionary.")

        self.base_metrics = base_metrics.copy()
        self.finetuned_metrics = finetuned_metrics.copy()

        self._validate_metrics(self.base_metrics, "base_metrics")
        self._validate_metrics(
            self.finetuned_metrics,
            "finetuned_metrics"
        )

        self.comparison = None

    @staticmethod
    def _validate_metrics(metrics, name):
        required = ["eval_loss", "perplexity"]

        for key in required:
            if key not in metrics:
                raise ValueError(
                    f"{name} must contain '{key}'."
                )

            value = metrics[key]

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
            ):
                raise ValueError(
                    f"{name} '{key}' must be numeric."
                )

            if value < 0:
                raise ValueError(
                    f"{name} '{key}' cannot be negative."
                )

    @staticmethod
    def _improvement(base, finetuned):
        if base == 0:
            return 0.0 if finetuned == 0 else None

        return round(
            ((base - finetuned) / base) * 100,
            2
        )

    @staticmethod
    def _parameter_efficiency(metrics):
        total = metrics.get("total_parameters")
        trainable = metrics.get("trainable_parameters")

        if (
            not isinstance(total, (int, float))
            or isinstance(total, bool)
            or not isinstance(trainable, (int, float))
            or isinstance(trainable, bool)
            or total <= 0
            or trainable < 0
        ):
            return None

        return round((trainable / total) * 100, 4)

    def compare(self):
        """Compare loss, perplexity and parameter efficiency."""

        base_loss = self.base_metrics["eval_loss"]
        tuned_loss = self.finetuned_metrics["eval_loss"]

        base_perplexity = self.base_metrics["perplexity"]
        tuned_perplexity = self.finetuned_metrics["perplexity"]

        loss_improvement = self._improvement(
            base_loss,
            tuned_loss
        )

        perplexity_improvement = self._improvement(
            base_perplexity,
            tuned_perplexity
        )

        if tuned_loss < base_loss:
            verdict = "Fine-tuned model performs better."
        elif tuned_loss > base_loss:
            verdict = "Base model performs better."
        else:
            verdict = "Both models have equal evaluation loss."

        self.comparison = {
            "base_model": self.base_metrics.copy(),
            "finetuned_model": self.finetuned_metrics.copy(),
            "improvements": {
                "loss_improvement_percent": loss_improvement,
                "perplexity_improvement_percent": perplexity_improvement
            },
            "parameter_efficiency": {
                "base_trainable_percent": self._parameter_efficiency(
                    self.base_metrics
                ),
                "finetuned_trainable_percent": self._parameter_efficiency(
                    self.finetuned_metrics
                )
            },
            "verdict": verdict
        }

        return self.comparison

    def get_comparison(self):
        """Return the latest comparison result."""

        if self.comparison is None:
            return None

        return self.comparison.copy()

    def save_report(self, output_path):
        """Save the comparison report as JSON."""

        if self.comparison is None:
            self.compare()

        if not isinstance(output_path, str) or not output_path.strip():
            raise ValueError("output_path must be a non-empty string.")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(self.comparison, file, indent=4)

        return str(path)
