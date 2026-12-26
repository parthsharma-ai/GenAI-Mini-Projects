
import inspect
import json
from pathlib import Path

from transformers import (
    Trainer,
    DataCollatorForLanguageModeling
)


class FineTuningTrainer:
    """Train and evaluate a causal language model with Hugging Face Trainer."""

    def __init__(
        self,
        model,
        tokenizer,
        training_config,
        train_dataset,
        eval_dataset=None,
        trainer_class=None,
        data_collator=None
    ):
        if model is None:
            raise ValueError("A model must be provided.")

        if tokenizer is None:
            raise ValueError("A tokenizer must be provided.")

        if training_config is None:
            raise ValueError("A training configuration must be provided.")

        if not isinstance(train_dataset, (list, tuple)) and not hasattr(
            train_dataset, "__len__"
        ):
            raise ValueError("train_dataset must be a dataset or sequence.")

        if len(train_dataset) == 0:
            raise ValueError("train_dataset must not be empty.")

        if eval_dataset is not None:
            if not hasattr(eval_dataset, "__len__") or len(eval_dataset) == 0:
                raise ValueError(
                    "An evaluation dataset must be a non-empty dataset."
                )

        self.model = model
        self.tokenizer = tokenizer
        self.training_config = training_config
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset

        self.trainer_class = trainer_class or Trainer

        self.data_collator = data_collator or (
            DataCollatorForLanguageModeling(
                tokenizer=tokenizer,
                mlm=False
            )
        )

        self.trainer = None
        self.training_result = None
        self.evaluation_metrics = None

    def build_trainer(self):
        """Create a Trainer compatible with the installed Transformers API."""

        if self.trainer is not None:
            return self.trainer

        training_arguments = (
            self.training_config.build_training_arguments()
        )

        trainer_parameters = {
            "model": self.model,
            "args": training_arguments,
            "train_dataset": self.train_dataset,
            "eval_dataset": self.eval_dataset,
            "data_collator": self.data_collator
        }

        # Support both older and newer Transformers Trainer APIs.
        try:
            signature = inspect.signature(self.trainer_class.__init__)
            parameters = signature.parameters
        except (TypeError, ValueError, AttributeError):
            parameters = {}

        if "processing_class" in parameters:
            trainer_parameters["processing_class"] = self.tokenizer

        elif "tokenizer" in parameters:
            trainer_parameters["tokenizer"] = self.tokenizer

        elif any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        ):
            trainer_parameters["processing_class"] = self.tokenizer

        else:
            raise RuntimeError(
                "The installed Trainer API does not expose a supported "
                "tokenizer or processing_class argument."
            )

        self.trainer = self.trainer_class(**trainer_parameters)

        return self.trainer

    def train(self):
        trainer = self.build_trainer()
        self.training_result = trainer.train()
        return self.training_result

    def evaluate(self):
        if self.eval_dataset is None:
            raise ValueError(
                "An evaluation dataset must be provided before evaluation."
            )

        trainer = self.build_trainer()
        self.evaluation_metrics = trainer.evaluate()
        return self.evaluation_metrics

    def save_model(self, output_dir: str):
        if self.trainer is None:
            raise RuntimeError(
                "Build or run the trainer before saving the model."
            )

        if not isinstance(output_dir, str) or not output_dir.strip():
            raise ValueError("output_dir must be a non-empty string.")

        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        self.trainer.save_model(str(path))
        self.tokenizer.save_pretrained(str(path))

        return str(path)

    def save_metrics(self, output_path: str):
        if not isinstance(output_path, str) or not output_path.strip():
            raise ValueError("output_path must be a non-empty string.")

        metrics = {
            "training": self._convert_metrics(
                getattr(self.training_result, "metrics", None)
            ),
            "evaluation": self._convert_metrics(
                self.evaluation_metrics
            )
        }

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=4)

        return str(path)

    @staticmethod
    def _convert_metrics(metrics):
        if metrics is None:
            return None

        converted = {}

        for key, value in metrics.items():
            if hasattr(value, "item"):
                value = value.item()

            if isinstance(value, (str, int, float, bool)) or value is None:
                converted[key] = value
            else:
                converted[key] = str(value)

        return converted

    def get_training_metrics(self):
        return {
            "training": self._convert_metrics(
                getattr(self.training_result, "metrics", None)
            ),
            "evaluation": self._convert_metrics(
                self.evaluation_metrics
            )
        }
