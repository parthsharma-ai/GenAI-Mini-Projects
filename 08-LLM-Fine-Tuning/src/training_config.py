
import json
from pathlib import Path
from transformers import TrainingArguments


class TrainingConfig:
    """Manage and validate LLM fine-tuning configurations."""

    DEFAULTS = {
        "output_dir": "outputs/checkpoints",
        "num_train_epochs": 3,
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "warmup_steps": 0,
        "logging_steps": 10,
        "save_steps": 100,
        "eval_steps": 100,
        "save_total_limit": 2,
        "max_grad_norm": 1.0,
        "fp16": False,
        "bf16": False,
        "gradient_checkpointing": False,
        "dataloader_num_workers": 0,
        "seed": 42
    }

    def __init__(self, **kwargs):
        self.config = self.DEFAULTS.copy()
        self.config.update(kwargs)
        self.validate()

    def validate(self):
        """Validate all training configuration values."""
        integer_fields = [
            "num_train_epochs",
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "logging_steps",
            "save_steps",
            "eval_steps",
            "save_total_limit"
        ]

        for field in integer_fields:
            value = self.config[field]

            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field} must be a positive integer.")

        non_negative_fields = [
            "warmup_steps",
            "dataloader_num_workers",
            "seed"
        ]

        for field in non_negative_fields:
            value = self.config[field]

            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer.")

        positive_number_fields = [
            "learning_rate",
            "max_grad_norm"
        ]

        for field in positive_number_fields:
            value = self.config[field]

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value <= 0
            ):
                raise ValueError(f"{field} must be a positive number.")

        weight_decay = self.config["weight_decay"]

        if (
            isinstance(weight_decay, bool)
            or not isinstance(weight_decay, (int, float))
            or weight_decay < 0
        ):
            raise ValueError("weight_decay must be a non-negative number.")

        output_dir = self.config["output_dir"]

        if not isinstance(output_dir, str) or not output_dir.strip():
            raise ValueError("output_dir must be a non-empty string.")

        for field in ("fp16", "bf16", "gradient_checkpointing"):
            if not isinstance(self.config[field], bool):
                raise ValueError(f"{field} must be a boolean.")

        if self.config["fp16"] and self.config["bf16"]:
            raise ValueError("fp16 and bf16 cannot both be enabled.")

        return True

    def update(self, **kwargs):
        """Update configuration values after validation."""
        updated = self.config.copy()
        updated.update(kwargs)

        previous = self.config
        self.config = updated

        try:
            self.validate()
        except (ValueError, KeyError):
            self.config = previous
            raise

        return self.config.copy()

    def get_config(self):
        """Return a copy of the current configuration."""
        return self.config.copy()

    def build_training_arguments(self):
        """Create Hugging Face TrainingArguments."""
        self.validate()

        arguments = self.config.copy()

        # Evaluation strategy is configured in Module 6 when
        # validation data and the training loop are integrated.
        arguments.pop("eval_steps", None)

        return TrainingArguments(
            **arguments,
            report_to="none",
            remove_unused_columns=False
        )

    def save(self, file_path: str):
        """Save the configuration as JSON."""
        self.validate()

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(self.config, file, indent=4)

    @classmethod
    def load(cls, file_path: str):
        """Load a configuration from a JSON file."""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {file_path}"
            )

        with path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        if not isinstance(config, dict):
            raise ValueError("Configuration file must contain a JSON object.")

        return cls(**config)
