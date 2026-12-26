 
from pathlib import Path

from peft import LoraConfig, PeftModel, TaskType, get_peft_model


class LoRAFineTuner:
    """Apply, inspect, save, and load LoRA adapters for causal LLMs."""

    MODEL_TARGET_MODULES = {
        "gpt2": ["c_attn"],
        "distilgpt2": ["c_attn"],
        "llama": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "mistral": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "qwen2": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "gemma": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "phi": ["q_proj", "k_proj", "v_proj", "o_proj"],
    }

    def __init__(
        self,
        model,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.1,
        target_modules: list[str] | None = None,
        bias: str = "none"
    ):
        if model is None:
            raise ValueError("A pretrained model must be provided.")

        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError("rank must be a positive integer.")

        if isinstance(alpha, bool) or not isinstance(alpha, int) or alpha <= 0:
            raise ValueError("alpha must be a positive integer.")

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be between 0 (inclusive) and 1.")

        if bias not in ("none", "all", "lora_only"):
            raise ValueError(
                "bias must be 'none', 'all', or 'lora_only'."
            )

        if target_modules is not None:
            if (
                not isinstance(target_modules, list)
                or not target_modules
                or any(
                    not isinstance(item, str) or not item.strip()
                    for item in target_modules
                )
            ):
                raise ValueError(
                    "target_modules must be a non-empty list of strings."
                )

        self.base_model = model
        self.model = None
        self.rank = rank
        self.alpha = alpha
        self.dropout = float(dropout)
        self.bias = bias

        # Always create a new list to avoid external mutation.
        self.target_modules = (
            target_modules.copy()
            if target_modules is not None
            else self._infer_target_modules()
        )

    def _infer_target_modules(self) -> list[str]:
        """Infer common LoRA target modules from model architecture."""
        model_type = getattr(
            getattr(self.base_model, "config", None),
            "model_type",
            ""
        )

        if model_type in self.MODEL_TARGET_MODULES:
            return self.MODEL_TARGET_MODULES[model_type].copy()

        module_names = {
            name.rsplit(".", 1)[-1]
            for name, _ in self.base_model.named_modules()
            if "." in name
        }

        candidates = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "query",
            "value",
            "key",
            "c_attn"
        ]

        detected = [
            name for name in candidates
            if name in module_names
        ]

        if not detected:
            raise ValueError(
                "Could not infer LoRA target modules for this model. "
                "Provide target_modules explicitly."
            )

        return detected

    def apply_lora(self):
        """Attach LoRA adapters to the pretrained model."""
        if self.model is not None:
            return self.model

        config = LoraConfig(
            r=self.rank,
            lora_alpha=self.alpha,
            lora_dropout=self.dropout,
            target_modules=self.target_modules.copy(),
            bias=self.bias,
            task_type=TaskType.CAUSAL_LM
        )

        self.model = get_peft_model(self.base_model, config)

        return self.model

    def get_trainable_parameters(self) -> dict:
        """Return trainable and total parameter counts."""
        if self.model is None:
            raise RuntimeError("Apply LoRA before inspecting parameters.")

        trainable = 0
        total = 0

        for parameter in self.model.parameters():
            count = parameter.numel()
            total += count

            if parameter.requires_grad:
                trainable += count

        percentage = (
            (trainable / total) * 100
            if total else 0.0
        )

        return {
            "trainable_parameters": trainable,
            "total_parameters": total,
            "trainable_percentage": percentage
        }

    def print_trainable_parameters(self):
        """Print a summary of trainable parameters."""
        if self.model is None:
            raise RuntimeError("Apply LoRA before inspecting parameters.")

        if hasattr(self.model, "print_trainable_parameters"):
            self.model.print_trainable_parameters()
        else:
            print(self.get_trainable_parameters())

    def save_adapter(self, output_dir: str):
        """Save the trained LoRA adapter."""
        if self.model is None:
            raise RuntimeError("Apply LoRA before saving the adapter.")

        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(str(path))

    @staticmethod
    def load_adapter(base_model, adapter_path: str):
        """Load a saved LoRA adapter onto a base model."""
        path = Path(adapter_path)

        if not path.exists() or not path.is_dir():
            raise FileNotFoundError(
                f"Adapter directory not found: {adapter_path}"
            )

        if not (path / "adapter_config.json").exists():
            raise FileNotFoundError(
                "adapter_config.json was not found in the adapter directory."
            )

        return PeftModel.from_pretrained(
            base_model,
            str(path)
        )
