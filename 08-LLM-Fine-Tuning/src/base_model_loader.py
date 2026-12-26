
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class BaseModelLoader:
    """Load and manage a pretrained causal language model."""

    def __init__(
        self,
        model_name: str = "distilgpt2",
        device: str = "auto",
        model=None,
        tokenizer=None
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        self.model_name = model_name
        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        ) if device == "auto" else device

        self.model = model
        self.tokenizer = tokenizer

        if self.tokenizer is not None:
            self._configure_tokenizer()

        if self.model is not None:
            self._configure_model()

    def _configure_tokenizer(self):
        """Ensure the tokenizer has a valid padding token."""
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                raise ValueError(
                    "Tokenizer must have a padding token or EOS token."
                )

    def _configure_model(self):
        """Configure the model and safely move it to the selected device."""

        # Check for uninitialized meta parameters when supported.
        # Lightweight test doubles may not implement named_parameters().
        named_parameters = getattr(
            self.model, "named_parameters", None
        )

        if callable(named_parameters):
            meta_parameters = [
                name
                for name, parameter in named_parameters()
                if getattr(parameter, "is_meta", False)
            ]

            if meta_parameters:
                raise RuntimeError(
                    "Model contains uninitialized meta parameters. "
                    "Reload the model with low_cpu_mem_usage=False."
                )

        # Move the model to the selected device.
        move_method = getattr(self.model, "to", None)

        if callable(move_method):
            move_method(self.device)

        if hasattr(self.model, "config") and self.tokenizer is not None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id

        evaluation_method = getattr(self.model, "eval", None)

        if callable(evaluation_method):
            evaluation_method()

    def load_tokenizer(self):
        """Load the pretrained tokenizer."""
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name
            )
            self._configure_tokenizer()

        return self.tokenizer

    def load_model(self):
        """Load the pretrained causal language model."""
        self.load_tokenizer()

        if self.model is None:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                low_cpu_mem_usage=False
            )
            self._configure_model()

        return self.model

    def load(self):
        """Load and return both model and tokenizer."""
        tokenizer = self.load_tokenizer()
        model = self.load_model()

        return {
            "model": model,
            "tokenizer": tokenizer,
            "device": self.device,
            "model_name": self.model_name
        }

    def get_model_info(self) -> dict:
        """Return basic information about the loaded model."""
        if self.model is None:
            raise RuntimeError("Model has not been loaded.")

        return {
            "model_name": self.model_name,
            "device": self.device,
            "model_type": getattr(
                self.model.config, "model_type", "unknown"
            ),
            "vocabulary_size": len(self.tokenizer),
            "parameter_count": sum(
                parameter.numel()
                for parameter in self.model.parameters()
            )
        }

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        do_sample: bool = True
    ) -> str:
        """Generate a continuation for the supplied prompt."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        if not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer.")

        if not isinstance(temperature, (int, float)) or temperature <= 0:
            raise ValueError("temperature must be greater than zero.")

        if not isinstance(do_sample, bool):
            raise ValueError("do_sample must be a boolean.")

        if self.model is None or self.tokenizer is None:
            self.load()

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id
            )

        prompt_length = inputs["input_ids"].shape[1]
        new_tokens = generated_ids[0][prompt_length:]

        return self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        )

    def unload(self):
        """Release model and tokenizer references."""
        self.model = None
        self.tokenizer = None

        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
