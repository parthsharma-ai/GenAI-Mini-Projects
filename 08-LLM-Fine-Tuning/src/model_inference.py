
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class ModelInference:
    """Save, load and run inference with a fine-tuned causal language model."""

    def __init__(
        self,
        model=None,
        tokenizer=None,
        device=None
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.model = None
        self.tokenizer = None

        if model is not None:
            self.model = model.to(self.device)

        if tokenizer is not None:
            self.tokenizer = tokenizer

    def save_model(self, output_dir):
        if self.model is None:
            raise RuntimeError("No model is available to save.")

        if self.tokenizer is None:
            raise RuntimeError("No tokenizer is available to save.")

        if not isinstance(output_dir, str) or not output_dir.strip():
            raise ValueError("output_dir must be a non-empty string.")

        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(str(path))
        self.tokenizer.save_pretrained(str(path))

        return str(path)

    def load_model(self, model_dir):
        if not isinstance(model_dir, str) or not model_dir.strip():
            raise ValueError("model_dir must be a non-empty string.")

        path = Path(model_dir)

        if not path.exists() or not path.is_dir():
            raise FileNotFoundError(
                f"Model directory does not exist: {model_dir}"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(path))

        self.model = AutoModelForCausalLM.from_pretrained(
            str(path)
        ).to(self.device)

        self.model.eval()

        return self.model

    def generate(
        self,
        prompt,
        max_new_tokens=100,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        do_sample=True,
        repetition_penalty=1.1
    ):
        if self.model is None or self.tokenizer is None:
            raise RuntimeError(
                "Load or provide a model and tokenizer before generation."
            )

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        if not isinstance(max_new_tokens, int) or isinstance(
            max_new_tokens, bool
        ) or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer.")

        if temperature <= 0:
            raise ValueError("temperature must be greater than zero.")

        if not 0 < top_p <= 1:
            raise ValueError("top_p must be between 0 and 1.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer.")

        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be greater than zero.")

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        self.model.eval()

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id
            )

        return self.tokenizer.decode(
            output[0],
            skip_special_tokens=True
        )

    @staticmethod
    def save_generation_config(config, output_path):
        if not isinstance(config, dict):
            raise ValueError("config must be a dictionary.")

        if not isinstance(output_path, str) or not output_path.strip():
            raise ValueError("output_path must be a non-empty string.")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(config, file, indent=4)

        return str(path)

    @staticmethod
    def load_generation_config(config_path):
        if not isinstance(config_path, str) or not config_path.strip():
            raise ValueError("config_path must be a non-empty string.")

        path = Path(config_path)

        if not path.exists() or not path.is_file():
            raise FileNotFoundError(
                f"Configuration file does not exist: {config_path}"
            )

        with path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        if not isinstance(config, dict):
            raise ValueError("Generation configuration must be a JSON object.")

        return config

    def get_model_info(self):
        if self.model is None:
            raise RuntimeError("No model is currently loaded.")

        total_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )

        return {
            "device": str(self.device),
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "model_class": self.model.__class__.__name__
        }
