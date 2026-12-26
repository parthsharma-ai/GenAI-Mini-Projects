
from pathlib import Path

from src.dataset_preprocessor import DatasetPreprocessor
from src.tokenization_pipeline import TokenizationPipeline
from src.base_model_loader import BaseModelLoader
from src.training_config import TrainingConfig
from src.lora_finetuner import LoRAFineTuner
from src.training_pipeline import FineTuningTrainer
from src.model_evaluator import ModelEvaluator
from src.model_comparator import ModelComparator
from src.model_inference import ModelInference


class FineTuningApplication:
    """Orchestrate dataset preparation, LoRA fine-tuning and inference."""

    def __init__(self):
        self.preprocessor = DatasetPreprocessor()

        self.model_loader = None
        self.tokenizer = None
        self.base_model = None
        self.finetuned_model = None

        self.training_records = None
        self.evaluation_records = None

        self.tokenized_train = None
        self.tokenized_eval = None

        self.lora_finetuner = None
        self.trainer = None
        self.inference = None

        self.base_metrics = None
        self.finetuned_metrics = None
        self.comparison = None

    @staticmethod
    def validate_dataset_file(file_path):
        """Validate that the dataset is a JSONL or CSV file."""

        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("A valid dataset file path is required.")

        path = Path(file_path)

        if path.suffix.lower() not in (".jsonl", ".csv"):
            raise ValueError("Only .jsonl and .csv files are supported.")

        if not path.exists() or not path.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        return path

    def prepare_dataset(
        self,
        file_path,
        validation_ratio=0.2,
        max_length=512,
        batch_size=16,
        model_name="distilgpt2"
    ):
        """Load, clean, split and tokenize the uploaded dataset."""

        path = self.validate_dataset_file(file_path)

        records = self.preprocessor.load_dataset(str(path))
        prepared = self.preprocessor.prepare_records(records)

        if len(prepared) < 2:
            raise ValueError(
                "At least two valid records are required for fine-tuning."
            )

        train_records, eval_records = (
            self.preprocessor.split_dataset(
                prepared,
                validation_ratio=validation_ratio
            )
        )

        tokenization = TokenizationPipeline(
            model_name=model_name,
            max_length=max_length
        )

        tokenized_train = tokenization.tokenize_dataset(
            train_records,
            batch_size=batch_size
        )

        tokenized_eval = tokenization.tokenize_dataset(
            eval_records,
            batch_size=batch_size
        )

        if not tokenized_train or not tokenized_eval:
            raise ValueError(
                "Dataset tokenization produced an empty dataset."
            )

        self.training_records = train_records
        self.evaluation_records = eval_records
        self.tokenized_train = tokenized_train
        self.tokenized_eval = tokenized_eval

        return {
            "total_records": len(prepared),
            "training_records": len(train_records),
            "evaluation_records": len(eval_records),
            "training_tokens": len(tokenized_train),
            "evaluation_tokens": len(tokenized_eval),
            "model_name": model_name
        }

    def load_base_model(self, model_name="distilgpt2", device="auto"):
        """Load the pretrained base model and tokenizer."""

        self.model_loader = BaseModelLoader(
            model_name=model_name,
            device=device
        )

        loaded = self.model_loader.load()

        self.base_model = loaded["model"]
        self.tokenizer = loaded["tokenizer"]

        return self.model_loader.get_model_info()

    def evaluate_base_model(self, batch_size=4):
        """Evaluate the original model before applying LoRA."""

        if self.base_model is None or self.tokenized_eval is None:
            raise RuntimeError(
                "Load the base model and prepare the dataset first."
            )

        evaluator = ModelEvaluator(
            model=self.base_model,
            tokenizer=self.tokenizer,
            eval_dataset=self.tokenized_eval,
            batch_size=batch_size,
            device=self.model_loader.device
        )

        self.base_metrics = evaluator.evaluate()

        return self.base_metrics

    def train(
        self,
        training_parameters=None,
        lora_parameters=None,
        output_dir="outputs/fine-tuned-model",
        evaluation_batch_size=4
    ):
        """Apply LoRA, train the model and evaluate its performance."""

        if self.base_model is None or self.tokenizer is None:
            raise RuntimeError("Load the base model before training.")

        if self.tokenized_train is None or self.tokenized_eval is None:
            raise RuntimeError("Prepare the dataset before training.")

        training_parameters = training_parameters or {}
        lora_parameters = lora_parameters or {}

        self.lora_finetuner = LoRAFineTuner(
            model=self.base_model,
            **lora_parameters
        )

        self.finetuned_model = self.lora_finetuner.apply_lora()

        training_config = TrainingConfig(
            output_dir=str(Path(output_dir) / "checkpoints"),
            **training_parameters
        )

        self.trainer = FineTuningTrainer(
            model=self.finetuned_model,
            tokenizer=self.tokenizer,
            training_config=training_config,
            train_dataset=self.tokenized_train,
            eval_dataset=self.tokenized_eval
        )

        training_result = self.trainer.train()

        self.finetuned_model = self.trainer.trainer.model

        evaluator = ModelEvaluator(
            model=self.finetuned_model,
            tokenizer=self.tokenizer,
            eval_dataset=self.tokenized_eval,
            batch_size=evaluation_batch_size,
            device=self.model_loader.device
        )

        self.finetuned_metrics = evaluator.evaluate()

        parameter_info = self.lora_finetuner.get_trainable_parameters()

        self.finetuned_metrics.update(parameter_info)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        self.lora_finetuner.save_adapter(
            str(output_path / "adapter")
        )

        self.tokenizer.save_pretrained(
            str(output_path / "adapter")
        )

        self.trainer.save_metrics(
            str(output_path / "training_metrics.json")
        )

        return {
            "training_result": getattr(
                training_result,
                "metrics",
                {}
            ),
            "evaluation_metrics": self.finetuned_metrics,
            "model_path": str(output_path / "adapter")
        }

    def compare_models(self, output_path="outputs/comparison.json"):
        """Compare base and fine-tuned model performance."""

        if self.base_metrics is None:
            raise RuntimeError("Evaluate the base model before comparison.")

        if self.finetuned_metrics is None:
            raise RuntimeError("Fine-tune and evaluate the model first.")

        base_metrics = self.base_metrics.copy()

        if self.lora_finetuner is not None:
            parameter_info = (
                self.lora_finetuner.get_trainable_parameters()
            )
            base_metrics.update({
                "total_parameters": parameter_info["total_parameters"],
                "trainable_parameters": parameter_info["total_parameters"]
            })

        comparator = ModelComparator(
            base_metrics=base_metrics,
            finetuned_metrics=self.finetuned_metrics
        )

        self.comparison = comparator.compare()
        comparator.save_report(output_path)

        return self.comparison

    def generate(
        self,
        prompt,
        max_new_tokens=100,
        temperature=0.7,
        top_p=0.9,
        top_k=50
    ):
        """Generate text with the currently fine-tuned model."""

        if self.finetuned_model is None or self.tokenizer is None:
            raise RuntimeError(
                "Fine-tune a model before generating text."
            )

        self.inference = ModelInference(
            model=self.finetuned_model,
            tokenizer=self.tokenizer,
            device=self.model_loader.device
        )

        return self.inference.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k
        )

    def load_saved_adapter(
        self,
        model_name,
        adapter_path,
        device="auto"
    ):
        """Load a saved LoRA adapter for inference."""

        self.model_loader = BaseModelLoader(
            model_name=model_name,
            device=device
        )

        loaded = self.model_loader.load()

        self.tokenizer = loaded["tokenizer"]

        self.finetuned_model = LoRAFineTuner.load_adapter(
            loaded["model"],
            adapter_path
        )

        self.inference = ModelInference(
            model=self.finetuned_model,
            tokenizer=self.tokenizer,
            device=self.model_loader.device
        )

        return self.finetuned_model

    def generate_from_saved_adapter(self, prompt, **generation_parameters):
        """Generate text using a previously loaded adapter."""

        if self.inference is None:
            raise RuntimeError(
                "Load a saved adapter before generating text."
            )

        return self.inference.generate(
            prompt,
            **generation_parameters
        )
