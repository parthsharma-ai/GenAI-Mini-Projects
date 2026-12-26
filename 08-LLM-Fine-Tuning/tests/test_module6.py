
import json
import pytest

from types import SimpleNamespace

from src.training_pipeline import FineTuningTrainer


class FakeTrainingConfig:
    def build_training_arguments(self):
        return {"learning_rate": 0.001}


class FakeTokenizer:
    def save_pretrained(self, path):
        self.saved_path = path


class FakeTrainer:
    def __init__(
        self,
        model,
        args,
        train_dataset,
        eval_dataset,
        tokenizer,
        data_collator
    ):
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.data_collator = data_collator
        self.train_called = False
        self.evaluate_called = False
        self.saved_path = None

    def train(self):
        self.train_called = True

        return SimpleNamespace(
            metrics={
                "train_loss": 0.25,
                "train_runtime": 10.5
            }
        )

    def evaluate(self):
        self.evaluate_called = True

        return {
            "eval_loss": 0.30,
            "eval_runtime": 2.5
        }

    def save_model(self, path):
        self.saved_path = path


@pytest.fixture
def components():
    return {
        "model": object(),
        "tokenizer": FakeTokenizer(),
        "training_config": FakeTrainingConfig(),
        "train_dataset": [
            {"input_ids": [1, 2], "attention_mask": [1, 1]},
            {"input_ids": [3, 4], "attention_mask": [1, 1]}
        ],
        "eval_dataset": [
            {"input_ids": [5, 6], "attention_mask": [1, 1]}
        ],
        "trainer_class": FakeTrainer,
        "data_collator": object()
    }


@pytest.fixture
def pipeline(components):
    return FineTuningTrainer(**components)


def test_initialization(pipeline):
    assert pipeline.model is not None
    assert pipeline.tokenizer is not None
    assert len(pipeline.train_dataset) == 2
    assert pipeline.trainer is None


def test_missing_model(components):
    components["model"] = None

    with pytest.raises(ValueError, match="model"):
        FineTuningTrainer(**components)


def test_missing_tokenizer(components):
    components["tokenizer"] = None

    with pytest.raises(ValueError, match="tokenizer"):
        FineTuningTrainer(**components)


def test_missing_training_config(components):
    components["training_config"] = None

    with pytest.raises(ValueError, match="configuration"):
        FineTuningTrainer(**components)


def test_empty_training_dataset(components):
    components["train_dataset"] = []

    with pytest.raises(ValueError, match="must not be empty"):
        FineTuningTrainer(**components)


def test_invalid_training_dataset(components):
    components["train_dataset"] = None

    with pytest.raises(ValueError, match="dataset"):
        FineTuningTrainer(**components)


def test_empty_evaluation_dataset(components):
    components["eval_dataset"] = []

    with pytest.raises(ValueError, match="evaluation dataset"):
        FineTuningTrainer(**components)


def test_build_trainer(pipeline):
    trainer = pipeline.build_trainer()

    assert isinstance(trainer, FakeTrainer)
    assert trainer.model is pipeline.model
    assert trainer.train_dataset == pipeline.train_dataset
    assert trainer.eval_dataset == pipeline.eval_dataset


def test_build_trainer_reuses_instance(pipeline):
    first = pipeline.build_trainer()
    second = pipeline.build_trainer()

    assert first is second


def test_training_arguments_are_passed(pipeline):
    trainer = pipeline.build_trainer()

    assert trainer.args == {"learning_rate": 0.001}


def test_data_collator_is_passed(pipeline):
    trainer = pipeline.build_trainer()

    assert trainer.data_collator is pipeline.data_collator


def test_train(pipeline):
    result = pipeline.train()

    assert pipeline.trainer.train_called is True
    assert result.metrics["train_loss"] == 0.25


def test_train_stores_result(pipeline):
    pipeline.train()

    assert pipeline.training_result is not None


def test_evaluate(pipeline):
    result = pipeline.evaluate()

    assert pipeline.trainer.evaluate_called is True
    assert result["eval_loss"] == 0.30


def test_evaluate_without_dataset(components):
    components["eval_dataset"] = None
    pipeline = FineTuningTrainer(**components)

    with pytest.raises(ValueError, match="evaluation dataset"):
        pipeline.evaluate()


def test_evaluate_builds_trainer(pipeline):
    pipeline.evaluate()

    assert pipeline.trainer is not None


def test_save_model_before_building_trainer(pipeline, tmp_path):
    with pytest.raises(RuntimeError):
        pipeline.save_model(str(tmp_path / "model"))


def test_save_model(pipeline, tmp_path):
    pipeline.build_trainer()

    output_path = tmp_path / "saved_model"
    result = pipeline.save_model(str(output_path))

    assert output_path.exists()
    assert pipeline.trainer.saved_path == str(output_path)
    assert pipeline.tokenizer.saved_path == str(output_path)
    assert result == str(output_path)


def test_save_model_invalid_path(pipeline):
    pipeline.build_trainer()

    with pytest.raises(ValueError):
        pipeline.save_model(" ")


def test_convert_metrics():
    metrics = {
        "loss": 0.25,
        "steps": 10,
        "name": "training"
    }

    result = FineTuningTrainer._convert_metrics(metrics)

    assert result == metrics


def test_convert_metrics_none():
    assert FineTuningTrainer._convert_metrics(None) is None


def test_get_training_metrics_initially(pipeline):
    result = pipeline.get_training_metrics()

    assert result == {
        "training": None,
        "evaluation": None
    }


def test_get_training_metrics_after_training(pipeline):
    pipeline.train()
    result = pipeline.get_training_metrics()

    assert result["training"]["train_loss"] == 0.25


def test_get_training_metrics_after_evaluation(pipeline):
    pipeline.train()
    pipeline.evaluate()

    result = pipeline.get_training_metrics()

    assert result["training"]["train_loss"] == 0.25
    assert result["evaluation"]["eval_loss"] == 0.30


def test_save_metrics(pipeline, tmp_path):
    pipeline.train()
    pipeline.evaluate()

    output_path = tmp_path / "metrics" / "results.json"
    result = pipeline.save_metrics(str(output_path))

    assert output_path.exists()
    assert result == str(output_path)

    saved = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved["training"]["train_loss"] == 0.25
    assert saved["evaluation"]["eval_loss"] == 0.30


def test_save_metrics_before_training(pipeline, tmp_path):
    output_path = tmp_path / "metrics.json"

    pipeline.save_metrics(str(output_path))

    saved = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved["training"] is None
    assert saved["evaluation"] is None


def test_save_metrics_invalid_path(pipeline):
    with pytest.raises(ValueError):
        pipeline.save_metrics(" ")


def test_save_metrics_creates_parent_directory(pipeline, tmp_path):
    output_path = tmp_path / "nested" / "folder" / "metrics.json"

    pipeline.save_metrics(str(output_path))

    assert output_path.exists()
