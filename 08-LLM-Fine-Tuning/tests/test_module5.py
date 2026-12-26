
import json

import pytest
import torch
import torch.nn as nn

from types import SimpleNamespace

import src.lora_finetuner as lora_module
from src.lora_finetuner import LoRAFineTuner


class FakeBaseModel(nn.Module):
    def __init__(self, model_type="distilgpt2"):
        super().__init__()

        self.config = SimpleNamespace(model_type=model_type)

        self.transformer = nn.Module()
        self.transformer.attention = nn.Module()
        self.transformer.attention.c_attn = nn.Linear(4, 4)
        self.transformer.attention.c_proj = nn.Linear(4, 4)


class FakePeftModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.base_layer = nn.Parameter(
            torch.ones(4),
            requires_grad=False
        )

        self.lora_layer = nn.Parameter(
            torch.ones(2),
            requires_grad=True
        )

        self.saved_path = None

    def save_pretrained(self, path):
        self.saved_path = path

        with open(
            f"{path}/adapter_config.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump({"r": 8}, file)


@pytest.fixture
def base_model():
    return FakeBaseModel()


@pytest.fixture
def finetuner(base_model):
    return LoRAFineTuner(base_model)


def test_initialization(finetuner):
    assert finetuner.rank == 8
    assert finetuner.alpha == 16
    assert finetuner.dropout == 0.1


def test_custom_configuration(base_model):
    finetuner = LoRAFineTuner(
        base_model,
        rank=4,
        alpha=8,
        dropout=0.05
    )

    assert finetuner.rank == 4
    assert finetuner.alpha == 8
    assert finetuner.dropout == 0.05


def test_default_target_modules(base_model):
    finetuner = LoRAFineTuner(base_model)

    assert finetuner.target_modules == ["c_attn"]


def test_custom_target_modules(base_model):
    finetuner = LoRAFineTuner(
        base_model,
        target_modules=["c_attn", "c_proj"]
    )

    assert finetuner.target_modules == ["c_attn", "c_proj"]


def test_infer_llama_targets():
    model = FakeBaseModel(model_type="llama")
    finetuner = LoRAFineTuner(model)

    assert finetuner.target_modules == [
        "q_proj", "k_proj", "v_proj", "o_proj"
    ]


def test_infer_qwen_targets():
    model = FakeBaseModel(model_type="qwen2")
    finetuner = LoRAFineTuner(model)

    assert finetuner.target_modules == [
        "q_proj", "k_proj", "v_proj", "o_proj"
    ]


def test_custom_targets_are_copied(base_model):
    targets = ["c_attn"]

    finetuner = LoRAFineTuner(
        base_model,
        target_modules=targets
    )

    targets.append("c_proj")

    assert finetuner.target_modules == ["c_attn"]


def test_missing_model():
    with pytest.raises(ValueError):
        LoRAFineTuner(None)


@pytest.mark.parametrize("rank", [0, -1, True, 1.5])
def test_invalid_rank(base_model, rank):
    with pytest.raises(ValueError):
        LoRAFineTuner(base_model, rank=rank)


@pytest.mark.parametrize("alpha", [0, -1, True, 1.5])
def test_invalid_alpha(base_model, alpha):
    with pytest.raises(ValueError):
        LoRAFineTuner(base_model, alpha=alpha)


@pytest.mark.parametrize("dropout", [-0.1, 1, 1.5, True])
def test_invalid_dropout(base_model, dropout):
    with pytest.raises(ValueError):
        LoRAFineTuner(base_model, dropout=dropout)


@pytest.mark.parametrize("bias", ["invalid", "yes", ""])
def test_invalid_bias(base_model, bias):
    with pytest.raises(ValueError):
        LoRAFineTuner(base_model, bias=bias)


@pytest.mark.parametrize(
    "targets",
    [[], "c_attn", [""], [1], None]
)
def test_invalid_target_modules(base_model, targets):
    if targets is None:
        finetuner = LoRAFineTuner(base_model, target_modules=None)
        assert finetuner.target_modules == ["c_attn"]
    else:
        with pytest.raises(ValueError):
            LoRAFineTuner(base_model, target_modules=targets)


def test_unknown_model_requires_explicit_targets():
    model = FakeBaseModel(model_type="unknown")

    model.transformer.attention = nn.Module()
    model.transformer.attention.custom_layer = nn.Linear(4, 4)

    with pytest.raises(ValueError, match="Could not infer"):
        LoRAFineTuner(model)


def test_apply_lora(monkeypatch, finetuner):
    fake_adapter = FakePeftModel()
    captured = {}

    def fake_get_peft_model(model, config):
        captured["model"] = model
        captured["config"] = config
        return fake_adapter

    monkeypatch.setattr(
        lora_module,
        "get_peft_model",
        fake_get_peft_model
    )

    result = finetuner.apply_lora()

    assert result is fake_adapter
    assert captured["model"] is finetuner.base_model
    assert captured["config"].r == 8
    assert captured["config"].lora_alpha == 16
    assert set(captured["config"].target_modules) == {"c_attn"}


def test_apply_lora_reuses_existing_adapter(monkeypatch, finetuner):
    fake_adapter = FakePeftModel()
    calls = []

    def fake_get_peft_model(model, config):
        calls.append(model)
        return fake_adapter

    monkeypatch.setattr(
        lora_module,
        "get_peft_model",
        fake_get_peft_model
    )

    first = finetuner.apply_lora()
    second = finetuner.apply_lora()

    assert first is second
    assert len(calls) == 1


def test_parameter_count_before_apply(finetuner):
    with pytest.raises(RuntimeError):
        finetuner.get_trainable_parameters()


def test_parameter_count_after_apply(monkeypatch, finetuner):
    monkeypatch.setattr(
        lora_module,
        "get_peft_model",
        lambda model, config: FakePeftModel()
    )

    finetuner.apply_lora()
    result = finetuner.get_trainable_parameters()

    assert result["trainable_parameters"] == 2
    assert result["total_parameters"] == 6
    assert result["trainable_percentage"] == pytest.approx(33.3333, rel=1e-3)


def test_print_parameters_before_apply(finetuner):
    with pytest.raises(RuntimeError):
        finetuner.print_trainable_parameters()


def test_print_parameters(monkeypatch, finetuner, capsys):
    monkeypatch.setattr(
        lora_module,
        "get_peft_model",
        lambda model, config: FakePeftModel()
    )

    finetuner.apply_lora()
    finetuner.print_trainable_parameters()

    output = capsys.readouterr().out

    assert "trainable_parameters" in output


def test_save_adapter_before_apply(tmp_path, finetuner):
    with pytest.raises(RuntimeError):
        finetuner.save_adapter(str(tmp_path / "adapter"))


def test_save_adapter(monkeypatch, tmp_path, finetuner):
    fake_adapter = FakePeftModel()

    monkeypatch.setattr(
        lora_module,
        "get_peft_model",
        lambda model, config: fake_adapter
    )

    finetuner.apply_lora()

    output_path = tmp_path / "saved_adapter"
    finetuner.save_adapter(str(output_path))

    assert output_path.exists()
    assert (output_path / "adapter_config.json").exists()


def test_load_adapter_missing_directory(base_model):
    with pytest.raises(FileNotFoundError):
        LoRAFineTuner.load_adapter(
            base_model,
            "missing_adapter"
        )


def test_load_adapter_missing_config(base_model, tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        LoRAFineTuner.load_adapter(
            base_model,
            str(adapter_dir)
        )


def test_load_adapter(monkeypatch, base_model, tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()

    (adapter_dir / "adapter_config.json").write_text(
        '{"r": 8}',
        encoding="utf-8"
    )

    fake_adapter = FakePeftModel()
    captured = {}

    def fake_from_pretrained(model, path):
        captured["model"] = model
        captured["path"] = path
        return fake_adapter

    monkeypatch.setattr(
        lora_module.PeftModel,
        "from_pretrained",
        fake_from_pretrained
    )

    result = LoRAFineTuner.load_adapter(
        base_model,
        str(adapter_dir)
    )

    assert result is fake_adapter
    assert captured["model"] is base_model
    assert captured["path"] == str(adapter_dir)
