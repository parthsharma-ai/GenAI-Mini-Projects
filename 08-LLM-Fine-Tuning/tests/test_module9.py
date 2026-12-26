
import json

import pytest
import torch

from src.model_inference import ModelInference


class FakeTokenizer:
    pad_token_id = 0

    def __call__(self, prompt, return_tensors):
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]])
        }

    def decode(self, tokens, skip_special_tokens=True):
        return "Generated response"

    def save_pretrained(self, path):
        return path


class FakeModel:
    def __init__(self):
        self.training = True
        self.device = None
        self.generation_args = None
        self.saved_path = None

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.training = False
        return self

    def generate(self, **kwargs):
        self.generation_args = kwargs
        return torch.tensor([[1, 2, 3, 4]])

    def save_pretrained(self, path):
        self.saved_path = path

    def parameters(self):
        return [
            torch.nn.Parameter(torch.ones(2)),
            torch.nn.Parameter(torch.ones(3), requires_grad=False)
        ]


@pytest.fixture
def components():
    return {
        "model": FakeModel(),
        "tokenizer": FakeTokenizer(),
        "device": "cpu"
    }


def test_initialization(components):
    inference = ModelInference(**components)

    assert inference.model is components["model"]
    assert inference.tokenizer is components["tokenizer"]
    assert inference.device == torch.device("cpu")


def test_initialization_without_model():
    inference = ModelInference()

    assert inference.model is None
    assert inference.tokenizer is None


def test_save_model(components, tmp_path):
    inference = ModelInference(**components)

    output_dir = tmp_path / "saved_model"

    saved_path = inference.save_model(str(output_dir))

    assert output_dir.exists()
    assert saved_path == str(output_dir)
    assert components["model"].saved_path == str(output_dir)


def test_save_model_without_model(tmp_path):
    inference = ModelInference(tokenizer=FakeTokenizer())

    with pytest.raises(RuntimeError, match="No model"):
        inference.save_model(str(tmp_path / "model"))


def test_save_model_without_tokenizer(tmp_path):
    inference = ModelInference(model=FakeModel())

    with pytest.raises(RuntimeError, match="No tokenizer"):
        inference.save_model(str(tmp_path / "model"))


def test_save_model_invalid_path(components):
    inference = ModelInference(**components)

    with pytest.raises(ValueError, match="output_dir"):
        inference.save_model("")


def test_load_model_invalid_directory():
    inference = ModelInference()

    with pytest.raises(FileNotFoundError, match="does not exist"):
        inference.load_model("nonexistent_model_directory")


def test_generate(components):
    inference = ModelInference(**components)

    result = inference.generate("Hello")

    assert result == "Generated response"


def test_generate_passes_parameters(components):
    inference = ModelInference(**components)

    inference.generate(
        "Hello",
        max_new_tokens=50,
        temperature=0.8,
        top_p=0.95,
        top_k=40,
        do_sample=True,
        repetition_penalty=1.2
    )

    args = components["model"].generation_args

    assert args["max_new_tokens"] == 50
    assert args["temperature"] == 0.8
    assert args["top_p"] == 0.95
    assert args["top_k"] == 40
    assert args["do_sample"] is True
    assert args["repetition_penalty"] == 1.2


def test_generate_without_model():
    inference = ModelInference()

    with pytest.raises(RuntimeError, match="model and tokenizer"):
        inference.generate("Hello")


@pytest.mark.parametrize("prompt", ["", "   ", None])
def test_generate_invalid_prompt(components, prompt):
    inference = ModelInference(**components)

    with pytest.raises(ValueError, match="prompt"):
        inference.generate(prompt)


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_max_new_tokens(components, value):
    inference = ModelInference(**components)

    with pytest.raises(ValueError, match="max_new_tokens"):
        inference.generate("Hello", max_new_tokens=value)


@pytest.mark.parametrize("value", [0, -0.1])
def test_invalid_temperature(components, value):
    inference = ModelInference(**components)

    with pytest.raises(ValueError, match="temperature"):
        inference.generate("Hello", temperature=value)


@pytest.mark.parametrize("value", [0, 1.1, -0.5])
def test_invalid_top_p(components, value):
    inference = ModelInference(**components)

    with pytest.raises(ValueError, match="top_p"):
        inference.generate("Hello", top_p=value)


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_top_k(components, value):
    inference = ModelInference(**components)

    with pytest.raises(ValueError, match="top_k"):
        inference.generate("Hello", top_k=value)


def test_invalid_repetition_penalty(components):
    inference = ModelInference(**components)

    with pytest.raises(ValueError, match="repetition_penalty"):
        inference.generate("Hello", repetition_penalty=0)


def test_save_generation_config(tmp_path):
    config = {
        "max_new_tokens": 100,
        "temperature": 0.7,
        "top_p": 0.9
    }

    output_path = tmp_path / "configs" / "generation.json"

    saved_path = ModelInference.save_generation_config(
        config,
        str(output_path)
    )

    assert output_path.exists()
    assert saved_path == str(output_path)


def test_save_invalid_generation_config(tmp_path):
    with pytest.raises(ValueError, match="dictionary"):
        ModelInference.save_generation_config(
            [],
            str(tmp_path / "config.json")
        )


def test_save_generation_config_invalid_path():
    with pytest.raises(ValueError, match="output_path"):
        ModelInference.save_generation_config({}, "")


def test_load_generation_config(tmp_path):
    config = {
        "max_new_tokens": 100,
        "temperature": 0.7
    }

    config_path = tmp_path / "generation.json"

    config_path.write_text(
        json.dumps(config),
        encoding="utf-8"
    )

    loaded = ModelInference.load_generation_config(
        str(config_path)
    )

    assert loaded == config


def test_load_missing_generation_config():
    with pytest.raises(FileNotFoundError):
        ModelInference.load_generation_config("missing_config.json")


def test_load_non_object_generation_config(tmp_path):
    config_path = tmp_path / "generation.json"
    config_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        ModelInference.load_generation_config(str(config_path))


def test_get_model_info(components):
    inference = ModelInference(**components)

    info = inference.get_model_info()

    assert info["total_parameters"] == 5
    assert info["trainable_parameters"] == 2
    assert info["device"] == "cpu"


def test_get_model_info_without_model():
    inference = ModelInference()

    with pytest.raises(RuntimeError, match="No model"):
        inference.get_model_info()
