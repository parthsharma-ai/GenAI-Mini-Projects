
import json
import pytest

from src.training_config import TrainingConfig


@pytest.fixture
def config():
    return TrainingConfig()


def test_default_configuration(config):
    values = config.get_config()

    assert values["num_train_epochs"] == 3
    assert values["per_device_train_batch_size"] == 2
    assert values["learning_rate"] == 2e-5


def test_get_config_returns_copy(config):
    values = config.get_config()
    values["learning_rate"] = 1

    assert config.get_config()["learning_rate"] == 2e-5


def test_valid_configuration(config):
    assert config.validate() is True


def test_custom_configuration():
    config = TrainingConfig(
        learning_rate=0.0001,
        num_train_epochs=5,
        per_device_train_batch_size=4
    )

    values = config.get_config()

    assert values["learning_rate"] == 0.0001
    assert values["num_train_epochs"] == 5
    assert values["per_device_train_batch_size"] == 4


@pytest.mark.parametrize(
    "field",
    [
        "num_train_epochs",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "logging_steps",
        "save_steps",
        "eval_steps",
        "save_total_limit"
    ]
)
def test_positive_integer_fields(field):
    with pytest.raises(ValueError):
        TrainingConfig(**{field: 0})


@pytest.mark.parametrize(
    "field",
    [
        "warmup_steps",
        "dataloader_num_workers",
        "seed"
    ]
)
def test_non_negative_integer_fields(field):
    with pytest.raises(ValueError):
        TrainingConfig(**{field: -1})


@pytest.mark.parametrize(
    "field",
    ["learning_rate", "max_grad_norm"]
)
def test_positive_number_fields(field):
    with pytest.raises(ValueError):
        TrainingConfig(**{field: 0})


def test_negative_weight_decay():
    with pytest.raises(ValueError):
        TrainingConfig(weight_decay=-0.1)


def test_zero_weight_decay_is_valid():
    config = TrainingConfig(weight_decay=0)

    assert config.get_config()["weight_decay"] == 0


def test_empty_output_directory():
    with pytest.raises(ValueError):
        TrainingConfig(output_dir=" ")


def test_non_string_output_directory():
    with pytest.raises(ValueError):
        TrainingConfig(output_dir=123)


def test_fp16_and_bf16_conflict():
    with pytest.raises(ValueError):
        TrainingConfig(fp16=True, bf16=True)


def test_fp16_enabled():
    config = TrainingConfig(fp16=True)

    assert config.get_config()["fp16"] is True


def test_bf16_enabled():
    config = TrainingConfig(bf16=True)

    assert config.get_config()["bf16"] is True


def test_invalid_boolean_field():
    with pytest.raises(ValueError):
        TrainingConfig(gradient_checkpointing="yes")


def test_boolean_not_accepted_as_integer():
    with pytest.raises(ValueError):
        TrainingConfig(num_train_epochs=True)


def test_update_configuration(config):
    config.update(learning_rate=0.0001)

    assert config.get_config()["learning_rate"] == 0.0001


def test_update_multiple_values(config):
    config.update(
        num_train_epochs=5,
        per_device_train_batch_size=4
    )

    values = config.get_config()

    assert values["num_train_epochs"] == 5
    assert values["per_device_train_batch_size"] == 4


def test_invalid_update_rolls_back(config):
    original = config.get_config()

    with pytest.raises(ValueError):
        config.update(learning_rate=-1)

    assert config.get_config() == original


def test_unknown_update_key_is_preserved(config):
    config.update(custom_option="value")

    assert config.get_config()["custom_option"] == "value"


def test_save_configuration(tmp_path, config):
    file_path = tmp_path / "configs" / "training.json"

    config.save(str(file_path))

    assert file_path.exists()

    saved = json.loads(file_path.read_text(encoding="utf-8"))

    assert saved["learning_rate"] == 2e-5


def test_load_configuration(tmp_path):
    file_path = tmp_path / "training.json"

    file_path.write_text(
        json.dumps({
            "learning_rate": 0.0001,
            "num_train_epochs": 5
        }),
        encoding="utf-8"
    )

    config = TrainingConfig.load(str(file_path))

    assert config.get_config()["learning_rate"] == 0.0001
    assert config.get_config()["num_train_epochs"] == 5
    assert config.get_config()["per_device_train_batch_size"] == 2


def test_load_missing_file():
    with pytest.raises(FileNotFoundError):
        TrainingConfig.load("missing_config.json")


def test_load_invalid_json(tmp_path):
    file_path = tmp_path / "invalid.json"
    file_path.write_text("{invalid}", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        TrainingConfig.load(str(file_path))


def test_load_non_dictionary_json(tmp_path):
    file_path = tmp_path / "invalid.json"
    file_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError):
        TrainingConfig.load(str(file_path))


def test_save_creates_parent_directories(tmp_path, config):
    file_path = tmp_path / "a" / "b" / "config.json"

    config.save(str(file_path))

    assert file_path.exists()


def test_get_config_contains_checkpoint_settings(config):
    values = config.get_config()

    assert "output_dir" in values
    assert "save_steps" in values
    assert "save_total_limit" in values
