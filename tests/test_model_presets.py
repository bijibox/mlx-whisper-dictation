"""Тесты загрузки пресетов моделей из файлов конфигурации."""

import json


def test_load_model_presets_from_models_json(app_module, monkeypatch, tmp_path):
    """Загружает пресеты из models.json, когда файл найден рядом со скриптом."""
    config = {
        "mlx-whisper": ["org/model-a", "org/model-b"],
        "mlx-audio": ["org/audio-model"],
    }
    config_path = tmp_path / "models.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    monkeypatch.setattr(app_module, "__file__", str(tmp_path / "whisper-dictation.py"))

    result = app_module.load_model_presets()

    assert result["mlx-whisper"] == ["org/model-a", "org/model-b"]
    assert result["mlx-audio"] == ["org/audio-model"]


def test_load_model_presets_local_overrides_default(app_module, monkeypatch, tmp_path):
    """models.local.json имеет приоритет над models.json."""
    default_config = {
        "mlx-whisper": ["org/default"],
        "mlx-audio": [],
    }
    local_config = {
        "mlx-whisper": ["org/local-override"],
        "mlx-audio": ["org/local-audio"],
    }
    (tmp_path / "models.json").write_text(json.dumps(default_config), encoding="utf-8")
    (tmp_path / "models.local.json").write_text(json.dumps(local_config), encoding="utf-8")

    monkeypatch.setattr(app_module, "__file__", str(tmp_path / "whisper-dictation.py"))

    result = app_module.load_model_presets()

    assert result["mlx-whisper"] == ["org/local-override"]
    assert result["mlx-audio"] == ["org/local-audio"]


def test_load_model_presets_falls_back_when_no_files(app_module, monkeypatch, tmp_path):
    """Без файлов конфигурации возвращаются встроенные пресеты MODEL_PRESETS."""
    monkeypatch.setattr(app_module, "__file__", str(tmp_path / "whisper-dictation.py"))

    result = app_module.load_model_presets()

    assert result["mlx-whisper"] == list(app_module.MODEL_PRESETS)
    assert result["mlx-audio"] == []


def test_load_model_presets_handles_missing_backend_key(app_module, monkeypatch, tmp_path):
    """Если в JSON нет ключа для бэкенда, возвращается пустой список."""
    config = {"mlx-whisper": ["org/whisper-only"]}
    (tmp_path / "models.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(app_module, "__file__", str(tmp_path / "whisper-dictation.py"))

    result = app_module.load_model_presets()

    assert result["mlx-whisper"] == ["org/whisper-only"]
    assert result["mlx-audio"] == []


def test_load_model_presets_handles_corrupt_json(app_module, monkeypatch, tmp_path):
    """Поврежденный JSON приводит к fallback на встроенные пресеты."""
    (tmp_path / "models.json").write_text("{broken", encoding="utf-8")
    monkeypatch.setattr(app_module, "__file__", str(tmp_path / "whisper-dictation.py"))

    result = app_module.load_model_presets()

    assert result["mlx-whisper"] == list(app_module.MODEL_PRESETS)
    assert result["mlx-audio"] == []


def test_load_model_presets_skips_corrupt_local_tries_default(app_module, monkeypatch, tmp_path):
    """Если models.local.json поврежден, загружается models.json."""
    good_config = {
        "mlx-whisper": ["org/good-model"],
        "mlx-audio": ["org/good-audio"],
    }
    (tmp_path / "models.local.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "models.json").write_text(json.dumps(good_config), encoding="utf-8")
    monkeypatch.setattr(app_module, "__file__", str(tmp_path / "whisper-dictation.py"))

    result = app_module.load_model_presets()

    assert result["mlx-whisper"] == ["org/good-model"]
    assert result["mlx-audio"] == ["org/good-audio"]


def test_load_model_presets_non_list_value_becomes_empty(app_module, monkeypatch, tmp_path):
    """Если значение бэкенда — не список, оно заменяется пустым списком."""
    config = {
        "mlx-whisper": "not-a-list",
        "mlx-audio": 42,
    }
    (tmp_path / "models.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(app_module, "__file__", str(tmp_path / "whisper-dictation.py"))

    result = app_module.load_model_presets()

    assert result["mlx-whisper"] == []
    assert result["mlx-audio"] == []


def test_load_model_presets_returns_independent_copies(app_module, monkeypatch, tmp_path):
    """Повторные вызовы возвращают независимые копии списков."""
    config = {
        "mlx-whisper": ["org/model-a"],
        "mlx-audio": ["org/audio-a"],
    }
    (tmp_path / "models.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(app_module, "__file__", str(tmp_path / "whisper-dictation.py"))

    result1 = app_module.load_model_presets()
    result2 = app_module.load_model_presets()

    result1["mlx-whisper"].append("mutated")
    assert "mutated" not in result2["mlx-whisper"]
