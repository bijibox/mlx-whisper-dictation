"""Загрузка выбранной ASR-модели в фоне, повтор после ошибки и быстрое переключение."""

from threading import Event, current_thread

from src.use_cases.model_loading import ModelLoadingUseCase


def test_selection_loads_in_background_and_repeated_selection_is_coalesced():
    entered, release, ready = Event(), Event(), Event()
    calls, snapshots = [], []
    main_thread = current_thread()

    def load(model):
        assert current_thread() is not main_thread
        calls.append(model)
        entered.set()
        assert release.wait(3)

    def publish():
        snapshots.append(service.status_for("A"))
        if snapshots[-1] == "ready":
            ready.set()

    service = ModelLoadingUseCase(load, publish)
    assert service.status_for("A") == ""
    service.request("A")
    try:
        assert entered.wait(3)
        service.request("A")
        assert service.status_for("A") == "loading"
    finally:
        release.set()
    assert ready.wait(3)
    service.request("A")
    assert calls == ["A"]
    assert snapshots == ["loading", "ready"]


def test_quick_switch_skips_pending_models_and_ignores_obsolete_failure():
    entered_a, release_a, entered_c, release_c, ready = (Event() for _ in range(5))
    calls, snapshots = [], []

    def load(model):
        calls.append(model)
        if model == "A":
            entered_a.set()
            assert release_a.wait(3)
            raise RuntimeError("Ошибка устаревшей загрузки")
        assert model == "C"
        entered_c.set()
        assert release_c.wait(3)

    def publish():
        snapshots.append(service.status_for("C"))
        if snapshots[-1] == "ready":
            ready.set()

    service = ModelLoadingUseCase(load, publish)
    service.request("A")
    try:
        assert entered_a.wait(3)
        service.request("B")
        service.request("C")
        release_a.set()
        assert entered_c.wait(3)
        assert service.status_for("C") == "loading"
        assert service.status_for("A") == ""
        assert "error" not in snapshots
    finally:
        release_a.set()
        release_c.set()
    assert ready.wait(3)
    assert calls == ["A", "C"]


def test_switching_back_to_loading_model_reuses_ongoing_load():
    entered, release, ready = Event(), Event(), Event()
    calls = []

    def load(model):
        calls.append(model)
        entered.set()
        assert release.wait(3)

    def publish():
        if service.status_for("A") == "ready":
            ready.set()

    service = ModelLoadingUseCase(load, publish)
    service.request("A")
    try:
        assert entered.wait(3)
        service.request("B")
        service.request("A")
    finally:
        release.set()
    assert ready.wait(3)
    service.request("A")
    assert calls == ["A"]


def test_failed_selection_can_be_retried():
    failed, ready = Event(), Event()
    calls = []

    def load(model):
        calls.append(model)
        if len(calls) == 1:
            raise RuntimeError("Нет соединения для скачивания весов")

    def publish():
        status = service.status_for("A")
        if status == "error":
            failed.set()
        if status == "ready":
            ready.set()

    service = ModelLoadingUseCase(load, publish)
    service.request("A")
    assert failed.wait(3)
    service.request("A")
    assert ready.wait(3)
    assert calls == ["A", "A"]
