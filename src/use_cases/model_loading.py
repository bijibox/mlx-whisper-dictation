"""Фоновая загрузка последней выбранной ASR-модели без блокировки меню."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

LOGGER = logging.getLogger(__name__)


class ModelLoadingUseCase:
    """Последовательно загружает модели и пропускает устаревшие ожидающие запросы."""

    def __init__(self, loader: Callable[[str], None], publish_snapshot: Callable[[], None]) -> None:
        self._loader = loader
        self._publish_snapshot = publish_snapshot
        self._lock = threading.RLock()
        self._selected: str | None = None
        self._pending: str | None = None
        self._status = ""
        self._worker: threading.Thread | None = None

    def status_for(self, model_repo: str) -> str:
        """Возвращает состояние загрузки только для выбранной модели."""
        with self._lock:
            return self._status if self._selected == model_repo else ""

    def request(self, model_repo: str) -> None:
        """Запускает загрузку сразу после выбора, включая повтор после ошибки."""
        with self._lock:
            if self._selected == model_repo and self._status in {"loading", "ready"}:
                return
            self._selected = model_repo
            self._pending = model_repo
            self._status = "loading"
            self._publish_snapshot()
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="asr-model-loader", daemon=True)
                self._worker.start()

    def _run(self) -> None:
        """Загружает веса вне UI-потока, публикуя результат только актуального выбора."""
        while True:
            with self._lock:
                model_repo = self._pending
                self._pending = None
                if model_repo is None:
                    self._worker = None
                    return

            try:
                LOGGER.info("🧠 Загружаю выбранную ASR-модель: %s", model_repo)
                self._loader(model_repo)
                status = "ready"
                LOGGER.info("🧠 ASR-модель готова к распознаванию: %s", model_repo)
            except Exception:
                status = "error"
                LOGGER.exception("⚠️ Не удалось загрузить ASR-модель: %s", model_repo)

            with self._lock:
                if self._selected == model_repo:
                    self._pending = None
                    self._status = status
                    self._publish_snapshot()
