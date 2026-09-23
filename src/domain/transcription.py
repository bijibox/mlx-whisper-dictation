"""Чистые правила обработки транскрипции и истории."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .constants import Config

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from .types import AudioDiagnostics, HistoryRecord


def looks_like_hallucination(text: str) -> bool:
    """Распознаёт целый шаблон или его повторы, не вырезая фразы из обычной речи."""
    return _matches_hallucination(text, Config.BLOCKED_HALLUCINATIONS | Config.KNOWN_HALLUCINATIONS)


def should_reject_hallucination(text: str, rms_energy: float) -> bool:
    """Безусловно отбрасывает подтверждённый шаблон, остальные — только на тихом аудио."""
    return _matches_hallucination(text, Config.BLOCKED_HALLUCINATIONS) or (
        rms_energy < Config.HALLUCINATION_RMS_THRESHOLD
        and _matches_hallucination(text, Config.KNOWN_HALLUCINATIONS)
    )


def _hallucination_words(text: str) -> list[str]:
    """Нормализует Unicode, регистр, пунктуацию, эмодзи и пробельные разделители."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", " ", normalized).split()


def _matches_hallucination(text: str, phrases: set[str]) -> bool:
    """Сравнивает весь результат с одной фразой, включая её многократный повтор."""
    words = _hallucination_words(text)
    if not words:
        return False
    for phrase in phrases:
        pattern = _hallucination_words(phrase)
        if (
            pattern
            and len(words) % len(pattern) == 0
            and all(word == pattern[index % len(pattern)] for index, word in enumerate(words))
        ):
            return True
    return False


def has_adjacent_repeated_passage(text: str, min_words: int = 3) -> bool:
    """Находит повтор соседнего фрагмента внутри распознавания, включая середину текста."""
    words = _hallucination_words(text)
    normalized = unicodedata.normalize("NFKC", text).casefold()
    matches = list(re.finditer(r"\w+", normalized))
    if len(matches) == len(words):
        for start in range(len(words) - 3):
            if words[start : start + 2] != words[start + 2 : start + 4]:
                continue
            boundary = normalized[matches[start + 1].end() : matches[start + 2].start()]
            if re.search(r"[.!?…]", boundary):
                return True
    for size in range(min_words, len(words) // 2 + 1):
        for start in range(len(words) - size * 2 + 1):
            if words[start : start + size] == words[start + size : start + size * 2]:
                return True
    return False


class TranscriptionPostprocessingRule:
    """Протокол поведения отдельного правила постобработки транскрипции."""

    def apply(self, text: str) -> str:
        """Возвращает текст после применения одного правила."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class RemoveRepeatedTranscriptRule(TranscriptionPostprocessingRule):
    """Убирает полный повтор фразы от трёх слов или предложения от двух слов."""

    _min_words: int = 3
    _min_sentence_words: int = 2

    def apply(self, text: str) -> str:
        """Сворачивает точный повтор всего текста; короткие и частичные повторы сохраняет."""
        tokens = list(re.finditer(r"\S+", text))
        values = [token.group() for token in tokens]
        for size in range(1, len(tokens) // 2 + 1):
            if len(tokens) % size:
                continue
            block = values[:size]
            if all(value == block[index % size] for index, value in enumerate(values)):
                # Короткое предложение со знаком тоже бывает дублем ASR: «Второе предложение.».
                word_count = sum(bool(re.search(r"\w", token)) for token in block)
                complete_sentence = " ".join(block).rstrip('\"\')]}»').endswith((".", "!", "?", "…"))
                minimum = self._min_sentence_words if complete_sentence else self._min_words
                # Однословные повторы вроде «да да» сохраняются.
                if word_count < minimum:
                    return text
                return text[: tokens[size - 1].end()].rstrip()
        return text


@dataclass(frozen=True, slots=True)
class CapitalizeFirstLetterRule(TranscriptionPostprocessingRule):
    """Делает первый буквенный символ текста заглавным."""

    def apply(self, text: str) -> str:
        """Возвращает текст с первой заглавной буквой без изменения остальной строки."""
        for index, character in enumerate(text):
            if character.isalpha():
                return text[:index] + character.upper() + text[index + 1 :]
        return text


@dataclass(frozen=True, slots=True)
class RemoveTrailingPeriodForSingleSentenceRule(TranscriptionPostprocessingRule):
    """Убирает точку в конце, если текст выглядит как одно предложение."""

    _closing_symbols: tuple[str, ...] = ('"', "'", ")", "]", "}", "»")
    _sentence_boundary_re = re.compile(r"(?<!\.)\.(?!\.)")

    def apply(self, text: str) -> str:
        """Удаляет завершающую точку только у текста, похожего на одно предложение."""
        stripped_text = text.rstrip()
        if not stripped_text:
            return text

        trimmed_suffix_length = 0
        while stripped_text and stripped_text[-1] in self._closing_symbols:
            stripped_text = stripped_text[:-1]
            trimmed_suffix_length += 1

        if not stripped_text.endswith("."):
            return text

        if stripped_text.endswith(".."):
            return text

        sentence_period_count = len(self._sentence_boundary_re.findall(stripped_text))
        if sentence_period_count != 1:
            return text

        base_text = stripped_text[:-1]
        closing_suffix = text[len(text.rstrip()) - trimmed_suffix_length : len(text.rstrip())]
        trailing_whitespace = text[len(text.rstrip()) :]
        return base_text + closing_suffix + trailing_whitespace


@dataclass(frozen=True, slots=True)
class TranscriptionPostprocessor:
    """Применяет включённую цепочку правил постобработки к распознанному тексту."""

    rules: tuple[TranscriptionPostprocessingRule, ...]

    def apply(self, text: str) -> str:
        """Прогоняет текст через все настроенные правила по порядку."""
        processed_text = text
        for rule in self.rules:
            processed_text = rule.apply(processed_text)
        return processed_text


@dataclass(frozen=True, slots=True)
class TextInputContext:
    """Снимок текста вокруг выделения; содержимое поля не выводится в repr."""

    before: str = field(repr=False)
    after: str = field(repr=False)
    has_selection: bool


def _lowercase_continuation_start(text: str) -> str:
    """Делает начальную букву строчной, сохраняя слова с капсом, смешанным регистром и цифрами."""
    match = re.search(r"[^\W\d_]\w*", text)
    if match is None:
        return text
    word = match.group()
    if len(word) > 1 and (word.isupper() or any(character.isupper() or character.isdigit() for character in word[1:])):
        return text
    return text[: match.start()] + word[0].lower() + text[match.start() + 1 :]


def format_dictation_for_context(text: str, context: TextInputContext) -> str:
    """Связывает предложения при дописывании в конец текущего поля.

    Чужой текст не изменяется. Выделение, середина поля, начало абзаца
    и незавершённый фрагмент с пробелом не получают автоматическую точку.
    После запятой продолжение начинается со строчной буквы.
    """
    if not text or context.has_selection or context.after:
        return text
    before = context.before
    paragraph = before.replace("\r", "\n").rsplit("\n", 1)[-1]
    if not paragraph.strip():
        return text
    last = paragraph.rstrip().rstrip('\"\')]}»')
    terminal = last.endswith((".", "!", "?", "…"))
    if terminal:
        prefix = "" if before[-1].isspace() else " "
    elif last.endswith(","):
        prefix = "" if before[-1].isspace() else " "
        return prefix + _lowercase_continuation_start(text.lstrip())
    elif before[-1].isspace():
        return text
    elif last.endswith((";", ":", "—", "–", "-")):
        return " " + text
    elif before[-1].isalnum() or before[-1] in '\"\')]}»':
        prefix = ". "
    else:
        return text

    ending = text.rstrip().rstrip('\"\')]}»')
    suffix = "" if ending.endswith((".", "!", "?", "…")) else "."
    return prefix + text.rstrip() + suffix


def build_audio_diagnostics(
    audio_data: npt.NDArray[np.float32],
    language: str | None,
) -> AudioDiagnostics:
    """Собирает компактную диагностику входного аудиосигнала."""
    audio_duration_seconds = len(audio_data) / Config.AUDIO_SAMPLE_RATE
    rms_energy = float(((audio_data**2).mean()) ** 0.5) if len(audio_data) else 0.0
    peak_amplitude = float(abs(audio_data).max()) if len(audio_data) else 0.0
    return {
        "language": language,
        "duration_seconds": audio_duration_seconds,
        "rms_energy": rms_energy,
        "peak_amplitude": peak_amplitude,
        "silence_threshold": Config.SILENCE_RMS_THRESHOLD,
        "hallucination_threshold": Config.HALLUCINATION_RMS_THRESHOLD,
        "sample_rate": Config.AUDIO_SAMPLE_RATE,
        "samples": len(audio_data),
        "first_samples": audio_data[:16].tolist(),
    }


def is_mapping(obj: object) -> bool:
    """Проверяет, является ли объект словарём или NSDictionary-подобным объектом."""
    return isinstance(obj, dict) or hasattr(obj, "objectForKey_")


def normalize_history_record(item: Any, now: float) -> HistoryRecord | None:
    """Приводит запись истории к внутреннему формату с TTL."""
    if is_mapping(item):
        text = item.get("text", "")
        created_at = item.get("created_at", now)
        original_text = item.get("original_text")
    else:
        text = item
        created_at = now
        original_text = None

    if is_mapping(text):
        return None

    text = str(text)

    try:
        created_at = float(created_at)
    except (TypeError, ValueError):
        created_at = now

    created_at = min(created_at, now)

    if now - created_at > Config.ARTIFACT_TTL_SECONDS:
        return None

    record: HistoryRecord = {"text": text, "created_at": created_at}
    if original_text is not None and not is_mapping(original_text):
        original = str(original_text)
        if original and original != text:
            record["original_text"] = original
    return record


def extract_transcription_token_count(result: object) -> int:
    """Извлекает количество токенов из результата ASR backend-а."""
    if not isinstance(result, dict):
        return 0

    explicit_total = result.get("total_tokens")
    if isinstance(explicit_total, int):
        return max(explicit_total, 0)

    prompt_tokens = result.get("prompt_tokens")
    generation_tokens = result.get("generation_tokens")
    if isinstance(prompt_tokens, int) or isinstance(generation_tokens, int):
        return max(int(prompt_tokens or 0), 0) + max(int(generation_tokens or 0), 0)

    token_count = 0
    segments = result.get("segments", [])
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        tokens = segment.get("tokens")
        if isinstance(tokens, (list, tuple)):
            token_count += len(tokens)
        elif isinstance(tokens, int):
            token_count += tokens
    return token_count
