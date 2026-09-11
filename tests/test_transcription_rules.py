"""Юнит-тесты object-based правил постобработки транскрипции."""

import pytest
from src.domain.transcription import (
    CapitalizeFirstLetterRule,
    RemoveRepeatedTranscriptRule,
    RemoveTrailingPeriodForSingleSentenceRule,
    TextInputContext,
    TranscriptionPostprocessor,
    format_dictation_for_context,
)


@pytest.mark.parametrize(("before", "text", "expected"), [
    ("", "Первая фраза", "Первая фраза"),
    ("   ", "Первая фраза", "Первая фраза"),
    ("Первая фраза", "Вторая фраза", ". Вторая фраза."),
    ("Первая фраза.", "Вторая фраза", " Вторая фраза."),
    ("Первая фраза! ", "Вторая фраза?", "Вторая фраза?"),
    ("Первая фраза…", "Вторая фраза", " Вторая фраза."),
    ("«Первая фраза!»", "Вторая фраза", " Вторая фраза."),
    ("Первая фраза", "«Вторая фраза»", ". «Вторая фраза»."),
    ("Первая фраза\n", "Вторая фраза", "Вторая фраза"),
    ("Первая фраза\n  ", "Вторая фраза", "Вторая фраза"),
    ("Продолжение ", "Фразы", "Фразы"),
    ("Например,", "Продолжение", " продолжение"),
    ("Вот, например,", " продолжение.", " продолжение."),
    ("Вот, например, ", "Продолжение", "продолжение"),
    ("Вот, например,\t", "  Продолжение", "продолжение"),
    ("Вот, например,", "«Продолжение»", " «продолжение»"),
    ("Вот, например,", "Я согласен", " я согласен"),
    ("Вот, например,", "API доступен", " API доступен"),
    ("Вот, например,", "OpenAI работает", " OpenAI работает"),
    ("Вот, например,", "Qwen3 работает", " Qwen3 работает"),
    ("Вот, например,", "123", " 123"),
    ("Вот, например,", "Продолжение с API. Следующая фраза.", " продолжение с API. Следующая фраза."),
    ("Вот, например,\n", "Продолжение", "Продолжение"),
    ("Список:", "Продолжение", " Продолжение"),
    ("(", "Продолжение", "Продолжение"),
    ("Первая фраза", "", ""),
])
def test_contextual_sentence_punctuation(before, text, expected):
    """Дополнение поля учитывает готовые знаки, абзацы и незавершённые фрагменты."""
    assert format_dictation_for_context(text, TextInputContext(before, "", False)) == expected


@pytest.mark.parametrize("phrase", ["И сделай коммит", "А модель сколько памяти занимает?", "Это важное уточнение."])
@pytest.mark.parametrize("copies", [2, 3])
@pytest.mark.parametrize("separator", [" ", "\n"])
def test_remove_repeated_transcript(phrase, copies, separator):
    """Полные точные повторы фразы сворачиваются в первую копию."""
    assert RemoveRepeatedTranscriptRule().apply(separator.join([phrase] * copies)) == phrase


@pytest.mark.parametrize("phrase", ["Второе предложение.", "Как дела?", "Привет всем!", "«Второе предложение.»"])
def test_remove_repeated_two_word_sentence(phrase):
    """Два слова с завершающим знаком тоже составляют повторённое предложение ASR."""
    assert RemoveRepeatedTranscriptRule().apply(f"{phrase} {phrase}") == phrase


@pytest.mark.parametrize("text", [
    "", "Да, да", "Очень очень важно", "Да да да да да да",
    "Да нет Да нет Да нет", "Да. Да.", "Да! Да!", "И — ! И — !", "И сделай коммит",
    "И сделай коммит И сделай пуш", "И сделай коммит И сделай коммит потом",
])
def test_repetition_rule_preserves_short_and_partial_repeats(text):
    """Одиночные слова, короткие повторы и неточные совпадения сохраняются."""
    assert RemoveRepeatedTranscriptRule().apply(text) == text


def test_capitalize_first_letter_skips_leading_spaces_and_quotes() -> None:
    """Правило заглавной буквы должно находить первый буквенный символ дальше префиксов."""
    rule = CapitalizeFirstLetterRule()

    assert rule.apply('   "привет"') == '   "Привет"'


def test_capitalize_first_letter_keeps_text_without_letters() -> None:
    """Если букв нет, правило не должно менять строку."""
    rule = CapitalizeFirstLetterRule()

    assert rule.apply(" 123...") == " 123..."


def test_capitalize_first_letter_does_not_lowercase_rest() -> None:
    """Правило заглавной буквы не является приведением всего текста к sentence case."""
    assert CapitalizeFirstLetterRule().apply("ДЕЛАЮ ПРОВЕРКУ") == "ДЕЛАЮ ПРОВЕРКУ"
    assert CapitalizeFirstLetterRule().apply("проверяю OpenAI и API") == "Проверяю OpenAI и API"


def test_remove_trailing_period_for_single_sentence_basic_case() -> None:
    """Обычная финальная точка у одного предложения должна удаляться."""
    rule = RemoveTrailingPeriodForSingleSentenceRule()

    assert rule.apply("Привет.") == "Привет"


def test_remove_trailing_period_preserves_trailing_whitespace() -> None:
    """После удаления точки завершающие пробелы должны сохраняться."""
    rule = RemoveTrailingPeriodForSingleSentenceRule()

    assert rule.apply("Привет.  ") == "Привет  "


def test_remove_trailing_period_keeps_multiple_sentences() -> None:
    """Если предложений больше одного, финальная точка должна остаться."""
    rule = RemoveTrailingPeriodForSingleSentenceRule()

    assert rule.apply("Привет. Как дела.") == "Привет. Как дела."


def test_remove_trailing_period_keeps_ellipsis() -> None:
    """Многоточие не должно восприниматься как финальная одиночная точка."""
    rule = RemoveTrailingPeriodForSingleSentenceRule()

    assert rule.apply("Привет...") == "Привет..."


def test_remove_trailing_period_handles_closing_quotes() -> None:
    """Точка перед закрывающей кавычкой должна убираться корректно."""
    rule = RemoveTrailingPeriodForSingleSentenceRule()

    assert rule.apply('"Привет."') == '"Привет"'


def test_remove_trailing_period_handles_closing_parenthesis() -> None:
    """Точка перед закрывающей скобкой должна убираться корректно."""
    rule = RemoveTrailingPeriodForSingleSentenceRule()

    assert rule.apply("(Привет.)") == "(Привет)"


def test_remove_trailing_period_keeps_abbreviation_like_text() -> None:
    """Аббревиатуры с несколькими точками не должны терять финальную точку."""
    rule = RemoveTrailingPeriodForSingleSentenceRule()

    assert rule.apply("т.д.") == "т.д."


def test_postprocessor_applies_rules_in_order() -> None:
    """Пайплайн правил должен применять преобразования последовательно."""
    postprocessor = TranscriptionPostprocessor(
        rules=(
            CapitalizeFirstLetterRule(),
            RemoveTrailingPeriodForSingleSentenceRule(),
        )
    )

    assert postprocessor.apply("привет.") == "Привет"
