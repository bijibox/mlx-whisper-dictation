"""Чтение контекста поля через AX без изменения текста и буфера обмена."""

import sys
from types import SimpleNamespace

import HIServices
import pytest
from src.domain.transcription import TextInputContext
from src.infrastructure import text_input


@pytest.fixture
def ax_context(monkeypatch):
    """Подменяет AX и запрещает любые записи в поле или буфер."""
    attributes = {
        ("system", "AXFocusedUIElement"): "field",
        ("field", "AXRole"): "AXTextArea",
        ("field", "AXSubrole"): "",
        ("field", "AXValue"): "Привет 😀",
        ("field", "AXSelectedTextRange"): (9, 0),
    }
    reads = []

    def read(element, attribute, _):
        reads.append((element, attribute))
        value = attributes.get((element, attribute))
        return (-25205, None) if value is None else (0, value)

    def forbidden(*_):
        pytest.fail("Чтение контекста не должно менять поле или буфер обмена")

    hi = SimpleNamespace(
        AXIsProcessTrusted=lambda: True,
        AXUIElementCreateSystemWide=lambda: "system",
        AXUIElementCreateApplication=lambda _pid: "app",
        AXUIElementSetMessagingTimeout=lambda *_: 0,
        AXUIElementCopyAttributeValue=read,
        AXValueGetValue=lambda value, *_: (True, value),
        kAXValueCFRangeType=4,
        AXUIElementSetAttributeValue=forbidden,
    )
    monkeypatch.setitem(sys.modules, "HIServices", hi)
    monkeypatch.setattr(text_input.AppKit, "NSWorkspace", SimpleNamespace(
        sharedWorkspace=lambda: SimpleNamespace(
            frontmostApplication=lambda: SimpleNamespace(processIdentifier=lambda: 123),
        ),
    ))
    monkeypatch.setattr(text_input, "read_clipboard", forbidden)
    monkeypatch.setattr(text_input, "copy_to_clipboard", forbidden)
    return attributes, hi, reads


def test_reads_utf16_cursor_without_modification(ax_context):
    """Позиция после emoji измеряется в UTF-16, а текст возвращается без потерь."""
    assert text_input.read_text_input_context() == TextInputContext("Привет 😀", "", False)


def test_reads_native_pyobjc_range(ax_context):
    """Настоящий AXValueGetValue возвращает tuple; тест не подменяет его форму."""
    attrs, hi, _ = ax_context
    attrs["field", "AXSelectedTextRange"] = HIServices.AXValueCreate(HIServices.kAXValueCFRangeType, (9, 0))
    hi.AXValueGetValue = HIServices.AXValueGetValue
    assert text_input.read_text_input_context() == TextInputContext("Привет 😀", "", False)


def test_uses_application_focus_when_system_wide_focus_is_unavailable(ax_context):
    """Electron может отдавать фокус через приложение при ошибке системного запроса."""
    attrs, _, _ = ax_context
    attrs["system", "AXFocusedUIElement"] = None
    attrs["app", "AXFocusedUIElement"] = "field"
    assert text_input.read_text_input_context() == TextInputContext("Привет 😀", "", False)


def test_application_switch_during_read_discards_context(ax_context, monkeypatch):
    """Смена активного приложения во время чтения делает снимок недействительным."""
    apps = iter([123, 456])
    monkeypatch.setattr(text_input.AppKit.NSWorkspace, "sharedWorkspace", lambda: SimpleNamespace(
        frontmostApplication=lambda: SimpleNamespace(processIdentifier=lambda: next(apps)),
    ))
    assert text_input.read_text_input_context() is None


def test_reads_selection_and_text_after_cursor(ax_context):
    """Выделение и текст справа должны быть видны правилу вставки."""
    attrs, _, _ = ax_context
    attrs["field", "AXValue"] = "Один 😀 два"
    attrs["field", "AXSelectedTextRange"] = (5, 2)
    assert text_input.read_text_input_context() == TextInputContext("Один ", " два", True)


@pytest.mark.parametrize("selection", [(-1, 0), (0, -1), (10, 0), (8, 0), (7, 1)])
def test_invalid_or_split_surrogate_range_is_unavailable(ax_context, selection):
    """Ошибочная позиция и половина emoji не используются как контекст."""
    attrs, _, _ = ax_context
    attrs["field", "AXSelectedTextRange"] = selection
    assert text_input.read_text_input_context() is None


@pytest.mark.parametrize(("attribute", "value"), [
    ("AXRole", "AXButton"), ("AXSubrole", "AXSecureTextField"),
    ("AXValue", None), ("AXValue", 42), ("AXSelectedTextRange", None),
    ("AXValue", "x" * 100001),
])
def test_unsupported_context_is_unavailable(ax_context, attribute, value):
    """Неподдерживаемые и защищённые поля приводят к обычной вставке."""
    attrs, _, reads = ax_context
    attrs["field", attribute] = value
    assert text_input.read_text_input_context() is None
    if attribute in {"AXRole", "AXSubrole"}:
        assert ("field", "AXValue") not in reads


def test_no_permission_does_not_read_field(ax_context):
    """Без Accessibility контекст не запрашивается и разрешение не навязывается."""
    _, hi, reads = ax_context
    hi.AXIsProcessTrusted = lambda: False
    assert text_input.read_text_input_context() is None
    assert reads == []


def test_focus_changed_during_read(ax_context):
    """Устаревший снимок поля после смены фокуса не используется."""
    _, hi, _ = ax_context
    original = hi.AXUIElementCopyAttributeValue
    focuses = iter(["field", "other_field"])
    hi.AXUIElementCopyAttributeValue = lambda el, attr, out: (
        (0, next(focuses)) if el == "system" else original(el, attr, out)
    )
    assert text_input.read_text_input_context() is None


def test_ax_error_does_not_escape(ax_context):
    """Ошибка PyObjC не должна прерывать диктовку."""
    _, hi, _ = ax_context

    def failed(*_):
        raise RuntimeError("AX недоступен")

    hi.AXUIElementCreateSystemWide = failed
    assert text_input.read_text_input_context() is None


def test_context_repr_does_not_expose_field_text():
    """Содержимое чужого поля не попадает в диагностическое представление объекта."""
    assert "секрет" not in repr(TextInputContext("секрет", "секрет", True))
