"""Регрессии немодального редактора: открытие, ввод, закрытие и работа таймера."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from src.adapters import dictionary_dialog
from src.domain.asr_dictionary import DictionaryBudget


def install_dialog(monkeypatch):
    """Изолирует AppKit без вложенного модального цикла событий."""
    appkit = MagicMock()
    editor = appkit.NSTextView.alloc.return_value.initWithFrame_.return_value
    alert = appkit.NSAlert.alloc.return_value.init.return_value
    center = appkit.NSNotificationCenter.defaultCenter.return_value
    fields = [MagicMock(), MagicMock()]
    appkit.NSTextField.wrappingLabelWithString_.side_effect = fields
    state = SimpleNamespace(text="", editor=editor, alert=alert, counter=fields[1], center=center, appkit=appkit)

    def set_text(text):
        state.text = text

    editor.setString_.side_effect = set_text
    editor.string.side_effect = lambda: state.text
    monkeypatch.setattr(dictionary_dialog, "AppKit", appkit)
    monkeypatch.setattr(dictionary_dialog, "_DictionaryTextView", appkit.NSTextView)
    return state


def measure(text):
    return DictionaryBudget(len(text), 10, "Подсказка для модели")


def type_text(state, text):
    state.editor.setString_(text)
    callback = state.center.addObserverForName_object_queue_usingBlock_.call_args.args[-1]
    callback(None)


def test_open_returns_immediately_without_modal_loop_and_activates_cli_window(monkeypatch):
    state = install_dialog(monkeypatch)
    state.appkit.NSApplicationActivationPolicyProhibited = 2
    state.appkit.NSApplication.sharedApplication.return_value.activationPolicy.return_value = 2
    dialog = dictionary_dialog.edit_asr_dictionary("Jira", measure, lambda _text: None)
    assert dialog.is_open
    state.alert.runModal.assert_not_called()
    state.alert.window.return_value.makeKeyAndOrderFront_.assert_called_once_with(None)
    state.alert.window.return_value.orderFrontRegardless.assert_called_once()
    state.appkit.NSApplication.sharedApplication.return_value.setActivationPolicy_.assert_called_once_with(
        state.appkit.NSApplicationActivationPolicyAccessory,
    )
    dialog.close()


def test_live_counter_blocks_overflow_then_saves_corrected_text(monkeypatch):
    saved: list[str] = []
    state = install_dialog(monkeypatch)
    dialog = dictionary_dialog.edit_asr_dictionary("Jira", measure, saved.append)
    assert "Осталось: 6" in state.counter.setStringValue_.call_args.args[0]
    type_text(state, "x" * 11)
    assert "Превышение: 1" in state.counter.setStringValue_.call_args.args[0]
    state.alert.addButtonWithTitle_.return_value.setEnabled_.assert_called_with(False)
    dialog.save()
    assert saved == []
    assert dialog.is_open
    assert state.text == "x" * 11
    type_text(state, "MCP")
    assert "Осталось: 7" in state.counter.setStringValue_.call_args.args[0]
    state.alert.addButtonWithTitle_.return_value.setEnabled_.assert_called_with(True)
    dialog._actions.save_(None)
    assert saved == ["MCP"]
    assert not dialog.is_open
    state.center.removeObserver_.assert_called_once()


def test_cancel_discards_unsaved_edits_and_detaches_observer_once(monkeypatch):
    saved: list[str] = []
    state = install_dialog(monkeypatch)
    dialog = dictionary_dialog.edit_asr_dictionary("Jira", measure, saved.append)
    type_text(state, "MCP")
    dialog._actions.cancel_(None)
    dialog.dispose()
    assert saved == []
    assert not dialog.is_open
    assert dialog._actions.owner is None
    state.center.removeObserver_.assert_called_once()


def test_native_window_close_discards_draft(monkeypatch):
    saved: list[str] = []
    state = install_dialog(monkeypatch)
    dialog = dictionary_dialog.edit_asr_dictionary("Jira", measure, saved.append)
    dialog._actions.windowWillClose_(None)
    assert not dialog.is_open
    assert saved == []
    state.center.removeObserver_.assert_called_once()


def test_clear_disables_dictionary_and_is_saved(monkeypatch):
    saved: list[str] = []
    state = install_dialog(monkeypatch)
    dialog = dictionary_dialog.edit_asr_dictionary("Jira", measure, saved.append)
    type_text(state, "")
    assert "Осталось: 10" in state.counter.setStringValue_.call_args.args[0]
    dialog.save()
    assert saved == [""]


def test_failed_save_keeps_draft_and_allows_retry(monkeypatch):
    attempts: list[str] = []

    def save(text):
        attempts.append(text)
        if len(attempts) == 1:
            raise OSError("Нет доступа")

    state = install_dialog(monkeypatch)
    dialog = dictionary_dialog.edit_asr_dictionary("Jira", measure, save)
    type_text(state, "MCP")
    dialog.save()
    assert dialog.is_open
    assert state.text == "MCP"
    assert "Не удалось сохранить" in state.counter.setStringValue_.call_args.args[0]
    dialog.save()
    assert not dialog.is_open
    assert attempts == ["MCP", "MCP"]


def test_counter_failure_during_open_closes_window_and_removes_observer(monkeypatch):
    state = install_dialog(monkeypatch)

    def fail(_text):
        raise RuntimeError("Сбой")

    with pytest.raises(RuntimeError):
        dictionary_dialog.edit_asr_dictionary("Jira", fail, lambda _text: None)
    state.center.removeObserver_.assert_called_once()
    state.alert.window.return_value.close.assert_called_once()


@pytest.mark.parametrize(("keycode", "action"), [(0, "selectAll_"), (7, "cut_"), (8, "copy_"), (9, "paste_")])
def test_editor_shortcuts_work_without_edit_menu(keycode, action):
    """Выделение, вырезание, копирование и вставка не требуют главного меню."""
    editor, event = MagicMock(), MagicMock()
    event.type.return_value = dictionary_dialog.AppKit.NSEventTypeKeyDown
    event.modifierFlags.return_value = dictionary_dialog.AppKit.NSEventModifierFlagCommand
    event.keyCode.return_value = keycode
    assert dictionary_dialog._handle_editor_shortcut(editor, event)
    getattr(editor, action).assert_called_once_with(None)


@pytest.mark.parametrize("redo", [False, True])
def test_editor_undo_and_redo(redo):
    editor, event = MagicMock(), MagicMock()
    event.type.return_value = dictionary_dialog.AppKit.NSEventTypeKeyDown
    event.modifierFlags.return_value = dictionary_dialog.AppKit.NSEventModifierFlagCommand | (
        dictionary_dialog.AppKit.NSEventModifierFlagShift if redo else 0
    )
    event.keyCode.return_value = 6
    assert dictionary_dialog._handle_editor_shortcut(editor, event)
    getattr(editor.undoManager.return_value, "redo" if redo else "undo").assert_called_once_with()


@pytest.mark.parametrize(("keycode", "command"), [(9, False), (36, True), (53, False)])
def test_editor_leaves_typing_save_and_escape_to_appkit(keycode, command):
    editor, event = MagicMock(), MagicMock()
    event.type.return_value = dictionary_dialog.AppKit.NSEventTypeKeyDown
    event.modifierFlags.return_value = dictionary_dialog.AppKit.NSEventModifierFlagCommand if command else 0
    event.keyCode.return_value = keycode
    assert not dictionary_dialog._handle_editor_shortcut(editor, event)
    assert not editor.mock_calls
