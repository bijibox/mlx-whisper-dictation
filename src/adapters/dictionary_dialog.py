"""Немодальный редактор словаря, сохраняющий работу меню и таймера записи."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import AppKit
import objc

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..domain.asr_dictionary import DictionaryBudget

LOGGER = logging.getLogger(__name__)
_KEYCODE_Z = 6


def _handle_editor_shortcut(editor: Any, event: Any) -> bool:
    """Обрабатывает команды редактирования без главного меню приложения."""
    modifiers = event.modifierFlags() & (
        AppKit.NSEventModifierFlagCommand | AppKit.NSEventModifierFlagShift
        | AppKit.NSEventModifierFlagOption | AppKit.NSEventModifierFlagControl
    )
    command = AppKit.NSEventModifierFlagCommand
    if event.type() != AppKit.NSEventTypeKeyDown or modifiers not in (
        command, command | AppKit.NSEventModifierFlagShift,
    ):
        return False
    keycode = event.keyCode()
    if keycode == _KEYCODE_Z:  # Отмена и повтор, в том числе при русской раскладке.
        manager = editor.undoManager()
        if manager is not None:
            manager.redo() if modifiers != command else manager.undo()
        return True
    actions = {0: "selectAll_", 7: "cut_", 8: "copy_", 9: "paste_"}
    if modifiers == command and keycode in actions:
        getattr(editor, actions[keycode])(None)
        return True
    return False


class _DictionaryTextView(AppKit.NSTextView):  # type: ignore[misc]
    """Поддерживает стандартные сочетания клавиш в приложении без меню «Правка»."""

    def performKeyEquivalent_(self, event: Any) -> bool:  # noqa: N802
        """Передаёт неизвестные сочетания AppKit, сохраняя Cmd+Enter и Escape."""
        if _handle_editor_shortcut(self, event):
            return True
        return bool(objc.super(_DictionaryTextView, self).performKeyEquivalent_(event))


class _DictionaryActions(AppKit.NSObject):  # type: ignore[misc]
    """Связывает кнопки и закрытие окна AppKit с Python-редактором."""

    owner: Any = None

    def save_(self, _sender: Any) -> None:
        """Передаёт нажатие кнопки сохранения редактору."""
        self.owner.save()

    def cancel_(self, _sender: Any) -> None:
        """Закрывает редактор без сохранения черновика."""
        self.owner.close()

    def windowWillClose_(self, _notification: Any) -> None:  # noqa: N802
        """Освобождает наблюдатель после любого способа закрытия окна."""
        self.owner.dispose()


class DictionaryEditor:
    """Удерживает окно, черновик и обработчики до сохранения или отмены."""

    def __init__(
        self,
        text: str,
        measure: Callable[[str], DictionaryBudget],
        save: Callable[[str], None],
    ) -> None:
        self._measure = measure
        self._save = save
        self._observer: Any = None
        self.is_open = True
        self._actions = _DictionaryActions.alloc().init()
        self._actions.owner = self
        self._center = AppKit.NSNotificationCenter.defaultCenter()
        self._alert = AppKit.NSAlert.alloc().init()
        self._alert.setMessageText_("Словарь распознавания")
        self._alert.setInformativeText_("Укажите термины и их написание через запятую или с новой строки.")
        self._save_button = self._alert.addButtonWithTitle_("Сохранить")
        cancel_button = self._alert.addButtonWithTitle_("Отмена")
        self._save_button.setTarget_(self._actions)
        self._save_button.setAction_("save:")
        # Enter нужен для новой строки, сохранение доступно через Cmd+Enter.
        self._save_button.setKeyEquivalent_("\r")
        self._save_button.setKeyEquivalentModifierMask_(AppKit.NSEventModifierFlagCommand)
        cancel_button.setTarget_(self._actions)
        cancel_button.setAction_("cancel:")
        cancel_button.setKeyEquivalent_("\x1b")

        container = AppKit.NSView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 600, 340))
        self._note = AppKit.NSTextField.wrappingLabelWithString_("")
        self._note.setFrame_(AppKit.NSMakeRect(0, 285, 600, 55))
        self._counter = AppKit.NSTextField.wrappingLabelWithString_("")
        self._counter.setFrame_(AppKit.NSMakeRect(0, 0, 600, 55))
        scroll = AppKit.NSScrollView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 65, 600, 210))
        scroll.setHasVerticalScroller_(True)
        scroll.setBorderType_(AppKit.NSBezelBorder)
        self._editor = _DictionaryTextView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 580, 210))
        self._editor.setRichText_(False)
        self._editor.setAllowsUndo_(True)
        self._editor.setFont_(AppKit.NSFont.systemFontOfSize_(14))
        self._editor.setAutomaticQuoteSubstitutionEnabled_(False)
        self._editor.setAutomaticDashSubstitutionEnabled_(False)
        self._editor.setAutomaticSpellingCorrectionEnabled_(False)
        self._editor.setVerticallyResizable_(True)
        self._editor.setHorizontallyResizable_(False)
        self._editor.textContainer().setWidthTracksTextView_(True)
        self._editor.setString_(text)
        scroll.setDocumentView_(self._editor)
        for view in (self._note, scroll, self._counter):
            container.addSubview_(view)
        self._alert.setAccessoryView_(container)
        self._window = self._alert.window()
        self._window.setTitle_("Словарь распознавания")
        self._window.setReleasedWhenClosed_(False)
        self._window.setDelegate_(self._actions)
        self._window.setInitialFirstResponder_(self._editor)
        self._window.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorMoveToActiveSpace | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary,
        )
        try:
            self._observer = self._center.addObserverForName_object_queue_usingBlock_(
                AppKit.NSTextDidChangeNotification, self._editor, None, self.update_counter,
            )
            self.update_counter()
            self._alert.layout()
            self._window.center()
            self.show()
        except Exception:
            self.close()
            raise

    def show(self) -> None:
        """Выводит редактор вперёд, не запуская вложенный модальный цикл событий."""
        application = AppKit.NSApplication.sharedApplication()
        # CLI-процесс может иметь политику Prohibited: она запрещает активировать окно.
        if application.activationPolicy() == AppKit.NSApplicationActivationPolicyProhibited:
            application.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
        application.activateIgnoringOtherApps_(True)
        self._window.makeKeyAndOrderFront_(None)
        self._window.orderFrontRegardless()
        self._window.makeFirstResponder_(self._editor)
        LOGGER.info("📚 Редактор словаря открыт без блокировки таймера")

    def update_counter(self, _notification: Any = None) -> None:
        """Пересчитывает остаток после ввода и вставки, не обрезая черновик."""
        current = str(self._editor.string())
        budget = self._measure(current)
        self._note.setStringValue_(budget.note)
        self._counter.setStringValue_(f"{budget.status}\nСимволов: {len(current)}")
        color = AppKit.NSColor.secondaryLabelColor() if budget.valid else AppKit.NSColor.systemRedColor()
        self._counter.setTextColor_(color)
        self._save_button.setEnabled_(budget.valid)

    def save(self) -> None:
        """Повторно проверяет лимит и закрывает окно только после успешного сохранения."""
        current = str(self._editor.string())
        if not self._measure(current).valid:
            self.update_counter()
            return
        try:
            self._save(current)
        except Exception:
            LOGGER.exception("📚 Не удалось сохранить словарь")
            self._counter.setStringValue_("Не удалось сохранить словарь. Текст оставлен в редакторе; попробуйте снова.")
            self._counter.setTextColor_(AppKit.NSColor.systemRedColor())
        else:
            self.close()

    def close(self) -> None:
        """Закрывает окно без изменения сохранённого словаря."""
        self._window.close()
        self.dispose()

    def dispose(self) -> None:
        """Удаляет наблюдатель ровно один раз и разрывает ссылку на обработчики."""
        if self._observer is not None:
            self._center.removeObserver_(self._observer)
            self._observer = None
        self.is_open = False
        self._window.setDelegate_(None)
        self._actions.owner = None


def edit_asr_dictionary(
    text: str,
    measure: Callable[[str], DictionaryBudget],
    save: Callable[[str], None],
) -> DictionaryEditor:
    """Открывает редактор и сразу возвращает управление циклу событий приложения."""
    return DictionaryEditor(text, measure, save)
