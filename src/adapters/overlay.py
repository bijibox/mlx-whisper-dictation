"""Всплывающий индикатор записи рядом с курсором ввода."""

from __future__ import annotations

import logging
import math

import AppKit
import Quartz

LOGGER = logging.getLogger(__name__)


class RecordingOverlay:
    """Всплывающий индикатор записи рядом с курсором ввода.

    Показывает полупрозрачное окошко с красной точкой и таймером записи.
    Окошко появляется рядом с текстовым курсором (кареткой) при старте записи
    и остаётся на месте до завершения или отмены записи.
    Если получить позицию каретки невозможно, используется позиция мыши.

    Attributes:
        _window: NSWindow окошко или None, если не показано.
        _label: NSTextField для отображения текста таймера.
    """

    _WINDOW_WIDTH = 110
    _WINDOW_HEIGHT = 30
    _FONT_SIZE = 14
    _CORNER_RADIUS = 8
    _CARET_OFFSET_X = 4
    _CARET_OFFSET_Y = 4
    _MOUSE_OFFSET_X = 20
    _MOUSE_OFFSET_Y = 10
    _LABEL_HEIGHT = 20

    def __init__(self) -> None:
        """Инициализирует overlay без создания окна."""
        self._window = None
        self._label = None

    @staticmethod
    def _get_caret_position() -> tuple[float, float, float] | None:
        """Определяет экранную позицию курсора ввода через Accessibility API.

        Запрашивает у сфокусированного UI-элемента диапазон выделения
        (kAXSelectedTextRangeAttribute), затем получает его экранные
        координаты через kAXBoundsForRangeParameterizedAttribute.

        Returns:
            Кортеж (x, y, height) в координатах Quartz (origin сверху-слева)
            или None, если курсор ввода определить не удалось.
        """
        try:
            import HIServices  # noqa: PLC0415

            system_wide = HIServices.AXUIElementCreateSystemWide()
            focus_source = system_wide
            frontmost = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
            if frontmost is not None:
                focus_source = HIServices.AXUIElementCreateApplication(frontmost.processIdentifier())
                # Electron строит дерево полей ввода после запроса вспомогательного приложения.
                err, enabled = HIServices.AXUIElementCopyAttributeValue(
                    focus_source, "AXManualAccessibility", None,
                )
                if err == 0 and not enabled:
                    HIServices.AXUIElementSetAttributeValue(focus_source, "AXManualAccessibility", True)

            err, focused = HIServices.AXUIElementCopyAttributeValue(
                focus_source, HIServices.kAXFocusedUIElementAttribute, None,
            )
            if err != 0 or focused is None:
                err, focused = HIServices.AXUIElementCopyAttributeValue(
                    system_wide, HIServices.kAXFocusedUIElementAttribute, None,
                )
            if err != 0 or focused is None:
                return None

            err, text_range = HIServices.AXUIElementCopyAttributeValue(
                focused, "AXSelectedTextRange", None,
            )
            if err != 0 or text_range is None:
                return None

            err, bounds_value = HIServices.AXUIElementCopyParameterizedAttributeValue(
                focused, "AXBoundsForRange", text_range, None,
            )
            if err != 0 or bounds_value is None:
                return None

            # PyObjC возвращает (успех, CGRect), выходной аргумент передаётся как None.
            ok, rect = HIServices.AXValueGetValue(bounds_value, HIServices.kAXValueCGRectType, None)
            if not ok or rect is None:
                return None
            x, y, height = float(rect.origin.x), float(rect.origin.y), float(rect.size.height)
            if not all(math.isfinite(value) for value in (x, y, height)) or height <= 0:
                return None
            return (x, y, height)  # noqa: TRY300
        except Exception:
            LOGGER.debug("🎯 Не удалось определить позицию каретки через AX API", exc_info=True)
            return None

    @classmethod
    def _get_window_position(cls) -> tuple[float, float] | None:
        """Размещает окно возле каретки или мыши на соответствующем мониторе."""
        screens = list(AppKit.NSScreen.screens())
        if not screens:
            LOGGER.warning("🎯 Нет доступного экрана для показа индикатора")
            return None

        caret = cls._get_caret_position()
        if caret is not None:
            qx, qy, caret_height = caret
            # Общая система Quartz привязана к верхнему краю первого экрана,
            # даже когда активное окно находится на другом мониторе.
            primary_frame = screens[0].frame()
            primary_top = primary_frame.origin.y + primary_frame.size.height
            anchor_x = qx
            anchor_y = primary_top - qy - caret_height
            pos_x = anchor_x + cls._CARET_OFFSET_X
            pos_y = anchor_y - cls._WINDOW_HEIGHT - cls._CARET_OFFSET_Y
            LOGGER.info("🎯 Позиция каретки: Quartz(%.0f, %.0f)", qx, qy)
        else:
            mouse = AppKit.NSEvent.mouseLocation()
            anchor_x, anchor_y = mouse.x, mouse.y
            pos_x = anchor_x + cls._MOUSE_OFFSET_X
            pos_y = anchor_y + cls._MOUSE_OFFSET_Y
            LOGGER.info("🎯 Каретка не найдена, используем позицию мыши: (%.0f, %.0f)", anchor_x, anchor_y)

        target_screen = screens[0]
        for screen in screens:
            bounds = screen.frame()
            if (bounds.origin.x <= anchor_x < bounds.origin.x + bounds.size.width
                    and bounds.origin.y <= anchor_y < bounds.origin.y + bounds.size.height):
                target_screen = screen
                break

        visible = target_screen.visibleFrame()
        min_x, min_y = visible.origin.x, visible.origin.y
        max_x = min_x + visible.size.width - cls._WINDOW_WIDTH
        max_y = min_y + visible.size.height - cls._WINDOW_HEIGHT
        if caret is not None:
            if pos_x > max_x:
                pos_x = anchor_x - cls._WINDOW_WIDTH - cls._CARET_OFFSET_X
            if pos_y < min_y:
                # У нижней границы показываем таймер над кареткой, не закрывая ввод.
                pos_y = anchor_y + caret[2] + cls._CARET_OFFSET_Y
        return (max(min_x, min(pos_x, max_x)), max(min_y, min(pos_y, max_y)))

    def show(self) -> None:
        """Показывает индикатор записи рядом с курсором ввода (или мыши)."""
        try:
            self.hide()
            position = self._get_window_position()
            if position is None:
                return
            pos_x, pos_y = position
            frame = ((pos_x, pos_y), (self._WINDOW_WIDTH, self._WINDOW_HEIGHT))

            # NSWindowStyleMaskBorderless = 0 — окно без рамки и заголовка
            window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                frame,
                0,
                AppKit.NSBackingStoreBuffered,
                False,
            )
            window.setLevel_(AppKit.NSFloatingWindowLevel)
            window.setOpaque_(False)
            window.setIgnoresMouseEvents_(True)
            window.setHasShadow_(True)
            window.setMovableByWindowBackground_(False)
            window.setReleasedWhenClosed_(False)
            window.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorStationary
            )

            # Прозрачный фон окна, визуал рисуем через content view
            window.setBackgroundColor_(AppKit.NSColor.clearColor())

            content_view = window.contentView()
            content_view.setWantsLayer_(True)
            layer = content_view.layer()
            layer.setCornerRadius_(self._CORNER_RADIUS)
            layer.setMasksToBounds_(True)
            layer.setBackgroundColor_(
                Quartz.CGColorCreateGenericRGB(0.15, 0.15, 0.15, 0.88)
            )

            label = AppKit.NSTextField.labelWithString_("🔴 00:00")
            label_y = (self._WINDOW_HEIGHT - self._LABEL_HEIGHT) / 2.0
            label.setFrame_(((0, label_y), (self._WINDOW_WIDTH, self._LABEL_HEIGHT)))
            label.setAlignment_(AppKit.NSTextAlignmentCenter)
            label.setTextColor_(AppKit.NSColor.whiteColor())
            label.setFont_(AppKit.NSFont.monospacedSystemFontOfSize_weight_(self._FONT_SIZE, 0.0))
            label.setDrawsBackground_(False)
            label.setBezeled_(False)
            content_view.addSubview_(label)

            window.orderFrontRegardless()

            self._window = window
            self._label = label
            LOGGER.info("🎯 Индикатор записи показан: (%.0f, %.0f)", pos_x, pos_y)
        except Exception:
            LOGGER.exception("❌ Не удалось показать индикатор записи")

    def update_time(self, elapsed_seconds: float) -> None:
        """Обновляет отображение таймера.

        Args:
            elapsed_seconds: Количество прошедших секунд записи.
        """
        if self._label is None:
            return
        minutes, seconds = divmod(int(elapsed_seconds), 60)
        self._label.setStringValue_(f"🔴 {minutes:02d}:{seconds:02d}")

    def hide(self) -> None:
        """Скрывает и уничтожает окошко индикатора."""
        if self._window is not None:
            self._window.orderOut_(None)
            self._window.close()
            self._window = None
            self._label = None
            LOGGER.info("🎯 Индикатор записи скрыт")

    @property
    def is_visible(self) -> bool:
        """Возвращает True, если индикатор сейчас показан."""
        return self._window is not None
