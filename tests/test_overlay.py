"""Позиционирование таймера возле каретки и резервный показ возле мыши."""

from types import SimpleNamespace

import HIServices
import pytest
import Quartz
from src.adapters import overlay


def install_focused_element(monkeypatch, *, failure=None, rect=(100, 200, 0, 18)):
    """Подменяет чужое поле ввода, сохраняя настоящую распаковку AXValue через PyObjC."""
    monkeypatch.setattr(overlay.AppKit, "NSWorkspace", SimpleNamespace(
        sharedWorkspace=lambda: SimpleNamespace(frontmostApplication=lambda: None),
    ))
    focused = object()
    text_range = HIServices.AXValueCreate(HIServices.kAXValueCFRangeType, (12, 0))
    bounds = HIServices.AXValueCreate(HIServices.kAXValueCGRectType, Quartz.CGRectMake(*rect))

    def read_attribute(element, attribute, output):
        assert output is None
        if attribute == HIServices.kAXFocusedUIElementAttribute:
            return (-25204, None) if failure == "focus" else (0, focused)
        assert element is focused
        assert attribute == "AXSelectedTextRange"
        return (-25205, None) if failure == "range" else (0, text_range)

    def read_bounds(element, attribute, value, output):
        assert element is focused
        assert attribute == "AXBoundsForRange"
        assert value is text_range
        assert output is None
        if failure == "bounds":
            return (-25205, None)
        return (0, text_range if failure == "wrong_type" else bounds)

    monkeypatch.setattr(HIServices, "AXUIElementCopyAttributeValue", read_attribute)
    monkeypatch.setattr(HIServices, "AXUIElementCopyParameterizedAttributeValue", read_bounds)


def test_caret_rect_is_unpacked_with_real_pyobjc_api(monkeypatch):
    """Нулевая ширина каретки допустима; AX CGRect имеет тип 3 и возвращается через tuple."""
    install_focused_element(monkeypatch)
    assert overlay.RecordingOverlay._get_caret_position() == (100, 200, 18)


@pytest.mark.parametrize("failure", ["focus", "range", "bounds", "wrong_type"])
def test_unavailable_caret_allows_mouse_fallback(monkeypatch, failure):
    """Отказ разрешения, неподдерживаемое поле и неверный AX-тип не ломают запись."""
    install_focused_element(monkeypatch, failure=failure)
    assert overlay.RecordingOverlay._get_caret_position() is None


@pytest.mark.parametrize("rect", [(100, 200, 0, 0), (100, 200, 0, -1), (float("nan"), 200, 0, 18)])
def test_invalid_caret_geometry_is_ignored(monkeypatch, rect):
    """Пустые и нечисловые координаты поля не используются для показа окна."""
    install_focused_element(monkeypatch, rect=rect)
    assert overlay.RecordingOverlay._get_caret_position() is None


def test_accessibility_exception_allows_mouse_fallback(monkeypatch):
    """Ошибка PyObjC не препятствует показу таймера возле мыши."""
    def fail():
        raise RuntimeError("Accessibility недоступен")

    monkeypatch.setattr(HIServices, "AXUIElementCreateSystemWide", fail)
    assert overlay.RecordingOverlay._get_caret_position() is None


def make_screen(x, y, width, height, *, visible=None):
    """Создаёт геометрию монитора без настоящего окна."""
    return SimpleNamespace(
        frame=lambda: Quartz.CGRectMake(x, y, width, height),
        visibleFrame=lambda: Quartz.CGRectMake(*(visible or (x, y, width, height))),
    )


def install_screens(monkeypatch, screens, caret=None, mouse=(200, 300)):
    """Подставляет экраны и две независимые позиции курсоров."""
    monkeypatch.setattr(overlay.AppKit, "NSScreen", SimpleNamespace(screens=lambda: screens))
    monkeypatch.setattr(overlay.AppKit, "NSEvent", SimpleNamespace(
        mouseLocation=lambda: SimpleNamespace(x=mouse[0], y=mouse[1]),
    ))
    monkeypatch.setattr(overlay.RecordingOverlay, "_get_caret_position", staticmethod(lambda: caret))


@pytest.mark.parametrize(
    ("extra_screen", "caret", "expected"),
    [
        (None, (100, 100, 18), (104, 748)),
        ((1440, -180, 1920, 1080), (1600, 600, 20), (1604, 246)),
        ((-1920, 0, 1920, 1080), (-1700, 100, 20), (-1696, 746)),
        ((0, 900, 1920, 1080), (100, -300, 20), (104, 1146)),
    ],
)
def test_caret_uses_global_coordinates_and_its_own_monitor(monkeypatch, extra_screen, caret, expected):
    """Каретка может находиться справа, слева или выше основного экрана."""
    screens = [make_screen(0, 0, 1440, 900)]
    if extra_screen:
        screens.append(make_screen(*extra_screen))
    install_screens(monkeypatch, screens, caret)
    assert overlay.RecordingOverlay._get_window_position() == expected


@pytest.mark.parametrize(
    ("caret", "expected"),
    [
        ((1430, 100, 18), (1316, 748)),
        ((100, 858, 18), (104, 46)),
    ],
)
def test_timer_moves_left_or_above_caret_near_screen_edges(monkeypatch, caret, expected):
    """Таймер помещается в рабочей области и не перекрывает каретку у нижнего края."""
    screen = make_screen(0, 0, 1440, 900, visible=(0, 40, 1440, 836))
    install_screens(monkeypatch, [screen], caret)
    assert overlay.RecordingOverlay._get_window_position() == expected


def test_mouse_fallback_uses_mouse_monitor_and_visible_bounds(monkeypatch):
    """Без координат ввода таймер следует к мыши, учитывая Dock и строку меню её экрана."""
    screens = [
        make_screen(0, 0, 1440, 900),
        make_screen(-1920, 0, 1920, 1080, visible=(-1880, 0, 1880, 1056)),
    ]
    install_screens(monkeypatch, screens, mouse=(-1910, 1050))
    assert overlay.RecordingOverlay._get_window_position() == (-1880, 1026)


def test_no_screens_skips_window_creation(monkeypatch):
    """Временно отсутствующий экран не вызывает создание окна с неверными координатами."""
    install_screens(monkeypatch, [])
    assert overlay.RecordingOverlay._get_window_position() is None


@pytest.mark.parametrize("manual_enabled", [False, True, None])
def test_frontmost_application_exposes_caret_with_optional_electron_support(monkeypatch, manual_enabled):
    """Electron включает своё дерево; нативное поле работает без специального атрибута."""
    application, focused = object(), object()
    changes = []
    bounds = HIServices.AXValueCreate(HIServices.kAXValueCGRectType, Quartz.CGRectMake(300, 400, 0, 22))
    text_range = HIServices.AXValueCreate(HIServices.kAXValueCFRangeType, (1, 0))
    monkeypatch.setattr(overlay.AppKit, "NSWorkspace", SimpleNamespace(
        sharedWorkspace=lambda: SimpleNamespace(
            frontmostApplication=lambda: SimpleNamespace(processIdentifier=lambda: 123),
        ),
    ))
    monkeypatch.setattr(HIServices, "AXUIElementCreateApplication", lambda pid: application)

    def attribute(element, name, output):
        if name == "AXManualAccessibility":
            assert element is application
            return (-25205, None) if manual_enabled is None else (0, manual_enabled)
        if name == HIServices.kAXFocusedUIElementAttribute:
            assert element is application
            return (0, focused)
        assert element is focused and name == "AXSelectedTextRange"
        return (0, text_range)

    monkeypatch.setattr(HIServices, "AXUIElementCopyAttributeValue", attribute)
    def set_attribute(element, name, value):
        changes.append((element, name, value))
        return 0

    monkeypatch.setattr(HIServices, "AXUIElementSetAttributeValue", set_attribute)
    monkeypatch.setattr(HIServices, "AXUIElementCopyParameterizedAttributeValue", lambda *args: (0, bounds))
    assert overlay.RecordingOverlay._get_caret_position() == (300, 400, 22)
    assert changes == ([(application, "AXManualAccessibility", True)] if manual_enabled is False else [])


def test_application_focus_failure_retries_system_wide_lookup(monkeypatch):
    """Если активное приложение не отдаёт фокус, остаётся системный способ поиска."""
    install_focused_element(monkeypatch)
    original_read = HIServices.AXUIElementCopyAttributeValue
    application = object()
    monkeypatch.setattr(overlay.AppKit, "NSWorkspace", SimpleNamespace(
        sharedWorkspace=lambda: SimpleNamespace(
            frontmostApplication=lambda: SimpleNamespace(processIdentifier=lambda: 123),
        ),
    ))
    monkeypatch.setattr(HIServices, "AXUIElementCreateApplication", lambda pid: application)

    def attribute(element, name, output):
        if element is application:
            return (-25205, None)
        return original_read(element, name, output)

    monkeypatch.setattr(HIServices, "AXUIElementCopyAttributeValue", attribute)
    assert overlay.RecordingOverlay._get_caret_position() == (100, 200, 18)
