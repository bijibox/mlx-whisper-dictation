"""Тесты разбора горячих клавиш и аргументов командной строки.

Проверяет корректность парсинга комбинаций клавиш, форматирования
для отображения в меню и обработки аргументов командной строки.
"""

import sys

import pytest


class TestParseKeyCombination:
    """Тесты разбора строки с комбинацией клавиш."""

    def test_two_keys(self, app_module):
        """Комбинация из двух клавиш должна парситься."""
        result = app_module.parse_key_combination("cmd_l+alt")
        assert len(result) == 2

    def test_three_keys(self, app_module):
        """Комбинация из трёх клавиш должна парситься."""
        result = app_module.parse_key_combination("cmd_l+shift+space")
        assert len(result) == 3

    def test_single_key_raises(self, app_module):
        """Одна клавиша должна вызвать ValueError."""
        with pytest.raises(ValueError, match="как минимум две клавиши"):
            app_module.parse_key_combination("cmd_l")

    def test_empty_raises(self, app_module):
        """Пустая строка должна вызвать ValueError."""
        with pytest.raises(ValueError, match="как минимум две клавиши"):
            app_module.parse_key_combination("")

    def test_whitespace_handling(self, app_module):
        """Пробелы вокруг клавиш должны игнорироваться."""
        result = app_module.parse_key_combination("cmd_l + alt")
        assert len(result) == 2

    def test_four_keys(self, app_module):
        """Комбинация из четырёх клавиш должна парситься."""
        result = app_module.parse_key_combination("ctrl+shift+alt+t")
        assert len(result) == 4

    def test_case_insensitive(self, app_module):
        """Регистр имён клавиш не должен иметь значения."""
        result = app_module.parse_key_combination("Ctrl+Shift+Alt+T")
        assert len(result) == 4

    def test_aliases_are_normalized(self, app_module):
        """Человекочитаемые алиасы должны нормализоваться."""
        result = app_module.parse_key_combination("Control+Option+t")
        assert len(result) == 3


class TestNormalizeKeyName:
    """Тесты нормализации имён клавиш."""

    def test_lowercase_passthrough(self, app_module):
        """Уже нормализованные имена должны проходить без изменений."""
        assert app_module.normalize_key_name("ctrl") == "ctrl"

    def test_uppercase_to_lower(self, app_module):
        """Имена в верхнем регистре должны приводиться к нижнему."""
        assert app_module.normalize_key_name("Ctrl") == "ctrl"

    def test_control_alias(self, app_module):
        """Control должен нормализоваться в ctrl."""
        assert app_module.normalize_key_name("Control") == "ctrl"

    def test_option_alias(self, app_module):
        """Option должен нормализоваться в alt."""
        assert app_module.normalize_key_name("Option") == "alt"

    def test_command_alias(self, app_module):
        """Command должен нормализоваться в cmd."""
        assert app_module.normalize_key_name("Command") == "cmd"

    def test_unknown_key_lowered(self, app_module):
        """Неизвестные клавиши просто приводятся к нижнему регистру."""
        assert app_module.normalize_key_name("T") == "t"

    def test_specific_side_preserved(self, app_module):
        """Конкретная сторона модификатора не должна теряться."""
        assert app_module.normalize_key_name("cmd_l") == "cmd_l"
        assert app_module.normalize_key_name("alt_r") == "alt_r"


class TestNormalizeKeyCombination:
    """Тесты нормализации полной комбинации клавиш."""

    def test_aliases_and_whitespace_are_normalized(self, app_module):
        """Полная комбинация должна приводиться к каноническому виду."""
        result = app_module.normalize_key_combination(" Command + Option + Space ")
        assert result == "cmd+alt+space"

    def test_single_key_raises(self, app_module):
        """Одиночная клавиша должна отклоняться и на этапе нормализации."""
        with pytest.raises(ValueError, match="как минимум две клавиши"):
            app_module.normalize_key_combination("space")


class TestHotkeyNameMatches:
    """Тесты сопоставления имён клавиш с учётом лево/право вариантов."""

    def test_exact_match(self, app_module):
        """Одинаковые имена должны совпадать."""
        assert app_module.hotkey_name_matches("cmd_l", "cmd_l")

    def test_cmd_matches_cmd_l(self, app_module):
        """Cmd должен совпадать с cmd_l."""
        assert app_module.hotkey_name_matches("cmd", "cmd_l")

    def test_cmd_matches_cmd_r(self, app_module):
        """Cmd должен совпадать с cmd_r."""
        assert app_module.hotkey_name_matches("cmd", "cmd_r")

    def test_alt_matches_alt_l(self, app_module):
        """Alt должен совпадать с alt_l."""
        assert app_module.hotkey_name_matches("alt", "alt_l")

    def test_cmd_l_matches_cmd_r_via_generic_cmd(self, app_module):
        """cmd_l и cmd_r совпадают через общий вариант cmd — это ожидаемое поведение."""
        assert app_module.hotkey_name_matches("cmd_l", "cmd_r")

    def test_unrelated_keys_dont_match(self, app_module):
        """Несвязанные клавиши не должны совпадать."""
        assert not app_module.hotkey_name_matches("cmd", "alt")

    def test_shift_variants(self, app_module):
        """Shift должен совпадать с shift_l и shift_r."""
        assert app_module.hotkey_name_matches("shift", "shift_l")
        assert app_module.hotkey_name_matches("shift", "shift_r")


class TestFormatHotkeyStatus:
    """Тесты форматирования хоткея для отображения в меню."""

    def test_cmd_alt(self, app_module):
        """cmd_l+alt должен отображаться с символами."""
        result = app_module.format_hotkey_status("cmd_l+alt")
        assert "⌘" in result
        assert "⌥" in result

    def test_double_cmd(self, app_module):
        """Режим двойного нажатия должен показать соответствующий текст."""
        result = app_module.format_hotkey_status(use_double_cmd=True)
        assert "двойное нажатие" in result

    def test_space_key(self, app_module):
        """Клавиша space должна отображаться как Space."""
        result = app_module.format_hotkey_status("cmd_l+space")
        assert "Space" in result

    def test_four_modifiers(self, app_module):
        """Комбинация ctrl+shift+alt+t должна корректно отображаться."""
        result = app_module.format_hotkey_status("ctrl+shift+alt+t")
        assert "⌃" in result
        assert "⇧" in result
        assert "⌥" in result
        assert "T" in result

    def test_case_insensitive_display(self, app_module):
        """Алиасы в разном регистре должны корректно отображаться."""
        result = app_module.format_hotkey_status("Control+Shift+Option+T")
        assert "⌃" in result
        assert "⇧" in result
        assert "⌥" in result


class TestFormatMaxTimeStatus:
    """Тесты форматирования лимита длительности записи."""

    def test_none_is_no_limit(self, app_module):
        """None должен стать 'без лимита'."""
        assert app_module.format_max_time_status(None) == "без лимита"

    def test_integer_seconds(self, app_module):
        """Целые секунды должны отображаться без дробной части."""
        assert app_module.format_max_time_status(30) == "30 с"

    def test_float_seconds(self, app_module):
        """Дробные секунды должны отображаться с дробной частью."""
        assert app_module.format_max_time_status(10.5) == "10.5 с"


class TestParseArgs:
    """Тесты аргументов командной строки для нескольких хоткеев."""

    def test_secondary_hotkey_is_normalized(self, app_module, monkeypatch):
        """Дополнительный хоткей должен нормализоваться так же, как основной."""
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "whisper-dictation.py",
                "-k",
                "Command+Option+Space",
                "--secondary_key_combination",
                "Control+Shift+T",
            ],
        )

        args = app_module.parse_args()

        assert args.key_combination == "cmd+alt+space"
        assert args.secondary_key_combination == "ctrl+shift+t"

    def test_secondary_hotkey_cannot_duplicate_primary(self, app_module, monkeypatch):
        """Основной и дополнительный хоткей не должны совпадать."""
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "whisper-dictation.py",
                "-k",
                "cmd_l+alt",
                "--secondary_key_combination",
                "cmd_l+alt",
            ],
        )

        with pytest.raises(SystemExit):
            app_module.parse_args()

    def test_secondary_hotkey_is_rejected_in_double_command_mode(self, app_module, monkeypatch):
        """Режим двойной Command не должен принимать явно указанный второй хоткей."""
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "whisper-dictation.py",
                "--k_double_cmd",
                "--secondary_key_combination",
                "ctrl+shift+space",
            ],
        )

        with pytest.raises(SystemExit):
            app_module.parse_args()

    def test_double_cmd_silently_drops_default_secondary(self, app_module, monkeypatch):
        """Режим двойной Command должен тихо сбросить дефолтный доп. хоткей."""
        monkeypatch.setattr(
            sys,
            "argv",
            ["whisper-dictation.py", "--k_double_cmd"],
        )

        args = app_module.parse_args()

        assert args.secondary_key_combination is None

    def test_default_secondary_hotkey(self, app_module, monkeypatch):
        """По умолчанию дополнительный хоткей должен быть ctrl+shift+alt+t."""
        monkeypatch.setattr(
            sys,
            "argv",
            ["whisper-dictation.py"],
        )
        # Мокаем загрузку из NSUserDefaults, чтобы тест не зависел от сохранённых настроек
        monkeypatch.setattr(app_module, "_load_defaults_str", lambda key, fallback=None: None)
        monkeypatch.setattr(app_module, "_load_defaults_optional_float", lambda key, fallback: fallback)
        monkeypatch.setattr(app_module, "_save_defaults_str", lambda key, value: None)
        monkeypatch.setattr(app_module, "_save_defaults_optional_float", lambda key, value: None)

        args = app_module.parse_args()

        assert args.secondary_key_combination == "ctrl+shift+alt+t"

    def test_empty_secondary_disables_it(self, app_module, monkeypatch):
        """Пустая строка в --secondary_key_combination должна отключить доп. хоткей."""
        monkeypatch.setattr(
            sys,
            "argv",
            ["whisper-dictation.py", "--secondary_key_combination", ""],
        )

        args = app_module.parse_args()

        assert args.secondary_key_combination is None


class TestMultiHotkeyListener:
    """Тесты управления несколькими глобальными хоткеями."""

    def _make_fake_app(self):
        """Создаёт фейковый app с атрибутом toggle."""

        class FakeApp:
            def __init__(self):
                self.toggle_count = 0

            def toggle(self):
                self.toggle_count += 1

        return FakeApp()

    def test_init_creates_listeners_for_each_combination(self, app_module):
        """При создании должен быть listener для каждой непустой комбинации."""
        fake_app = self._make_fake_app()
        multi = app_module.MultiHotkeyListener(fake_app, ["cmd_l+alt", "ctrl+shift+alt+t"])

        assert len(multi.listeners) == 2
        assert len(multi.key_combinations) == 2

    def test_init_skips_empty_combinations(self, app_module):
        """Пустые строки и None в списке должны пропускаться."""
        fake_app = self._make_fake_app()
        multi = app_module.MultiHotkeyListener(fake_app, ["cmd_l+alt", None, ""])

        assert len(multi.listeners) == 1

    def test_init_raises_if_all_empty(self, app_module):
        """Если все комбинации пустые, должен быть ValueError."""
        fake_app = self._make_fake_app()
        with pytest.raises(ValueError, match="хотя бы один хоткей"):
            app_module.MultiHotkeyListener(fake_app, [None, ""])

    def test_update_recreates_listeners(self, app_module):
        """update_key_combinations должен пересоздать listener-ы."""
        fake_app = self._make_fake_app()
        multi = app_module.MultiHotkeyListener(fake_app, ["cmd_l+alt"])
        old_listeners = multi.listeners[:]

        multi.update_key_combinations(["ctrl+shift+alt+t", "cmd_r+shift"])

        assert len(multi.listeners) == 2
        assert multi.listeners != old_listeners

    def test_update_normalizes_combinations(self, app_module):
        """update_key_combinations должен нормализовать имена клавиш."""
        fake_app = self._make_fake_app()
        multi = app_module.MultiHotkeyListener(fake_app, ["cmd_l+alt"])

        multi.update_key_combinations(["Control+Shift+Alt+T"])

        assert multi.key_combinations == ["ctrl+shift+alt+t"]

    def test_update_raises_if_all_empty(self, app_module):
        """update_key_combinations должен отклонить пустой список."""
        fake_app = self._make_fake_app()
        multi = app_module.MultiHotkeyListener(fake_app, ["cmd_l+alt"])

        with pytest.raises(ValueError, match="хотя бы один хоткей"):
            multi.update_key_combinations([None, ""])

    def test_listeners_have_correct_key_combinations(self, app_module):
        """Каждый listener должен получить свою комбинацию."""
        fake_app = self._make_fake_app()
        multi = app_module.MultiHotkeyListener(fake_app, ["cmd_l+alt", "ctrl+shift+alt+t"])

        assert multi.listeners[0].key_combination == "cmd_l+alt"
        assert multi.listeners[1].key_combination == "ctrl+shift+alt+t"


class TestEventKeyNameStatic:
    """Тесты статической функции извлечения имени клавиши из NSEvent."""

    def _make_event(self, key_code, characters=""):
        """Создаёт фейковый NSEvent-подобный объект."""

        class FakeEvent:
            def __init__(self, kc, chars):
                self._key_code = kc
                self._chars = chars

            def keyCode(self):  # noqa: N802
                return self._key_code

            def charactersIgnoringModifiers(self):  # noqa: N802
                return self._chars

        return FakeEvent(key_code, characters)

    def test_space_keycode(self, app_module):
        """Keycode 49 должен вернуть space."""
        assert app_module._event_key_name_static(self._make_event(49)) == "space"

    def test_enter_keycode(self, app_module):
        """Keycode 36 должен вернуть enter."""
        assert app_module._event_key_name_static(self._make_event(36)) == "enter"

    def test_tab_keycode(self, app_module):
        """Keycode 48 должен вернуть tab."""
        assert app_module._event_key_name_static(self._make_event(48)) == "tab"

    def test_esc_keycode(self, app_module):
        """Keycode 53 должен вернуть esc."""
        assert app_module._event_key_name_static(self._make_event(53)) == "esc"

    def test_character_key(self, app_module):
        """Keycode 0 (A на US QWERTY) должен вернуть 'a' независимо от characters."""
        assert app_module._event_key_name_static(self._make_event(0, "T")) == "a"

    def test_character_key_fallback(self, app_module, monkeypatch):
        """При недоступном Carbon API должен использоваться charactersIgnoringModifiers."""
        monkeypatch.setattr(app_module, "_keycode_to_char", lambda kc: None)
        assert app_module._event_key_name_static(self._make_event(0, "T")) == "t"

    def test_empty_characters(self, app_module):
        """Пустые characters должны вернуть пустую строку."""
        assert app_module._event_key_name_static(self._make_event(999, "")) == ""

    def test_keycode_to_char_ignores_layout(self, app_module, monkeypatch):
        """Keycode 50 (backtick) должен вернуть ` даже если characters = ё (русская раскладка)."""
        monkeypatch.setattr(app_module, "_keycode_to_char", lambda kc: "`" if kc == 50 else None)
        assert app_module._event_key_name_static(self._make_event(50, "ё")) == "`"

    def test_keycode_to_char_letter_a(self, app_module, monkeypatch):
        """Keycode 0 (a) должен вернуть a даже если characters = ф (русская раскладка)."""
        monkeypatch.setattr(app_module, "_keycode_to_char", lambda kc: "a" if kc == 0 else None)
        assert app_module._event_key_name_static(self._make_event(0, "ф")) == "a"

    def test_keycode_to_char_fallback_on_failure(self, app_module, monkeypatch):
        """При ошибке _keycode_to_char должен использоваться fallback на charactersIgnoringModifiers."""
        monkeypatch.setattr(app_module, "_keycode_to_char", lambda kc: None)
        assert app_module._event_key_name_static(self._make_event(50, "x")) == "x"

    @pytest.mark.skipif(sys.platform != "darwin", reason="Carbon API только на macOS")
    def test_keycode_to_char_real_backtick(self, app_module):
        """На macOS _keycode_to_char(50) должен вернуть символ backtick."""
        result = app_module._keycode_to_char(50)
        assert result == "`"

    @pytest.mark.skipif(sys.platform != "darwin", reason="Carbon API только на macOS")
    def test_keycode_to_char_real_letter_a(self, app_module):
        """На macOS _keycode_to_char(0) должен вернуть 'a'."""
        result = app_module._keycode_to_char(0)
        assert result == "a"

    def test_carbon_unavailable_flag(self, app_module, monkeypatch):
        """При _CARBON_AVAILABLE=False _keycode_to_char должен вернуть None."""
        monkeypatch.setattr(app_module, "_CARBON_AVAILABLE", False)
        assert app_module._keycode_to_char(50) is None


class TestModifierConstants:
    """Тесты общих констант для клавиш-модификаторов."""

    def test_modifier_keycodes_map_has_all_modifiers(self, app_module):
        """Карта keycodes должна содержать все основные модификаторы."""
        values = set(app_module.MODIFIER_KEYCODES_MAP.values())
        expected = {"cmd_r", "cmd_l", "shift_l", "shift_r", "alt_l", "alt_r", "ctrl_l", "ctrl_r"}
        assert values == expected

    def test_modifier_flag_masks_has_all_sides(self, app_module):
        """Маски флагов должны покрывать все стороны модификаторов."""
        assert set(app_module.MODIFIER_FLAG_MASKS.keys()) == {"alt_l", "alt_r", "ctrl_l", "ctrl_r", "shift_l", "shift_r", "cmd_l", "cmd_r"}

    def test_modifier_display_order_contains_all_modifiers(self, app_module):
        """Порядок отображения должен включать все модификаторы."""
        order = app_module.MODIFIER_DISPLAY_ORDER
        assert "ctrl" in order
        assert "alt" in order
        assert "shift" in order
        assert "cmd" in order


class TestCheckKeyDown:
    """Тесты метода _check_key_down, возвращающего bool."""

    def _make_fake_app(self):
        """Создаёт фейковый app с toggle."""

        class FakeApp:
            def __init__(self):
                self.toggle_count = 0

            def toggle(self):
                self.toggle_count += 1

        return FakeApp()

    def _make_event(self, key_code, characters=""):
        """Создаёт фейковый NSEvent."""

        class FakeEvent:
            def __init__(self, kc, chars):
                self._key_code = kc
                self._chars = chars

            def keyCode(self):  # noqa: N802
                return self._key_code

            def charactersIgnoringModifiers(self):  # noqa: N802
                return self._chars

        return FakeEvent(key_code, characters)

    def test_returns_true_when_hotkey_matches(self, app_module, monkeypatch):
        """Должен вернуть True и вызвать toggle при совпадении хоткея."""
        monkeypatch.setattr(app_module, "_keycode_to_char", lambda kc: "`" if kc == 50 else None)
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")
        listener.pressed_modifier_names.add("alt_l")

        result = listener._check_key_down(self._make_event(50, "`"))

        assert result is True
        assert fake_app.toggle_count == 1
        assert listener.triggered is True

    def test_returns_false_when_no_match(self, app_module, monkeypatch):
        """Должен вернуть False когда клавиша не совпадает."""
        monkeypatch.setattr(app_module, "_keycode_to_char", lambda kc: "a" if kc == 0 else None)
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")
        listener.pressed_modifier_names.add("alt_l")

        result = listener._check_key_down(self._make_event(0, "a"))

        assert result is False
        assert fake_app.toggle_count == 0

    def test_returns_false_when_modifiers_not_pressed(self, app_module, monkeypatch):
        """Должен вернуть False когда модификаторы не зажаты."""
        monkeypatch.setattr(app_module, "_keycode_to_char", lambda kc: "`" if kc == 50 else None)
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")

        result = listener._check_key_down(self._make_event(50, "`"))

        assert result is False
        assert fake_app.toggle_count == 0

    def test_returns_false_when_already_triggered(self, app_module, monkeypatch):
        """Должен вернуть False при повторном срабатывании (защита от удержания)."""
        monkeypatch.setattr(app_module, "_keycode_to_char", lambda kc: "`" if kc == 50 else None)
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")
        listener.pressed_modifier_names.add("alt_l")
        listener.triggered = True

        result = listener._check_key_down(self._make_event(50, "`"))

        assert result is False
        assert fake_app.toggle_count == 0

    def test_modifier_only_hotkey_returns_false(self, app_module):
        """Для хоткея из одних модификаторов _check_key_down всегда False."""
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "cmd+alt")

        result = listener._check_key_down(self._make_event(0, "a"))

        assert result is False


class TestCGEventTapCallback:
    """Тесты callback-а CGEventTap для подавления хоткея."""

    def _make_fake_app(self):
        """Создаёт фейковый app с toggle."""

        class FakeApp:
            def __init__(self):
                self.toggle_count = 0

            def toggle(self):
                self.toggle_count += 1

        return FakeApp()

    def test_suppresses_event_when_hotkey_matches(self, app_module, monkeypatch):
        """Callback должен вернуть None когда хоткей сработал."""
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")
        # Подменяем _check_key_down и _ns_event_from_cgevent через monkeypatch на инстансе
        monkeypatch.setattr(listener, "_check_key_down", lambda event: True)
        monkeypatch.setattr(listener, "_ns_event_from_cgevent", lambda cg: object())

        sentinel = object()  # cg_event
        result = listener._cgevent_tap_callback(None, app_module.Quartz.kCGEventKeyDown, sentinel, None)

        assert result is None

    def test_passes_event_when_no_match(self, app_module, monkeypatch):
        """Callback должен вернуть cg_event когда хоткей не совпал."""
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")
        monkeypatch.setattr(listener, "_check_key_down", lambda event: False)
        monkeypatch.setattr(listener, "_ns_event_from_cgevent", lambda cg: object())

        sentinel = object()
        result = listener._cgevent_tap_callback(None, app_module.Quartz.kCGEventKeyDown, sentinel, None)

        assert result is sentinel

    def test_reenables_on_timeout(self, app_module, monkeypatch):
        """При kCGEventTapDisabledByTimeout должен включить tap обратно."""
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")

        enabled_calls = []
        monkeypatch.setattr(app_module.Quartz, "CGEventTapEnable", lambda tap, enable: enabled_calls.append((tap, enable)))
        listener._event_tap = "fake_tap"

        sentinel = object()
        result = listener._cgevent_tap_callback(
            None, app_module.Quartz.kCGEventTapDisabledByTimeout, sentinel, None
        )

        assert result is sentinel
        assert enabled_calls == [("fake_tap", True)]

    def test_handles_ns_event_conversion_failure(self, app_module, monkeypatch):
        """При неудачной конвертации CGEvent→NSEvent должен пропустить событие."""
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")
        monkeypatch.setattr(listener, "_ns_event_from_cgevent", lambda cg: None)

        sentinel = object()
        result = listener._cgevent_tap_callback(None, app_module.Quartz.kCGEventKeyDown, sentinel, None)

        assert result is sentinel

    def test_ns_event_from_cgevent_returns_none_on_exception(self, app_module, monkeypatch):
        """_ns_event_from_cgevent должен вернуть None при исключении."""
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")

        # Создаём фейковый appkit, у которого NSEvent.eventWithCGEvent_ бросает исключение
        class FakeNSEvent:
            @staticmethod
            def eventWithCGEvent_(cg):  # noqa: N802
                raise RuntimeError("conversion failed")

        class FakeAppKit:
            NSEvent = FakeNSEvent

        listener.appkit = FakeAppKit()
        result = listener._ns_event_from_cgevent("fake_cg_event")

        assert result is None


class TestGlobalKeyListenerStartStop:
    """Тесты запуска и остановки GlobalKeyListener с CGEventTap."""

    def _make_fake_app(self):
        """Создаёт фейковый app."""

        class FakeApp:
            def toggle(self):
                pass

        return FakeApp()

    @staticmethod
    def _make_fake_appkit():
        """Создаёт фейковый appkit с NSEvent для подмены listener.appkit."""
        monitors_created = []
        monitors_removed = []

        class FakeNSEvent:
            NSEventMaskFlagsChanged = 1 << 12
            NSEventMaskKeyDown = 1 << 10

            @staticmethod
            def addGlobalMonitorForEventsMatchingMask_handler_(mask, handler):  # noqa: N802
                monitors_created.append(("global", mask))
                return f"monitor_{mask}"

            @staticmethod
            def removeMonitor_(monitor):  # noqa: N802
                monitors_removed.append(monitor)

        class FakeAppKit:
            NSEvent = FakeNSEvent
            NSEventMaskFlagsChanged = FakeNSEvent.NSEventMaskFlagsChanged
            NSEventMaskKeyDown = FakeNSEvent.NSEventMaskKeyDown

        return FakeAppKit(), monitors_created, monitors_removed

    def test_start_uses_cgeventtap_when_available(self, app_module, monkeypatch):
        """При доступном CGEventTap не должен создавать NSEvent key_down_monitor."""
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")
        fake_appkit, monitors_created, _ = self._make_fake_appkit()
        listener.appkit = fake_appkit

        # Подменяем Quartz функции
        fake_tap = "fake_mach_port"
        monkeypatch.setattr(app_module.Quartz, "CGEventTapCreate", lambda *args, **kwargs: fake_tap)
        monkeypatch.setattr(app_module.Quartz, "CFMachPortCreateRunLoopSource", lambda *args: "fake_source")
        monkeypatch.setattr(app_module.Quartz, "CFRunLoopGetCurrent", lambda: "fake_run_loop")
        monkeypatch.setattr(app_module.Quartz, "CFRunLoopAddSource", lambda *args: None)
        monkeypatch.setattr(app_module.Quartz, "CGEventTapEnable", lambda *args: None)

        listener.start()

        assert listener._event_tap == fake_tap
        assert listener._tap_source == "fake_source"
        assert listener._tap_run_loop == "fake_run_loop"
        assert listener.key_down_monitor is None  # Не должен создаваться NSEvent monitor
        assert listener.flags_monitor is not None  # Flags monitor должен быть создан
        # Должен быть только один NSEvent monitor — для flags
        assert len(monitors_created) == 1

    def test_start_falls_back_to_nsevent_when_tap_unavailable(self, app_module, monkeypatch):
        """При недоступном CGEventTap должен использовать NSEvent monitor."""
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")
        fake_appkit, monitors_created, _ = self._make_fake_appkit()
        listener.appkit = fake_appkit

        # CGEventTapCreate возвращает None — нет разрешения Accessibility
        monkeypatch.setattr(app_module.Quartz, "CGEventTapCreate", lambda *args, **kwargs: None)

        listener.start()

        assert listener._event_tap is None
        assert listener.key_down_monitor is not None
        assert listener.flags_monitor is not None
        assert len(monitors_created) == 2  # flags + key_down

    def test_stop_cleans_up_cgeventtap(self, app_module, monkeypatch):
        """stop() должен корректно очистить ресурсы CGEventTap."""
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")
        fake_appkit, _, monitors_removed = self._make_fake_appkit()
        listener.appkit = fake_appkit

        # Симулируем состояние после start() с CGEventTap
        listener._event_tap = "fake_tap"
        listener._tap_source = "fake_source"
        listener._tap_run_loop = "fake_run_loop"
        listener.flags_monitor = "fake_flags_monitor"

        disable_calls = []
        remove_source_calls = []

        monkeypatch.setattr(
            app_module.Quartz, "CGEventTapEnable",
            lambda tap, enable: disable_calls.append((tap, enable)),
        )
        monkeypatch.setattr(
            app_module.Quartz, "CFRunLoopRemoveSource",
            lambda *args: remove_source_calls.append(args),
        )

        listener.stop()

        assert listener._event_tap is None
        assert listener._tap_source is None
        assert listener._tap_run_loop is None
        assert listener.flags_monitor is None
        assert disable_calls == [("fake_tap", False)]
        assert len(remove_source_calls) == 1
        assert monitors_removed == ["fake_flags_monitor"]

    def test_stop_cleans_up_nsevent_fallback(self, app_module):
        """stop() должен корректно очистить NSEvent мониторы (фоллбэк режим)."""
        fake_app = self._make_fake_app()
        listener = app_module.GlobalKeyListener(fake_app, "alt+`")
        fake_appkit, _, monitors_removed = self._make_fake_appkit()
        listener.appkit = fake_appkit

        # Симулируем состояние после start() без CGEventTap
        listener.key_down_monitor = "fake_key_monitor"
        listener.flags_monitor = "fake_flags_monitor"
        listener._event_tap = None

        listener.stop()

        assert listener.key_down_monitor is None
        assert listener.flags_monitor is None
        assert set(monitors_removed) == {"fake_key_monitor", "fake_flags_monitor"}
