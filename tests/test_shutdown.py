"""Регрессии завершения menu bar приложения и освобождения ресурсов."""

from types import SimpleNamespace


def test_ctrl_c_stops_runtime_and_unregisters_observers(app_module, monkeypatch):
    """Ctrl+C завершает цикл, освобождает ресурсы и не пробрасывает traceback."""
    events: list[str] = []
    controller = SimpleNamespace(
        shutdown=lambda: events.append("controller"),
        system_event_observer=object(),
        application_activation_observer=object(),
    )
    app = SimpleNamespace(
        run=lambda: (_ for _ in ()).throw(KeyboardInterrupt()),
        status_timer=SimpleNamespace(stop=lambda: events.append("timer")),
    )
    monkeypatch.setattr(app_module, "unregister_workspace_observer", lambda _observer: events.append("observer"))

    app_module.run_app_until_exit(app, controller)

    assert events == ["timer", "controller", "observer", "observer"]


def test_normal_quit_and_return_do_not_cleanup_twice(app_module, monkeypatch):
    """Событие выхода из меню и завершение run loop используют одну очистку."""
    events: list[str] = []
    controller = SimpleNamespace(
        shutdown=lambda: events.append("controller"),
        system_event_observer=object(),
        application_activation_observer=None,
    )
    app = SimpleNamespace(
        run=app_module.rumps.events.before_quit.emit,
        status_timer=SimpleNamespace(stop=lambda: events.append("timer")),
    )
    monkeypatch.setattr(app_module, "unregister_workspace_observer", lambda _observer: events.append("observer"))

    app_module.run_app_until_exit(app, controller)

    assert events == ["timer", "controller", "observer"]


def test_shutdown_continues_after_one_cleanup_error(app_module, monkeypatch):
    """Ошибка остановки таймера не мешает закрыть запись и observer."""
    events: list[str] = []
    controller = SimpleNamespace(
        shutdown=lambda: events.append("controller"),
        system_event_observer=object(),
        application_activation_observer=None,
    )
    app = SimpleNamespace(
        run=lambda: None,
        status_timer=SimpleNamespace(stop=lambda: (_ for _ in ()).throw(RuntimeError("timer"))),
    )
    monkeypatch.setattr(app_module, "unregister_workspace_observer", lambda _observer: events.append("observer"))

    app_module.run_app_until_exit(app, controller)

    assert events == ["controller", "observer"]
