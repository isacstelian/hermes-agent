"""Diagnostic only (diag/stop-macos-2412): logs why a host PID terminate is refused on macOS."""
import os


def _log(line):
    path = os.path.join(os.environ.get("DIAG_DIR") or "/tmp", "diag-stop.log")
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass
    print(line, flush=True)


def pytest_collection_finish(session):
    import sys
    pr = sys.modules.get("terminal_backends.process_registry")
    if pr is None:
        return
    cls = pr.ProcessRegistry
    orig = cls._terminate_host_pid.__func__

    def wrapped(c, pid, expected_start=None):
        try:
            alive = c._is_host_pid_alive(pid)
            cur = c._safe_host_start_time(pid)
            try:
                import psutil
                p = psutil.Process(pid)
                info = (p.status(), p.create_time(), p._proc.create_time(monotonic=True), psutil.boot_time(),
                        p.ppid(), p.name())
            except Exception as exc:  # noqa: BLE001
                info = repr(exc)
            _log(f"DIAG terminate file={session.config.args} pid={pid} expected={expected_start} "
                 f"current={cur} alive={alive} match={cur == expected_start} info={info}")
        except Exception as exc:  # noqa: BLE001
            _log(f"DIAG error {exc!r}")
        return orig(c, pid, expected_start)

    cls._terminate_host_pid = classmethod(wrapped)
    _log(f"DIAG patched in {session.config.args}")
