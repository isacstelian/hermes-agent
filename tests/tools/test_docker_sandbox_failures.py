"""Docker sandbox failures reach the agent as failures, with their cause.

A real ``DockerEnvironment`` runs here without Docker: ``docker exec`` is
replaced by a local ``bash`` that gets the same script, so the shell side of
every fix is executed. ``/dev/full`` supplies genuine ENOSPC write errors.
"""

import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import tools.terminal_tool as terminal_tool
from tools import code_execution_tool
from tools.environments import docker as docker_env
from tools.environments.base import EnvironmentConnectionError, _popen_bash
from tools.file_operations import ShellFileOperations
from tools.process_registry import ProcessRegistry
from tools.terminal_hints import annotate_failure

pytestmark = pytest.mark.linux_only

# Verbatim shape of the runsc failure in the BOARD agent log (container id
# replaced). ``docker exec`` prints it and exits 128.
WAITPID_EOF = (
    'waiting on pid 12943: waiting on PID 12943 in sandbox "' + "ab" * 32 + '": '
    'urpc method "containerManager.WaitPID" failed: EOF\n'
)


class _FinishedExec:
    """A ``docker exec`` client that printed *output* and exited."""

    def __init__(self, output, returncode):
        self._proc = subprocess.Popen(
            ["bash", "-c", 'printf %s "$1"; exit "$2"', "_", output, str(returncode)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            text=True, encoding="utf-8",
        )

    def __getattr__(self, name):
        return getattr(self._proc, name)


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    """Factory for a DockerEnvironment whose containers are local shells."""
    home = tmp_path / "home"
    temp = tmp_path / "tmp"
    home.mkdir()
    temp.mkdir()
    state = SimpleNamespace(
        home=home, temp=temp, runs=0, execs=[], intercept=lambda script: None
    )

    def run(cmd, **_kwargs):
        stdout = ""
        if cmd[1] == "run":
            state.runs += 1
            stdout = f"container-{state.runs}\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    def docker_exec(cmd, stdin_data=None):
        assert cmd[1] == "exec"
        env = {"PATH": os.environ["PATH"], "HOME": str(home)}
        for flag, value in zip(cmd, cmd[1:]):
            if flag == "-e":
                name, _, env[name] = value.partition("=")
        script = cmd[-1]
        state.execs.append(script)
        replacement = state.intercept(script)
        if isinstance(replacement, _FinishedExec):
            return replacement
        return _popen_bash(["bash", "-c", replacement or script], stdin_data, env=env)

    monkeypatch.setattr(docker_env, "_cgroup_limits_ok", True)
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_ensure_docker_available", lambda: None)
    monkeypatch.setattr(docker_env, "docker_endpoint_is_remote", lambda _exe: False)
    monkeypatch.setattr(docker_env.subprocess, "run", run)
    monkeypatch.setattr(docker_env, "_popen_bash", docker_exec)
    monkeypatch.setattr(docker_env.DockerEnvironment, "get_temp_dir", lambda self: str(temp))
    # raising=False: the base commit has no such constant.
    monkeypatch.setattr(docker_env, "_SANDBOX_TMPDIR", str(home / ".hermes-tmp"), raising=False)

    def create(**kwargs):
        options = {"persistent_filesystem": True, "cwd": str(home), "timeout": 30, **kwargs}
        state.env = docker_env.DockerEnvironment(image="python:3.11", **options)
        return state.env

    state.create = create
    yield state
    env = getattr(state, "env", None)
    if env is not None:
        env._container_id = None


@pytest.fixture
def registry(monkeypatch):
    registry = ProcessRegistry()
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr("tools.process_registry.process_registry", registry)
    return registry


@pytest.fixture
def terminal(monkeypatch, registry):
    """Call ``terminal_tool`` against one already-active Docker environment."""

    def call(env, command, **kwargs):
        config = {
            "env_type": "docker", "cwd": env.cwd, "timeout": 30, "host_cwd": None,
            "modal_mode": "auto", "docker_image": "python:3.11", "singularity_image": "",
            "modal_image": "", "daytona_image": "",
        }
        monkeypatch.setattr(terminal_tool, "_active_environments", {"default": env})
        monkeypatch.setattr(terminal_tool, "_last_activity", {"default": 0})
        monkeypatch.setattr(terminal_tool, "_task_env_overrides", {})
        monkeypatch.setattr(terminal_tool, "_get_env_config", lambda: config)
        monkeypatch.setattr(terminal_tool, "_start_cleanup_thread", lambda: None)
        monkeypatch.setattr(
            terminal_tool, "_check_all_guards", lambda *a, **k: {"approved": True}
        )
        return json.loads(terminal_tool.terminal_tool(command=command, **kwargs))

    return call


@pytest.fixture
def run_code(monkeypatch):
    def call(env, code):
        monkeypatch.setattr(
            code_execution_tool, "_get_or_create_env", lambda _task: (env, "docker")
        )
        monkeypatch.setattr(
            code_execution_tool, "_load_config", lambda: {"timeout": 30, "max_tool_calls": 5}
        )
        return json.loads(code_execution_tool._execute_remote(code, "default", ["web_search"]))

    return call


def _disk_full_for(filename):
    """Writing *filename* hits ENOSPC and leaves a 0-byte file, as tmpfs does."""

    def intercept(script):
        match = re.search(rf"\S*/{re.escape(filename)}(?=\W)", script)
        if match and "base64 -d" in script:
            return f": > {match[0]}\n" + script.replace(match[0], "/dev/full")
        return None

    return intercept


# ── #809: temporary files belong on the persistent disk, not in the 512 MiB /tmp ──


def test_temporary_files_use_the_persistent_home(sandbox):
    env = sandbox.create()

    result = env.execute("python3 -c 'import tempfile; print(tempfile.gettempdir())'; mktemp")

    default_dir, created = result["output"].split()
    assert default_dir == str(sandbox.home / ".hermes-tmp")
    assert created.startswith(default_dir + "/")


def test_temporary_directory_is_restored_after_removal(sandbox):
    env = sandbox.create()
    env.execute("rm -rf \"$TMPDIR\"")

    result = env.execute("mktemp")

    assert result["returncode"] == 0
    assert result["output"].startswith(str(sandbox.home / ".hermes-tmp"))


def test_configured_tmpdir_is_kept(sandbox, tmp_path):
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    env = sandbox.create(env={"TMPDIR": str(chosen)})

    assert env.execute('echo "$TMPDIR"')["output"].strip() == str(chosen)


def test_unusable_home_falls_back_to_default_tmp(sandbox, monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setattr(docker_env, "_SANDBOX_TMPDIR", str(blocker / "tmp"), raising=False)
    env = sandbox.create()

    result = env.execute('echo "[${TMPDIR-unset}]"')

    assert result["output"].strip() == "[unset]"


def test_ephemeral_sandbox_keeps_default_tmp(sandbox):
    env = sandbox.create(persistent_filesystem=False)

    assert env.execute('echo "[${TMPDIR-unset}]"')["output"].strip() == "[unset]"


def test_session_start_keeps_recent_temporary_files(sandbox):
    """Unpacked wheels carry old mtimes, so age is judged by change time."""
    fresh = sandbox.home / ".hermes-tmp" / "pip" / "module.py"
    fresh.parent.mkdir(parents=True)
    fresh.write_text("x = 1\n", encoding="utf-8")
    os.utime(fresh, (0, 0))

    sandbox.create()
    time.sleep(1)

    assert fresh.read_text(encoding="utf-8") == "x = 1\n"


def test_full_disk_hint_separates_temp_space_from_destination():
    pip_output = "Installing collected packages: phonenumbers\n" + "." * 9000 + (
        "\nERROR: Could not install packages due to an OSError: "
        "[Errno 28] No space left on device\n"
    )

    hint = annotate_failure("pip install --target /root/project phonenumbers", 1, pip_output)

    assert "df -h" in hint
    assert "TMPDIR" in hint
    assert "not missing" in hint


def test_inotify_limit_is_not_reported_as_a_full_disk():
    hint = annotate_failure("watch", 1, "inotify_add_watch failed: No space left on device")

    assert hint is None


def test_write_file_names_the_full_disk(sandbox):
    env = sandbox.create()
    target = sandbox.temp / "script.py"
    sandbox.intercept = lambda script: (
        script.replace('cat > "$tmp"', "cat > /dev/full") if 'cat > "$tmp"' in script else None
    )

    result = ShellFileOperations(env).write_file(str(target), "print('x')\n")

    assert "No space left on device" in result.error
    assert "df -h" in result.error
    assert not target.exists()


# ── #813 / #816: a script that did not reach the sandbox must not "succeed" ──


def test_execute_code_reports_a_script_that_was_not_written(sandbox, run_code):
    env = sandbox.create()
    sandbox.intercept = _disk_full_for("script.py")

    result = run_code(env, "print('Output verification: one line')")

    assert result["status"] == "error"
    assert "script.py" in result["error"]
    assert "No space left on device" in result["error"]
    assert "did not run" in result["error"]


def test_execute_code_reports_a_tools_module_that_was_not_written(sandbox, run_code):
    env = sandbox.create()
    sandbox.intercept = _disk_full_for("hermes_tools.py")

    result = run_code(env, "from hermes_tools import web_search\nprint('imported')")

    assert result["status"] == "error"
    assert "hermes_tools.py" in result["error"]
    assert "No space left on device" in result["error"]


def test_execute_code_detects_a_short_write_that_exits_zero(sandbox, run_code):
    env = sandbox.create()
    sandbox.intercept = lambda script: (
        script.replace("base64 -d", "base64 -d | head -c 3")
        if "base64 -d" in script and "/script.py" in script else None
    )

    result = run_code(env, "print('Output verification: one line')")

    assert result["status"] == "error"
    assert "3 of" in result["error"]


def test_execute_code_returns_stdout_of_a_plain_print(sandbox, run_code):
    result = run_code(sandbox.create(), "print('Output verification: one line')")

    assert result["status"] == "success"
    assert result["output"].strip() == "Output verification: one line"
    assert result["tool_calls_made"] == 0
    assert result["stdout_bytes_total"] > 0


# ── #537: helpers are used exactly as the tool description says ──


def test_documented_helper_import_works():
    description = code_execution_tool.build_execute_code_schema()["description"]
    documented = re.search(
        r"from hermes_tools import [^`\n]*(?:json_parse|shell_quote|retry)[^`\n]*", description
    )
    assert documented, "the description must show how the helpers are imported"

    result = json.loads(code_execution_tool.execute_code(
        documented[0] + "\n"
        "print(json_parse('{\"a\": 1}')['a'], shell_quote('a b'), retry(lambda: 'done'))\n",
        task_id="documented-helpers",
    ))

    assert result["status"] == "success", result
    assert result["output"].strip() == "1 'a b' done"


# ── #802: background commands run where they were asked to ──


def test_background_command_runs_in_the_requested_workdir(sandbox, terminal, registry, tmp_path):
    workdir = tmp_path / "work dir"
    workdir.mkdir()
    env = sandbox.create()

    started = terminal(env, "pwd -P", background=True, workdir=str(workdir))
    finished = registry.wait(started["session_id"], timeout=20)

    assert finished["exit_code"] == 0
    assert finished["output"].strip() == str(workdir)
    assert env.cwd == str(sandbox.home), "a one-off workdir must not move the shared shell"


def test_background_command_survives_a_removed_shared_cwd(sandbox, registry, tmp_path):
    env = sandbox.create()
    removed = tmp_path / "hermes_exec_gone"
    env.cwd = str(removed)

    session = registry.spawn_via_env(env, "echo started", cwd=str(sandbox.home))
    finished = registry.wait(session.id, timeout=20)

    assert finished["status"] == "exited"
    assert finished["exit_code"] == 0
    assert finished["output"].strip() == "started"


def test_execute_code_does_not_leave_the_shell_in_its_deleted_directory(sandbox, run_code):
    env = sandbox.create()
    seen = []
    execute = env.execute

    def spy(command, *args, **kwargs):
        result = execute(command, *args, **kwargs)
        seen.append(env.cwd)
        return result

    env.execute = spy
    result = run_code(env, "print('ok')")

    assert result["status"] == "success"
    assert not [cwd for cwd in seen if "hermes_exec_" in cwd]


def test_missing_workdir_is_a_launch_failure_that_names_it(sandbox, terminal, tmp_path):
    missing = tmp_path / "hermes_exec_dec8c12ac235"
    marker = tmp_path / "ran"

    result = terminal(
        sandbox.create(), f"touch {marker}", background=True, workdir=str(missing),
        notify_on_complete=True,
    )

    assert result["status"] == "error"
    assert result["exit_code"] != 0
    assert str(missing) in result["error"]
    assert "workdir" in result["error"]
    assert "notify_on_complete" not in result
    assert not marker.exists()


# ── #814: "started" is only said about a process that can be followed ──


def test_unconfirmed_launch_is_reported_and_stays_readable(sandbox, terminal, registry):
    env = sandbox.create()
    sandbox.intercept = lambda script: (
        _FinishedExec("Error response from daemon: exec failed\n", 1)
        if "nohup" in script else None
    )

    result = terminal(env, "python work.py", background=True, notify_on_complete=True)

    assert result["status"] == "error"
    assert result["exit_code"] == 1
    assert result["output"] != "Background process started"
    assert "exec failed" in result["error"]
    log = registry.read_log(result["session_id"])
    assert log["status"] == "exited"
    assert "exec failed" in log["output"]
    assert registry.completion_queue.empty()
    assert not registry.pending_watchers


def test_command_is_not_launched_when_it_cannot_be_tracked(
    sandbox, registry, monkeypatch, tmp_path
):
    marker = tmp_path / "ran"
    env = sandbox.create()
    monkeypatch.setattr(
        "tools.process_registry.uuid.uuid4", lambda: SimpleNamespace(hex="f" * 32)
    )
    (sandbox.temp / f"hermes_bg_proc_{'f' * 12}.pid").symlink_to("/dev/full")

    session = registry.spawn_via_env(env, f"touch {marker}", cwd=str(sandbox.home))
    time.sleep(1)

    assert session.completion_reason == "failed_start"
    assert "No space left on device" in session.output_buffer
    assert not marker.exists()


# ── #542: a detached container is reattached, or explained ──


def test_read_recovers_after_the_container_was_torn_down(sandbox):
    env = sandbox.create()
    target = sandbox.home / "data.json"
    target.write_text('{"a": 1}\n', encoding="utf-8")
    files = ShellFileOperations(env)
    env.cleanup(force_remove=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: files.read_file(str(target)), range(3)))

    assert [result.error for result in results] == [None] * 3
    assert all('{"a": 1}' in result.content for result in results)
    assert sandbox.runs == 2, "parallel reads must share one replacement container"


def test_closed_ephemeral_container_is_explained_not_recreated(sandbox):
    env = sandbox.create(persist_across_processes=False)
    env.cleanup()

    with pytest.raises(EnvironmentConnectionError) as error:
        env.execute("cat /root/data.json")

    assert "nothing ran" in str(error.value).lower()
    assert sandbox.runs == 1


def test_wait_for_a_stuck_teardown_is_bounded(sandbox, monkeypatch):
    env = sandbox.create()
    release = threading.Event()
    monkeypatch.setattr(docker_env, "_REATTACH_TIMEOUT_SECONDS", 0.5, raising=False)
    monkeypatch.setattr(docker_env.subprocess, "run", lambda *a, **k: release.wait(20))
    env.cleanup(force_remove=True)
    started = time.monotonic()
    try:
        with pytest.raises(EnvironmentConnectionError) as error:
            env.execute("cat /root/data.json")
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert 0.4 <= elapsed < 10
    assert "nothing ran" in str(error.value).lower()


# ── #539: a lost gVisor exec session is not the command's exit code ──


def test_lost_exec_is_explained_and_the_command_is_not_repeated(sandbox, terminal):
    env = sandbox.create()
    sandbox.intercept = lambda script: (
        _FinishedExec(WAITPID_EOF, 128) if "deploy.sh" in script else None
    )

    result = terminal(env, "./deploy.sh")

    assert result["exit_code"] == 128
    assert "containerManager.WaitPID" in result["output"]
    assert "lost contact with the sandbox" in result["output"].lower()
    assert "may have" in result["output"]
    assert sum("deploy.sh" in script for script in sandbox.execs) == 1


def test_execute_code_explains_a_lost_exec(sandbox, run_code):
    env = sandbox.create()
    sandbox.intercept = lambda script: (
        _FinishedExec(WAITPID_EOF, 128) if "python3 script.py" in script else None
    )

    result = run_code(env, "print('ok')")

    assert result["status"] == "error"
    assert "lost contact with the sandbox" in result["error"].lower()


def test_read_file_retries_a_lost_exec_once(sandbox):
    env = sandbox.create()
    target = sandbox.home / "data.txt"
    target.write_text("one\ntwo\n", encoding="utf-8")
    lost = []

    def lose_first_of_each(script):
        if "data.txt" in script and script not in lost:
            lost.append(script)
            return _FinishedExec(WAITPID_EOF, 128)
        return None

    sandbox.intercept = lose_first_of_each
    result = ShellFileOperations(env).read_file(str(target))

    assert lost
    assert result.error is None
    assert "one" in result.content and "two" in result.content
    assert result.total_lines == 2


def test_read_file_stops_after_one_retry(sandbox):
    env = sandbox.create()
    target = sandbox.home / "data.txt"
    target.write_text("one\n", encoding="utf-8")
    sandbox.execs.clear()
    sandbox.intercept = lambda script: (
        _FinishedExec(WAITPID_EOF, 128) if "data.txt" in script else None
    )

    result = ShellFileOperations(env).read_file(str(target))

    assert "could not be read right now" in result.error
    assert "lost contact with the sandbox" in result.error.lower()
    assert sum("data.txt" in script for script in sandbox.execs) == 2


def test_write_file_is_not_retried_after_a_lost_exec(sandbox):
    env = sandbox.create()
    sandbox.intercept = lambda script: (
        _FinishedExec(WAITPID_EOF, 128) if 'cat > "$tmp"' in script else None
    )

    result = ShellFileOperations(env).write_file(str(sandbox.home / "out.txt"), "x\n")

    assert "lost contact with the sandbox" in result.error.lower()
    assert sum('cat > "$tmp"' in script for script in sandbox.execs) == 1


def test_ordinary_exit_128_keeps_its_meaning(sandbox):
    env = sandbox.create()
    log = sandbox.home / "agent.log"
    log.write_text(WAITPID_EOF, encoding="utf-8")

    result = env.execute(f"cat {log}; (exit 128)")

    assert result["returncode"] == 128
    assert "lost contact" not in result["output"].lower()
