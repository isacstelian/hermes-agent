import hashlib
import json
import logging
import os
import shlex
from io import BytesIO, StringIO
from pathlib import Path
import subprocess
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from tools.environments import docker as docker_env


def _mock_subprocess_run(monkeypatch):
    """Mock subprocess.run to intercept docker run -d and docker version calls.

    Returns a list of captured (cmd, kwargs) tuples for inspection.

    Pre-seeds the cgroup-limit probe cache to ``True`` so the throwaway probe
    container (a ``docker run ... sleep 0``) does not run and pollute the
    captured call list — these tests inspect the real sandbox-start ``run``.
    Tests that exercise the probe itself live in test_docker_cgroup_limits.py.
    """
    docker_env._cgroup_limits_ok = True
    calls = []

    def _run(cmd, **kwargs):
        calls.append((list(cmd) if isinstance(cmd, list) else cmd, kwargs))
        if isinstance(cmd, list) and len(cmd) >= 2:
            if cmd[1] == "version":
                return subprocess.CompletedProcess(cmd, 0, stdout="Docker version", stderr="")
            if cmd[1] == "run":
                return subprocess.CompletedProcess(cmd, 0, stdout="fake-container-id\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    return calls


def _make_dummy_env(**kwargs):
    """Helper to construct DockerEnvironment with minimal required args."""
    return docker_env.DockerEnvironment(
        image=kwargs.get("image", "python:3.11"),
        cwd=kwargs.get("cwd", "/root"),
        timeout=kwargs.get("timeout", 60),
        cpu=kwargs.get("cpu", 0),
        memory=kwargs.get("memory", 0),
        disk=kwargs.get("disk", 0),
        persistent_filesystem=kwargs.get("persistent_filesystem", False),
        task_id=kwargs.get("task_id", "test-task"),
        volumes=kwargs.get("volumes", []),
        forward_env=kwargs.get("forward_env"),
        network=kwargs.get("network", True),
        host_cwd=kwargs.get("host_cwd"),
        auto_mount_cwd=kwargs.get("auto_mount_cwd", False),
        env=kwargs.get("env"),
        run_as_host_user=kwargs.get("run_as_host_user", False),
        extra_args=kwargs.get("extra_args", []),
        persist_across_processes=kwargs.get("persist_across_processes", True),
        shm_size=kwargs.get("shm_size", docker_env._DEFAULT_SHM_SIZE),
    )


def test_ensure_docker_available_logs_and_raises_when_not_found(monkeypatch, caplog):
    """When docker cannot be found, raise a clear error before container setup."""

    monkeypatch.setattr(docker_env, "find_docker", lambda: None)
    monkeypatch.setattr(
        docker_env.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("subprocess.run should not be called when docker is missing"),
    )

    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError) as excinfo:
            _make_dummy_env()

    assert "Docker executable not found in PATH or known install locations" in str(excinfo.value)
    assert any(
        "no docker executable was found in PATH or known install locations"
        in record.getMessage()
        for record in caplog.records
    )


def test_auto_mount_host_cwd_adds_volume(monkeypatch, tmp_path):
    """Opt-in docker cwd mounting should bind the host cwd to /workspace."""
    project_dir = tmp_path / "my-project"
    project_dir.mkdir()

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(
        cwd="/workspace",
        host_cwd=str(project_dir),
        auto_mount_cwd=True,
    )

    # Find the docker run call and check its args
    run_calls = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert run_calls, "docker run should have been called"
    run_args_str = " ".join(run_calls[0][0])
    assert f"{project_dir}:/workspace" in run_args_str


def test_non_persistent_cleanup_removes_container(monkeypatch):
    """When persist_across_processes=false, cleanup() must docker stop AND
    docker rm so containers don't leak across hermes processes.

    Updated for issue #20561: the previous implementation used fire-and-forget
    ``subprocess.Popen("... &", shell=True)`` which raced with parent exit;
    the new implementation uses ``subprocess.run`` on a daemon thread with
    bounded timeouts. See test_cleanup_with_persist_disabled_stops_and_rms
    for the full behavior contract.
    """
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    _mock_subprocess_run(monkeypatch)
    # Run the worker thread synchronously so assertions can observe its work.
    import threading
    monkeypatch.setattr(threading, "Thread", _FakeThread)

    env = docker_env.DockerEnvironment(
        image="python:3.11", cwd="/root", timeout=60,
        task_id="ephemeral-task", persistent_filesystem=False,
        persist_across_processes=False,
    )
    container_id = env._container_id
    assert container_id

    # Capture cleanup-time docker calls (everything before this was init).
    cleanup_calls = []
    real_run = docker_env.subprocess.run

    def _capture(cmd, **kw):
        cleanup_calls.append((list(cmd) if isinstance(cmd, list) else cmd, kw))
        return real_run(cmd, **kw)

    monkeypatch.setattr(docker_env.subprocess, "run", _capture)
    env.cleanup()

    stops = [c for c in cleanup_calls if isinstance(c[0], list) and c[0][1:2] == ["stop"]]
    assert stops, f"cleanup() should docker stop {container_id}; got {cleanup_calls}"


class _FakePopen:
    def __init__(self, cmd, **kwargs):
        self.cmd = cmd
        self.kwargs = kwargs
        self.stdout = StringIO("")
        self.stdin = None
        self.returncode = 0

    def poll(self):
        return self.returncode


def _make_execute_only_env(forward_env=None):
    env = docker_env.DockerEnvironment.__new__(docker_env.DockerEnvironment)
    env.cwd = "/root"
    env.timeout = 60
    env._forward_env = forward_env or []
    env._env = {}
    env._prepare_command = lambda command: (command, None)
    env._timeout_result = lambda timeout: {"output": f"timed out after {timeout}", "returncode": 124}
    env._container_id = "test-container"
    env._docker_exe = "/usr/bin/docker"
    # Base class attributes needed by unified execute()
    env._session_id = "test123"
    env._snapshot_path = "/tmp/hermes-snap-test123.sh"
    env._cwd_file = "/tmp/hermes-cwd-test123.txt"
    env._cwd_marker = "__HERMES_CWD_test123__"
    env._snapshot_ready = True
    env._last_sync_time = None
    env._init_env_args = []
    return env


def test_init_env_args_uses_hermes_dotenv_for_allowlisted_env(monkeypatch):
    """_build_init_env_args picks up forwarded env vars from .env file at init time."""
    # Use a var that is NOT in _HERMES_PROVIDER_ENV_BLOCKLIST (GITHUB_TOKEN
    # is in the copilot provider's api_key_env_vars and gets stripped).
    env = _make_execute_only_env(["DATABASE_URL"])

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(docker_env, "_load_hermes_env_vars", lambda: {"DATABASE_URL": "value_from_dotenv"})

    args = env._build_init_env_args()
    args_str = " ".join(args)

    assert "DATABASE_URL=value_from_dotenv" in args_str


def test_init_env_args_prefers_shell_env_over_hermes_dotenv(monkeypatch):
    """Shell env vars take priority over .env file values in init env args."""
    env = _make_execute_only_env(["DATABASE_URL"])

    monkeypatch.setenv("DATABASE_URL", "value_from_shell")
    monkeypatch.setattr(docker_env, "_load_hermes_env_vars", lambda: {"DATABASE_URL": "value_from_dotenv"})

    args = env._build_init_env_args()
    args_str = " ".join(args)

    assert "DATABASE_URL=value_from_shell" in args_str
    assert "value_from_dotenv" not in args_str


def test_init_env_args_uses_hermes_dotenv_for_empty_shell_env(monkeypatch):
    """A transient empty-string in the live env must fall back to .env, not win.

    Regression: the disk fallback used to fire only on `value is None`, so a
    present-but-empty `MY_SECRET=""` skipped it and was forwarded as `-e
    MY_SECRET=`, clobbering the correct value sitting in ~/.hermes/.env.
    """
    env = _make_execute_only_env(["MY_SECRET"])

    monkeypatch.setenv("MY_SECRET", "")
    monkeypatch.setattr(docker_env, "_load_hermes_env_vars", lambda: {"MY_SECRET": "value_from_dotenv"})

    args = env._build_init_env_args()

    # Assert on the resolved value, not the printed -e flag: the disk value
    # must win and a blank "MY_SECRET=" flag must never be emitted.
    assert "MY_SECRET=value_from_dotenv" in args
    assert "MY_SECRET=" not in args


def test_init_env_args_uses_active_profile_for_forwarded_env(monkeypatch):
    """Docker forwarding must resolve the routed profile's secret scope."""
    from agent import secret_scope as ss

    env = _make_execute_only_env(forward_env=["SERVICE_TOKEN"])
    monkeypatch.setenv("SERVICE_TOKEN", "token-for-default")
    monkeypatch.setattr(docker_env, "_load_hermes_env_vars", lambda: {})
    ss.set_multiplex_active(True)
    token = ss.set_secret_scope({"SERVICE_TOKEN": "token-for-routed-profile"})
    try:
        args = env._build_init_env_args()
    finally:
        ss.reset_secret_scope(token)
        ss.set_multiplex_active(False)

    assert "SERVICE_TOKEN=token-for-routed-profile" in args
    assert "SERVICE_TOKEN=token-for-default" not in args


def test_init_env_args_omits_missing_scoped_forwarded_env(monkeypatch):
    """A missing routed secret must not reintroduce the process env value."""
    from agent import secret_scope as ss

    env = _make_execute_only_env(forward_env=["SERVICE_TOKEN"])
    monkeypatch.setenv("SERVICE_TOKEN", "token-for-default")
    monkeypatch.setattr(docker_env, "_load_hermes_env_vars", lambda: {})
    ss.set_multiplex_active(True)
    token = ss.set_secret_scope({})
    try:
        args = env._build_init_env_args()
    finally:
        ss.reset_secret_scope(token)
        ss.set_multiplex_active(False)

    assert "SERVICE_TOKEN=token-for-default" not in args
    assert "SERVICE_TOKEN" not in args


def test_runtime_exec_tracks_scope_and_clears_missing_value(monkeypatch):
    """Shared Docker containers must refresh and clear profile-scoped values."""
    from agent import secret_scope as ss

    env = _make_execute_only_env(forward_env=["SERVICE_TOKEN"])
    monkeypatch.setenv("SERVICE_TOKEN", "token-for-default")
    monkeypatch.setattr(docker_env, "_load_hermes_env_vars", lambda: {})
    calls = []
    monkeypatch.setattr(
        docker_env,
        "_popen_bash",
        lambda cmd, stdin_data=None: calls.append((cmd, stdin_data)) or object(),
    )
    ss.set_multiplex_active(True)
    token = ss.set_secret_scope({"SERVICE_TOKEN": "token-for-profile-a"})
    try:
        env._run_bash("printf '%s' \"$SERVICE_TOKEN\"")
    finally:
        ss.reset_secret_scope(token)

    token = ss.set_secret_scope({})
    try:
        env._run_bash("printf '%s' \"${SERVICE_TOKEN-unset}\"")
    finally:
        ss.reset_secret_scope(token)
        ss.set_multiplex_active(False)

    first_cmd = calls[0][0]
    assert "SERVICE_TOKEN=token-for-profile-a" in first_cmd
    second_cmd = calls[1][0]
    assert "SERVICE_TOKEN=token-for-profile-a" not in second_cmd
    assert "unset SERVICE_TOKEN" in second_cmd[-1]


def test_wrapped_exec_scopes_explicit_forward_env_across_profiles(monkeypatch, tmp_path):
    """The shared snapshot must not resurrect an explicit forward-only value."""
    from agent import secret_scope as ss

    env = _make_execute_only_env(forward_env=["EXPLICIT_TOKEN"])
    env.cwd = str(tmp_path)
    env._snapshot_path = str(tmp_path / "snapshot.sh")
    env._cwd_file = str(tmp_path / "cwd.txt")
    env._snapshot_passthrough_names = set()
    (tmp_path / "snapshot.sh").write_text(
        "export EXPLICIT_TOKEN=stale-from-previous-profile\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EXPLICIT_TOKEN", "token-for-default")
    monkeypatch.setattr(docker_env, "_load_hermes_env_vars", lambda: {})

    def _run_fake_docker_exec(cmd, stdin_data=None):
        """Execute the generated docker exec command in a real local bash."""
        container_index = cmd.index(env._container_id)
        child_env = os.environ.copy()
        index = 2
        while index < container_index:
            assert cmd[index] == "-e"
            key, value = cmd[index + 1].split("=", 1)
            child_env[key] = value
            index += 2
        assert cmd[container_index + 1 : container_index + 3] == ["bash", "-c"]
        return subprocess.Popen(
            ["bash", "-c", cmd[container_index + 3]],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
        )

    monkeypatch.setattr(docker_env, "_popen_bash", _run_fake_docker_exec)
    ss.set_multiplex_active(True)

    try:
        for scope, expected in (
            ({"EXPLICIT_TOKEN": "token-for-profile-a"}, "token-for-profile-a"),
            ({"EXPLICIT_TOKEN": "token-for-profile-b"}, "token-for-profile-b"),
            ({}, "unset"),
        ):
            scope_token = ss.set_secret_scope(scope)
            try:
                result = env.execute("printf '%s' \"${EXPLICIT_TOKEN-unset}\"")
            finally:
                ss.reset_secret_scope(scope_token)

            assert result["returncode"] == 0
            assert result["output"] == expected
            assert "EXPLICIT_TOKEN=" not in (
                tmp_path / "snapshot.sh"
            ).read_text(encoding="utf-8")
    finally:
        ss.set_multiplex_active(False)


# ── docker_env tests ──────────────────────────────────────────────


def test_docker_env_appears_in_run_command(monkeypatch):
    """Explicit docker_env values should be passed via -e at docker run time."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(env={"SSH_AUTH_SOCK": "/run/user/1000/ssh-agent.sock", "GNUPGHOME": "/root/.gnupg"})

    run_calls = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert run_calls, "docker run should have been called"
    run_args = run_calls[0][0]
    run_args_str = " ".join(run_args)
    assert "SSH_AUTH_SOCK=/run/user/1000/ssh-agent.sock" in run_args_str
    assert "GNUPGHOME=/root/.gnupg" in run_args_str


def _node_options_from_run(calls):
    run_calls = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert run_calls, "docker run should have been called"
    args = run_calls[0][0]
    for i, a in enumerate(args):
        if a == "-e" and i + 1 < len(args) and args[i + 1].startswith("NODE_OPTIONS="):
            return args[i + 1].split("=", 1)[1]
    return None


def test_egress_node_options_overrides_conflicting_ca_flag(monkeypatch):
    """maxpetrusenko P1: a conflicting docker_env NODE_OPTIONS CA-mode flag
    (--use-bundled-ca) must be replaced by the egress-required --use-openssl-ca,
    not left to survive alongside it (final Node trust would depend on order)."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(
        docker_env, "_egress_proxy_args_for_docker",
        lambda: ([], {"_HERMES_EGRESS_NODE_OPTIONS_APPEND": "--use-openssl-ca"}, []),
    )
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(env={"NODE_OPTIONS": "--max-old-space-size=8192 --use-bundled-ca"})

    node_opts = (_node_options_from_run(calls) or "").split()
    assert "--use-openssl-ca" in node_opts, "egress CA flag must be present"
    assert "--use-bundled-ca" not in node_opts, "conflicting CA flag must be stripped"
    # Operator's unrelated tuning must be preserved.
    assert "--max-old-space-size=8192" in node_opts


def test_forward_env_overrides_docker_env_in_init_args(monkeypatch):
    """docker_forward_env should override docker_env for the same key."""
    env = _make_execute_only_env(forward_env=["MY_KEY"])
    env._env = {"MY_KEY": "static_value"}

    monkeypatch.setenv("MY_KEY", "dynamic_value")
    monkeypatch.setattr(docker_env, "_load_hermes_env_vars", lambda: {})

    args = env._build_init_env_args()
    args_str = " ".join(args)

    assert "MY_KEY=dynamic_value" in args_str
    assert "MY_KEY=static_value" not in args_str


def test_normalize_env_dict_filters_invalid_keys():
    """_normalize_env_dict should reject invalid variable names."""
    result = docker_env._normalize_env_dict({
        "VALID_KEY": "ok",
        "123bad": "rejected",
        "": "rejected",
        "also valid": "rejected",  # spaces invalid
        "GOOD": "ok",
    })
    assert result == {"VALID_KEY": "ok", "GOOD": "ok"}


def test_security_args_include_setuid_setgid_for_privdrop(monkeypatch):
    """The default (run_as_host_user=False) invocation must include SETUID and
    SETGID caps so the image's init can drop from root to a non-root user
    (e.g. via ``s6-setuidgid`` in the bundled Hermes image, or ``gosu``/``su``
    in user-provided images).

    Without these caps the privilege-drop helper fails with
    ``operation not permitted`` and the container exits immediately (exit 1)
    before running any work.

    ``no-new-privileges`` is kept, so the dropped process still cannot
    escalate back to root after the drop — the drop is a one-way transition
    performed before the ``no_new_privs`` bit is enforced on the exec boundary.
    """
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env()

    run_calls = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert run_calls, "docker run should have been called"
    run_args = run_calls[0][0]

    added = {
        run_args[i + 1]
        for i, flag in enumerate(run_args[:-1])
        if flag == "--cap-add"
    }
    assert "SETUID" in added, "SETUID cap missing — image privilege-drop will fail"
    assert "SETGID" in added, "SETGID cap missing — image privilege-drop will fail"


# ── run_as_host_user tests ────────────────────────────────────────


def test_run_as_host_user_passes_uid_gid(monkeypatch):
    """With run_as_host_user=True, --user <uid>:<gid> is added to docker run."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env.os, "getuid", lambda: 1234, raising=False)
    monkeypatch.setattr(docker_env.os, "getgid", lambda: 5678, raising=False)
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(run_as_host_user=True)

    run_calls = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert run_calls, "docker run should have been called"
    run_args = run_calls[0][0]

    # --user must be present and must be paired with "1234:5678"
    assert "--user" in run_args, f"--user flag missing from docker run args: {run_args}"
    idx = run_args.index("--user")
    assert run_args[idx + 1] == "1234:5678", (
        f"expected --user 1234:5678, got --user {run_args[idx + 1]}"
    )


def test_run_as_host_user_drops_setuid_setgid_caps(monkeypatch):
    """When --user is passed, the container already starts unprivileged and
    never needs a privilege drop, so SETUID/SETGID caps are omitted for a
    tighter security posture."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env.os, "getuid", lambda: 1000, raising=False)
    monkeypatch.setattr(docker_env.os, "getgid", lambda: 1000, raising=False)
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(run_as_host_user=True)

    run_calls = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    run_args = run_calls[0][0]

    added = {
        run_args[i + 1]
        for i, flag in enumerate(run_args[:-1])
        if flag == "--cap-add"
    }
    assert "SETUID" not in added, (
        "SETUID cap should be dropped when running as host user — no privilege drop is needed"
    )
    assert "SETGID" not in added, (
        "SETGID cap should be dropped when running as host user — no privilege drop is needed"
    )
    # Core non-privilege-drop caps must still be there (pip/npm/apt need them).
    assert "DAC_OVERRIDE" in added
    assert "CHOWN" in added
    assert "FOWNER" in added


# ── Docker labels (issue #20561) ──────────────────────────────────


def _run_args_from_calls(calls):
    """Pull the argv list passed to the first ``docker run`` invocation."""
    run_calls = [
        c for c in calls
        if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"
    ]
    assert run_calls, "docker run should have been called"
    return run_calls[0][0]


def _labels_in_run_args(run_args):
    """Return the set of ``key=value`` strings passed via ``--label``."""
    return {
        run_args[i + 1]
        for i, flag in enumerate(run_args[:-1])
        if flag == "--label"
    }


def test_run_command_tags_hermes_agent_label(monkeypatch):
    """Every container hermes-agent starts must carry the hermes-agent=1 label
    so the orphan reaper (and external operators) can identify them with a
    single ``docker ps --filter label=hermes-agent=1`` call. Regression test
    for issue #20561 — without the label there is no global sweep target."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(task_id="my-task")

    labels = _labels_in_run_args(_run_args_from_calls(calls))
    assert "hermes-agent=1" in labels, (
        f"hermes-agent=1 label missing; got labels: {sorted(labels)}"
    )


def test_label_sanitizer_rejects_invalid_characters():
    """Docker label values must be alnum + ``_.-`` and ≤63 chars. Profile or
    task names containing slashes, colons, or unicode would otherwise emit
    invalid labels that round-trip badly through ``docker ps --filter``."""
    assert docker_env._sanitize_label_value("plain-name_1.0") == "plain-name_1.0"
    assert docker_env._sanitize_label_value("with/slash") == "with_slash"
    assert docker_env._sanitize_label_value("with:colon") == "with_colon"
    assert docker_env._sanitize_label_value("emoji-😀-here") == "emoji-_-here"
    # Empty / non-string inputs must collapse to a queryable token, not "".
    assert docker_env._sanitize_label_value("") == "unknown"
    assert docker_env._sanitize_label_value(None) == "unknown"  # type: ignore[arg-type]
    # >63 chars must truncate, not error.
    long_value = "x" * 100
    assert len(docker_env._sanitize_label_value(long_value)) == 63


def test_identity_labels_do_not_collapse_sanitized_task_or_profile_names(
    monkeypatch,
):
    assert docker_env._sanitize_label_value("session/tenant") == "session_tenant"
    assert docker_env._sanitize_label_value("session_tenant") == "session_tenant"
    assert (
        docker_env._identity_label_value("session/tenant")
        != docker_env._identity_label_value("session_tenant")
    )

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    monkeypatch.setattr(
        docker_env, "_get_active_profile_name", lambda: "board/profile"
    )
    env = _make_dummy_env(task_id="session/tenant", persist_across_processes=False)
    calls.clear()

    env._remove_stale_config_containers(
        env._labels["hermes-task-id"],
        env._labels["hermes-profile"],
        env._labels[docker_env._EGRESS_LABEL_KEY],
        env._labels[docker_env._MOUNTS_LABEL_KEY],
    )

    ps_cmd = next(cmd for cmd, _ in calls if cmd[1:3] == ["ps", "-a"])
    assert "label=hermes-task-id=session_tenant" in ps_cmd
    assert "label=hermes-profile=board_profile" in ps_cmd
    rendered = " ".join(ps_cmd)
    assert docker_env._TASK_KEY_LABEL_KEY in rendered
    assert docker_env._PROFILE_KEY_LABEL_KEY in rendered


def test_run_command_sanitizes_unsafe_task_id(monkeypatch):
    """A task_id containing characters Docker rejects in label values must be
    sanitized before reaching ``docker run --label``; otherwise the daemon
    refuses the run with an inscrutable error and the agent's first command
    blows up."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(task_id="task/with:weird*chars")

    labels = _labels_in_run_args(_run_args_from_calls(calls))
    # Each non-OK character becomes an underscore; the safe chars survive.
    assert "hermes-task-id=task_with_weird_chars" in labels, (
        f"sanitized task-id label missing; got: {sorted(labels)}"
    )


def test_labels_attribute_populated_after_init(monkeypatch):
    """``self._labels`` must be set to the same key/value pairs that went onto
    docker run, so subsequent reuse / reaper paths can match without re-running
    the sanitizer or re-importing the profile module."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    _mock_subprocess_run(monkeypatch)

    env = _make_dummy_env(task_id="abc")

    assert env._labels == {
        "hermes-agent": "1",
        "hermes-task-id": "abc",
        "hermes-profile": "default",
        "hermes-task-key": docker_env._identity_label_value("abc"),
        "hermes-profile-key": docker_env._identity_label_value("default"),
        "hermes-egress": "off",
        "hermes-mounts": env._labels["hermes-mounts"],
    }
    assert len(env._labels["hermes-mounts"]) == 16


def test_remote_daemon_omits_local_auto_mounts(monkeypatch, tmp_path):
    credential = tmp_path / "auth.json"
    credential.write_text("{}")
    skills = tmp_path / "skills"
    skills.mkdir()
    cache = tmp_path / "documents"
    cache.mkdir()

    monkeypatch.setenv("DOCKER_HOST", "ssh://sandbox-vps")
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    staged = []
    monkeypatch.setattr(
        docker_env.DockerEnvironment,
        "_stage_remote_auto_inputs",
        lambda self: staged.append(self.container_generation),
    )
    monkeypatch.setattr(
        "tools.credential_files.get_credential_file_mounts",
        lambda: [{"host_path": str(credential), "container_path": "/root/.hermes/auth.json"}],
    )
    monkeypatch.setattr(
        "tools.credential_files.get_skills_directory_mount",
        lambda: [{"host_path": str(skills), "container_path": "/root/.hermes/skills"}],
    )
    monkeypatch.setattr(
        "tools.credential_files.get_cache_directory_mounts",
        lambda: [{"host_path": str(cache), "container_path": "/root/.hermes/cache/documents"}],
    )
    calls = _mock_subprocess_run(monkeypatch)

    env = _make_dummy_env(volumes=["board-output:/output"])

    run_cmd = next(cmd for cmd, _ in calls if cmd[1:2] == ["run"])
    rendered = " ".join(run_cmd)
    assert env.remote_endpoint is True
    assert str(credential) not in rendered
    assert str(skills) not in rendered
    assert str(cache) not in rendered
    assert "board-output:/output" in rendered
    assert staged == [1]


def test_remote_persistent_sandbox_uses_daemon_named_volumes(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "ssh://sandbox-vps")
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(
        docker_env.DockerEnvironment, "_stage_remote_auto_inputs", lambda self: None
    )
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(persistent_filesystem=True, task_id="board-session")

    run_cmd = next(cmd for cmd, _ in calls if cmd[1:2] == ["run"])
    rendered = " ".join(run_cmd)
    assert "type=volume,source=hermes-home-" in rendered
    assert "type=volume,source=hermes-workspace-" in rendered
    assert ".hermes/sandboxes" not in rendered


def test_remote_named_volumes_are_profile_scoped(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "ssh://sandbox-vps")
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(
        docker_env.DockerEnvironment, "_stage_remote_auto_inputs", lambda self: None
    )
    profile = ["profile-a"]
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: profile[0])
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(persistent_filesystem=True, task_id="default")
    profile[0] = "profile-b"
    _make_dummy_env(persistent_filesystem=True, task_id="default")

    runs = [cmd for cmd, _ in calls if cmd[1:2] == ["run"]]
    first_mounts = {runs[0][i + 1] for i, token in enumerate(runs[0]) if token == "--mount"}
    second_mounts = {runs[1][i + 1] for i, token in enumerate(runs[1]) if token == "--mount"}
    assert first_mounts.isdisjoint(second_mounts)


def test_remote_named_volumes_do_not_run_as_host_uid(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "ssh://sandbox-vps")
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(
        docker_env.DockerEnvironment, "_stage_remote_auto_inputs", lambda self: None
    )
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(persistent_filesystem=True, run_as_host_user=True)

    run_cmd = next(cmd for cmd, _ in calls if cmd[1:2] == ["run"])
    assert "--user" not in run_cmd


def test_remote_daemon_rejects_user_host_bind(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "ssh://sandbox-vps")
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    _mock_subprocess_run(monkeypatch)

    with pytest.raises(RuntimeError, match="daemon is remote"):
        _make_dummy_env(volumes=["/tmp/reports:/reports"])


def test_remote_daemon_rejects_extra_arg_bind(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "ssh://sandbox-vps")
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    _mock_subprocess_run(monkeypatch)

    with pytest.raises(RuntimeError, match="daemon is remote"):
        _make_dummy_env(extra_args=[
            "--mount", "type=bind,source=/tmp/reports,target=/reports",
        ])


def test_remote_auto_inputs_use_verified_artifact_bridge(monkeypatch, tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    process_home = tmp_path / "process-profile"
    profile_home = tmp_path / "scoped-profile"
    monkeypatch.setenv("HERMES_HOME", str(process_home))
    credential = tmp_path / "token.json"
    credential.write_bytes(b'{"token":"scoped"}')
    skill = tmp_path / "skills" / "report" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("# Report")
    pushed = []

    monkeypatch.setattr(
        "tools.credential_files.get_credential_file_mounts",
        lambda: [{
            "host_path": str(credential),
            "container_path": "/root/.hermes/token.json",
        }],
    )
    monkeypatch.setattr(
        "tools.credential_files.get_skills_directory_mount",
        lambda: [{
            "host_path": str(skill.parents[1]),
            "container_path": "/root/.hermes/skills",
        }],
    )

    class _Bridge:
        def __init__(self, env, **kwargs):
            assert env is remote_env
            assert kwargs["cache_dir"] == profile_home / "cache" / "artifact-bridge"
            assert kwargs["host_roots"]
            assert kwargs["container_roots"]

        def push(self, host_path, container_path):
            pushed.append((str(host_path), container_path))

        def push_tree(self, host_path, container_path):
            pushed.append((str(host_path), container_path))

    monkeypatch.setattr("tools.environments.artifact_bridge.ArtifactBridge", _Bridge)
    remote_env = docker_env.DockerEnvironment.__new__(docker_env.DockerEnvironment)
    remote_env._remote_endpoint = True

    token = set_hermes_home_override(profile_home)
    try:
        remote_env._stage_remote_auto_inputs()
    finally:
        reset_hermes_home_override(token)

    assert pushed == [
        (str(credential), "/root/.hermes/token.json"),
        (str(skill.parents[1]), "/root/.hermes/skills"),
    ]


def test_remote_auto_inputs_stage_from_read_only_source_directory(monkeypatch, tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    profile_home = tmp_path / "profile"
    source_dir = tmp_path / "read-only-skill"
    source_dir.mkdir()
    skill = source_dir / "SKILL.md"
    skill.write_text("# Read only")

    monkeypatch.setattr(
        "tools.credential_files.get_credential_file_mounts", lambda: []
    )
    monkeypatch.setattr(
        "tools.credential_files.get_skills_directory_mount",
        lambda: [{
            "host_path": str(source_dir),
            "container_path": "/root/.hermes/skills/read-only",
        }],
    )

    files = {}
    remote_env = docker_env.DockerEnvironment.__new__(docker_env.DockerEnvironment)
    remote_env._remote_endpoint = True
    remote_env._container_generation = 1
    remote_env.fetch_realpath = lambda path: path
    remote_env.fetch_file_metadata = lambda path: (
        (len(files[path]), hashlib.sha256(files[path]).hexdigest())
        if path in files else None
    )
    remote_env.fetch_file_metadata_many = lambda paths: {
        path: remote_env.fetch_file_metadata(path) for path in paths
    }
    remote_env.put_file = lambda source, destination: files.__setitem__(
        destination, Path(source).read_bytes()
    )

    def put_archive(source, destination):
        with tarfile.open(source, "r") as archive:
            for member in archive.getmembers():
                if member.isfile():
                    payload = archive.extractfile(member)
                    assert payload is not None
                    files[f"{destination}/{member.name}"] = payload.read()

    remote_env.put_archive = put_archive

    def publish_directory_atomic(source, destination):
        staged = {
            destination + path.removeprefix(source): payload
            for path, payload in list(files.items())
            if path == source or path.startswith(source + "/")
        }
        for path in list(files):
            if path == source or path.startswith(source + "/"):
                files.pop(path, None)
        files.update(staged)
        return False

    remote_env.publish_directory_atomic = publish_directory_atomic

    def execute(command, **_kwargs):
        if command.startswith("mkdir -p -- "):
            return {"returncode": 0, "output": ""}
        if command.startswith("mkdir -m 700 -- "):
            return {"returncode": 0, "output": ""}
        if command.startswith("mv -f -- "):
            source, destination = command.removeprefix("mv -f -- ").split(" ", 1)
            files[destination] = files.pop(source)
            return {"returncode": 0, "output": ""}
        if command.startswith("rm -f -- "):
            files.pop(command.removeprefix("rm -f -- "), None)
            return {"returncode": 0, "output": ""}
        if command.startswith("rm -rf -- "):
            for prefix in shlex.split(command)[3:]:
                for path in list(files):
                    if path == prefix or path.startswith(prefix + "/"):
                        files.pop(path, None)
            return {"returncode": 0, "output": ""}
        raise AssertionError(f"unexpected command: {command}")

    remote_env.execute = execute
    token = set_hermes_home_override(profile_home)
    source_dir.chmod(0o500)
    try:
        remote_env._stage_remote_auto_inputs()
    finally:
        source_dir.chmod(0o700)
        reset_hermes_home_override(token)

    assert files["/root/.hermes/skills/read-only/SKILL.md"] == b"# Read only"
    assert list((profile_home / "cache" / "artifact-bridge").iterdir()) == []


def test_reuse_query_requires_mount_fingerprint(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    env = _make_dummy_env(persist_across_processes=False)
    calls.clear()

    env._find_reusable_container("task", "default", "off", "mount-hash")

    ps_cmd = next(cmd for cmd, _ in calls if cmd[1:3] == ["ps", "-a"])
    assert "label=hermes-mounts=mount-hash" in ps_cmd


def test_mount_config_change_invalidates_reuse_fingerprint(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    _mock_subprocess_run(monkeypatch)

    first = _make_dummy_env(volumes=["board-output-v1:/output"])
    second = _make_dummy_env(volumes=["board-output-v2:/output"])

    assert first._labels["hermes-mounts"] != second._labels["hermes-mounts"]


def test_stale_immutable_config_container_is_removed(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    env = _make_dummy_env(persist_across_processes=False)
    calls.clear()

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "old-cid\told-mounts\toff\t"
                    f"{env._labels[docker_env._TASK_KEY_LABEL_KEY]}\t"
                    f"{env._labels[docker_env._PROFILE_KEY_LABEL_KEY]}\n"
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    env._remove_stale_config_containers("task", "default", "off", "new-mounts")

    assert any(cmd[1:4] == ["rm", "-f", "old-cid"] for cmd, _ in calls)


def test_pre_identity_label_container_blocks_unsafe_upgrade(monkeypatch):
    """An identity-unknown container must not be removed, reused, or raced."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    env = _make_dummy_env(
        task_id="session/tenant", persist_across_processes=False
    )
    calls.clear()

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="legacy-cid\tnew-mounts\toff\t\t\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    with pytest.raises(RuntimeError, match="exact task/profile identity"):
        env._remove_stale_config_containers(
            "session_tenant", "default", "off", "new-mounts"
        )

    ps_cmd = next(cmd for cmd, _ in calls if cmd[1:3] == ["ps", "-a"])
    assert not any("hermes-task-key=" in part for part in ps_cmd)
    assert not any("hermes-profile-key=" in part for part in ps_cmd)
    assert not any(cmd[1:4] == ["rm", "-f", "legacy-cid"] for cmd, _ in calls)


def _make_remote_persistent_legacy_env(monkeypatch, task_id="test-task"):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "docker_endpoint_is_remote", lambda _exe: True)
    monkeypatch.setattr(
        docker_env.DockerEnvironment, "_stage_remote_auto_inputs", lambda _self: None
    )
    calls = _mock_subprocess_run(monkeypatch)
    env = _make_dummy_env(
        task_id=task_id,
        persistent_filesystem=True,
        persist_across_processes=False,
    )
    calls.clear()
    mounts = [
        {
            "Type": mount_type,
            "Name": source,
            "Destination": destination,
        }
        for destination, (mount_type, source) in env._managed_persistent_mounts.items()
    ]
    return env, calls, mounts


def _legacy_container_row(env, container_id="legacy-cid"):
    return (
        f"{container_id}\t{env._labels[docker_env._MOUNTS_LABEL_KEY]}\t"
        f"{env._labels[docker_env._EGRESS_LABEL_KEY]}\t\t\n"
    )


def test_verified_persistent_legacy_container_is_migrated(monkeypatch):
    env, calls, mounts = _make_remote_persistent_legacy_env(
        monkeypatch, task_id="session/tenant"
    )

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=_legacy_container_row(env), stderr=""
            )
        if cmd[1] == "inspect":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(mounts), stderr=""
            )
        if cmd[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="null\n", stderr="")
        if cmd[1] == "commit":
            return subprocess.CompletedProcess(cmd, 0, stdout="image-id\n", stderr="")
        if cmd[1] == "run":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="replacement-cid\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    migrated = env._remove_stale_config_containers(
        env._labels["hermes-task-id"],
        env._labels["hermes-profile"],
        env._labels[docker_env._EGRESS_LABEL_KEY],
        env._labels[docker_env._MOUNTS_LABEL_KEY],
    )

    assert migrated == ("replacement-cid", "running")
    commands = [cmd for cmd, _ in calls]
    commit_index = next(i for i, cmd in enumerate(commands) if cmd[1] == "commit")
    stop_index = next(i for i, cmd in enumerate(commands) if cmd[1] == "stop")
    run_index = next(i for i, cmd in enumerate(commands) if cmd[1] == "run")
    remove_index = next(
        i for i, cmd in enumerate(commands) if cmd[1:] == ["rm", "legacy-cid"]
    )
    assert commit_index < stop_index < run_index < remove_index
    run_cmd = commands[run_index]
    temporary_image = commands[commit_index][-1]
    assert temporary_image in run_cmd
    assert [
        cmd for cmd in commands if cmd[1:3] == ["image", "rm"]
    ] == [["/usr/bin/docker", "image", "rm", "-f", temporary_image]]
    for key, value in env._labels.items():
        assert f"{key}={value}" in run_cmd
    for _, source in env._managed_persistent_mounts.values():
        assert source in " ".join(run_cmd)


def test_failed_legacy_replacement_restarts_original(monkeypatch):
    env, calls, mounts = _make_remote_persistent_legacy_env(monkeypatch)

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=_legacy_container_row(env), stderr=""
            )
        if cmd[1] == "inspect":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(mounts), stderr=""
            )
        if cmd[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="null\n", stderr="")
        if cmd[1] == "commit":
            return subprocess.CompletedProcess(cmd, 0, stdout="image-id\n", stderr="")
        if cmd[1] == "run":
            return subprocess.CompletedProcess(
                cmd, 125, stdout="", stderr="replacement failed"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    with pytest.raises(RuntimeError, match="could not start replacement"):
        env._remove_stale_config_containers(
            env._labels["hermes-task-id"],
            env._labels["hermes-profile"],
            env._labels[docker_env._EGRESS_LABEL_KEY],
            env._labels[docker_env._MOUNTS_LABEL_KEY],
        )

    commands = [cmd for cmd, _ in calls]
    failed_run = next(cmd for cmd in commands if cmd[1] == "run")
    replacement_name = failed_run[failed_run.index("--name") + 1]
    assert ["/usr/bin/docker", "rm", "-f", replacement_name] in commands
    assert ["/usr/bin/docker", "start", "legacy-cid"] in commands
    assert ["/usr/bin/docker", "rm", "legacy-cid"] not in commands


def test_failed_replacement_is_removed_when_legacy_was_already_stopped(monkeypatch):
    env, calls, mounts = _make_remote_persistent_legacy_env(monkeypatch)

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=_legacy_container_row(env), stderr=""
            )
        if cmd[1] == "inspect":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(mounts), stderr=""
            )
        if cmd[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="null\n", stderr="")
        if cmd[1] == "commit":
            return subprocess.CompletedProcess(cmd, 0, stdout="image-id\n", stderr="")
        if cmd[1] == "stop":
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="Container is not running"
            )
        if cmd[1] == "run":
            return subprocess.CompletedProcess(
                cmd, 125, stdout="", stderr="replacement failed"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    with pytest.raises(RuntimeError, match="could not start replacement"):
        env._remove_stale_config_containers(
            env._labels["hermes-task-id"],
            env._labels["hermes-profile"],
            env._labels[docker_env._EGRESS_LABEL_KEY],
            env._labels[docker_env._MOUNTS_LABEL_KEY],
        )

    commands = [cmd for cmd, _ in calls]
    failed_run = next(cmd for cmd in commands if cmd[1] == "run")
    replacement_name = failed_run[failed_run.index("--name") + 1]
    assert ["/usr/bin/docker", "rm", "-f", replacement_name] in commands
    assert ["/usr/bin/docker", "start", "legacy-cid"] not in commands


def test_stop_timeout_attempts_to_restart_legacy(monkeypatch):
    env, calls, mounts = _make_remote_persistent_legacy_env(monkeypatch)

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=_legacy_container_row(env), stderr=""
            )
        if cmd[1] == "inspect":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(mounts), stderr=""
            )
        if cmd[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="null\n", stderr="")
        if cmd[1] == "commit":
            return subprocess.CompletedProcess(cmd, 0, stdout="image-id\n", stderr="")
        if cmd[1] == "stop":
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 30))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    with pytest.raises(RuntimeError, match="could not migrate legacy"):
        env._remove_stale_config_containers(
            env._labels["hermes-task-id"],
            env._labels["hermes-profile"],
            env._labels[docker_env._EGRESS_LABEL_KEY],
            env._labels[docker_env._MOUNTS_LABEL_KEY],
        )

    commands = [cmd for cmd, _ in calls]
    assert ["/usr/bin/docker", "start", "legacy-cid"] in commands


def test_legacy_migration_rechecks_for_replacement_inside_lock(monkeypatch):
    env, calls, _mounts = _make_remote_persistent_legacy_env(monkeypatch)

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            replacement_row = (
                "replacement-cid\t"
                f"{env._labels[docker_env._MOUNTS_LABEL_KEY]}\t"
                f"{env._labels[docker_env._EGRESS_LABEL_KEY]}\t"
                f"{env._labels[docker_env._TASK_KEY_LABEL_KEY]}\t"
                f"{env._labels[docker_env._PROFILE_KEY_LABEL_KEY]}\n"
            )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=_legacy_container_row(env) + replacement_row,
                stderr="",
            )
        if cmd[1] == "inspect":
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="Error: No such container"
            )
        if cmd[1:4] == ["rm", "-f", "legacy-cid"]:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="Error: No such container"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    monkeypatch.setattr(
        env,
        "_find_reusable_container",
        lambda *_args: ("replacement-cid", "running"),
    )

    result = env._remove_stale_config_containers(
        env._labels["hermes-task-id"],
        env._labels["hermes-profile"],
        env._labels[docker_env._EGRESS_LABEL_KEY],
        env._labels[docker_env._MOUNTS_LABEL_KEY],
    )

    assert result == ("replacement-cid", "running")
    assert not any(cmd[1] in {"commit", "stop", "run"} for cmd, _ in calls)


@pytest.mark.parametrize("state", ["running", "exited", "created"])
def test_reused_replacement_removes_verified_legacy_residue(monkeypatch, state):
    env, calls, mounts = _make_remote_persistent_legacy_env(monkeypatch)

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            replacement_row = (
                "replacement-cid\t"
                f"{env._labels[docker_env._MOUNTS_LABEL_KEY]}\t"
                f"{env._labels[docker_env._EGRESS_LABEL_KEY]}\t"
                f"{env._labels[docker_env._TASK_KEY_LABEL_KEY]}\t"
                f"{env._labels[docker_env._PROFILE_KEY_LABEL_KEY]}\n"
            )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=_legacy_container_row(env) + replacement_row,
                stderr="",
            )
        if cmd[1] == "inspect":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(mounts), stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    monkeypatch.setattr(
        env,
        "_find_reusable_container",
        lambda *_args: ("replacement-cid", state),
    )

    result = env._remove_stale_config_containers(
        env._labels["hermes-task-id"],
        env._labels["hermes-profile"],
        env._labels[docker_env._EGRESS_LABEL_KEY],
        env._labels[docker_env._MOUNTS_LABEL_KEY],
    )

    assert result == ("replacement-cid", state)
    assert ["/usr/bin/docker", "rm", "-f", "legacy-cid"] in [
        cmd for cmd, _ in calls
    ]
    env._container_id = None


def test_persistent_legacy_container_with_wrong_mount_is_refused(monkeypatch):
    env, calls, _mounts = _make_remote_persistent_legacy_env(monkeypatch)

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=_legacy_container_row(env), stderr=""
            )
        if cmd[1] == "inspect":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    [
                        {
                            "Type": "volume",
                            "Name": "somebody-elses-home",
                            "Destination": "/root",
                        }
                    ]
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    with pytest.raises(RuntimeError, match="exact task/profile identity"):
        env._remove_stale_config_containers(
            env._labels["hermes-task-id"],
            env._labels["hermes-profile"],
            env._labels[docker_env._EGRESS_LABEL_KEY],
            env._labels[docker_env._MOUNTS_LABEL_KEY],
        )

    assert not any(cmd[1] == "commit" for cmd, _ in calls)
    assert not any(cmd[1] in {"stop", "rm"} for cmd, _ in calls)


def test_multiple_legacy_containers_are_refused(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    env = _make_dummy_env(persist_across_processes=False)
    calls.clear()

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            labels = (
                f"{env._labels[docker_env._MOUNTS_LABEL_KEY]}\t"
                f"{env._labels[docker_env._EGRESS_LABEL_KEY]}\t\t"
            )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=f"legacy-a\t{labels}\nlegacy-b\t{labels}\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    with pytest.raises(RuntimeError, match="multiple matching"):
        env._remove_stale_config_containers(
            env._labels["hermes-task-id"],
            env._labels["hermes-profile"],
            env._labels[docker_env._EGRESS_LABEL_KEY],
            env._labels[docker_env._MOUNTS_LABEL_KEY],
        )

    assert not any(cmd[1] in {"inspect", "commit", "stop", "rm"} for cmd, _ in calls)


def test_stale_cleanup_preserves_exact_identity_collision(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    env = _make_dummy_env(task_id="session/tenant", persist_across_processes=False)
    calls.clear()

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "foreign-cid\told-mounts\toff\t"
                    f"{docker_env._identity_label_value('session_tenant')}\t"
                    f"{env._labels[docker_env._PROFILE_KEY_LABEL_KEY]}\n"
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    env._remove_stale_config_containers(
        "session_tenant", "default", "off", "new-mounts"
    )

    assert not any(cmd[1:4] == ["rm", "-f", "foreign-cid"] for cmd, _ in calls)


def test_bounded_exec_tar_pull_accepts_single_large_file(monkeypatch, tmp_path):
    payload = b"x" * (9 * 1024 * 1024)
    archive_bytes = BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
        member = tarfile.TarInfo("report.docx")
        member.size = len(payload)
        archive.addfile(member, BytesIO(payload))

    class TarProcess:
        def __init__(self):
            self.stdout = BytesIO(archive_bytes.getvalue())
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def kill(self):
            self.returncode = -9

    env = docker_env.DockerEnvironment.__new__(docker_env.DockerEnvironment)
    env._container_id = "container-id"
    env._docker_exe = "/usr/bin/docker"
    monkeypatch.setattr(docker_env.subprocess, "Popen", lambda *_a, **_k: TarProcess())
    destination = tmp_path / "report.docx"

    env._fetch_file_with_tar(
        "/workspace/report.docx",
        str(destination),
        max_bytes=10 * 1024 * 1024,
    )

    assert destination.read_bytes() == payload


def test_archive_push_reopens_after_buffered_validation(monkeypatch, tmp_path):
    archive_path = tmp_path / "small.tar"
    with tarfile.open(archive_path, mode="w") as archive:
        member = tarfile.TarInfo("skill.txt")
        payload = b"small skill"
        member.size = len(payload)
        archive.addfile(member, BytesIO(payload))

    consumed = []

    def _run(command, **kwargs):
        stdin = kwargs["stdin"]
        consumed.append(os.read(stdin.fileno(), archive_path.stat().st_size))
        return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

    env = docker_env.DockerEnvironment.__new__(docker_env.DockerEnvironment)
    env._container_id = "container-id"
    env._docker_exe = "/usr/bin/docker"
    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    env.put_archive(str(archive_path), "/root/.hermes/skills")

    assert consumed and consumed[0].startswith(b"skill.txt")


# ── Cross-process container reuse (issue #20561) ──────────────────


def _mock_subprocess_run_with_reuse(monkeypatch, ps_state: str | None,
                                     start_succeeds: bool = True):
    """Reuse-aware subprocess.run mock.

    ``ps_state`` controls what ``docker ps -a --filter ...`` returns:
      * ``None`` → no match (empty stdout). Forces a fresh ``docker run``.
      * ``"running"`` / ``"exited"`` / ... → emit ``CID\\tSTATE`` so the reuse
        path picks it up. ``"running"`` skips ``docker start``; other states
        trigger ``docker start`` (which can be forced to fail via
        ``start_succeeds=False``).

    Returns the captured call list so the test can verify which docker
    commands actually ran.
    """
    calls = []

    def _run(cmd, **kwargs):
        calls.append((list(cmd) if isinstance(cmd, list) else cmd, kwargs))
        if isinstance(cmd, list) and len(cmd) >= 2:
            sub = cmd[1]
            if sub == "version":
                return subprocess.CompletedProcess(cmd, 0, stdout="Docker version", stderr="")
            if sub == "ps":
                fmt = cmd[cmd.index("--format") + 1]
                if docker_env._TASK_KEY_LABEL_KEY in fmt:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="", stderr=""
                    )
                if ps_state is None:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                # 3-field format: ID, State, EgressLabel.  When egress_label
                # is "off" the code parses all three fields; <no value> means
                # the container has no egress label, which is acceptable.
                return subprocess.CompletedProcess(
                    cmd, 0,
                    stdout=f"reused-cid\t{ps_state}\t<no value>\n",
                    stderr="",
                )
            if sub == "start":
                if not start_succeeds:
                    # Real subprocess.run with check=True raises on non-zero exit;
                    # mirror that so the production code's except clause fires.
                    raise subprocess.CalledProcessError(1, cmd, output="", stderr="no such container")
                return subprocess.CompletedProcess(cmd, 0, stdout="reused-cid\n", stderr="")
            if sub == "run":
                return subprocess.CompletedProcess(cmd, 0, stdout="fresh-cid\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    return calls


def test_reuse_attaches_to_running_container_without_docker_run(monkeypatch):
    """When a labeled container is already ``running``, the reuse probe
    must pick it up and skip ``docker run`` entirely. Regression for the
    issue #20561 root cause: every Hermes process spawning a new container
    despite docs claiming "ONE long-lived container shared across sessions"."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    calls = _mock_subprocess_run_with_reuse(monkeypatch, ps_state="running")

    env = _make_dummy_env(task_id="reuse-test")

    # The reuse path must populate _container_id from the ps probe output.
    assert env._container_id == "reused-cid", (
        f"expected reused container id, got {env._container_id!r}"
    )
    assert env.container_generation == 1
    # And it must NOT have run `docker run`.
    run_invocations = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert not run_invocations, (
        f"docker run should be skipped on reuse, got: {run_invocations}"
    )
    # And it must have NOT issued a `docker start` for an already-running container.
    start_invocations = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "start"]
    assert not start_invocations, (
        f"docker start should be skipped when container already running, got: {start_invocations}"
    )


def test_egress_enabled_does_not_reuse_pre_egress_container(monkeypatch):
    """A container created before egress was enabled lacks the proxy env vars
    and CA mount.  Reusing it would silently bypass the credential firewall."""

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    monkeypatch.setattr(
        docker_env,
        "_egress_proxy_args_for_docker",
        lambda: (
            ["-v", "/tmp/ca:/etc/ssl/certs/hermes-egress-ca.crt:ro"],
            {"HTTPS_PROXY": "http://host.docker.internal:9090"},
            ["--add-host", "host.docker.internal:host-gateway"],
        ),
    )
    calls = []

    def _run(cmd, **kwargs):
        calls.append((list(cmd) if isinstance(cmd, list) else cmd, kwargs))
        if isinstance(cmd, list) and len(cmd) >= 2:
            sub = cmd[1]
            if sub == "version":
                return subprocess.CompletedProcess(cmd, 0, stdout="Docker version", stderr="")
            if sub == "ps":
                # Simulate an old pre-egress container: without the egress label
                # filter it would match; with the filter Docker returns no match.
                if any(str(part).startswith("label=hermes-mounts=") for part in cmd):
                    assert any(str(part).startswith("label=hermes-egress=") for part in cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if sub == "run":
                return subprocess.CompletedProcess(cmd, 0, stdout="fresh-cid\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    env = _make_dummy_env(task_id="reuse-egress")

    assert env._container_id == "fresh-cid"
    assert env.container_generation == 1
    run_invocations = [
        c for c in calls
        if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"
    ]
    assert run_invocations, "egress-enabled containers require a fresh docker run"


def test_extra_args_proxy_override_refuses_under_egress(monkeypatch):
    """docker_extra_args are appended after Hermes args, so egress enforcement
    must reject critical overrides before Docker sees them."""

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(
        docker_env,
        "_egress_proxy_args_for_docker",
        lambda: (
            [],
            {"HTTPS_PROXY": "http://host.docker.internal:9090"},
            [],
        ),
    )
    _mock_subprocess_run(monkeypatch)

    with pytest.raises(RuntimeError, match="docker_extra_args.*HTTPS_PROXY"):
        _make_dummy_env(extra_args=["-e", "HTTPS_PROXY="])


def test_reuse_starts_stopped_container_before_attaching(monkeypatch):
    """A labeled container in ``exited`` state must be restarted via
    ``docker start`` before the new Hermes process uses it. Without this
    step, ``docker exec`` against a stopped container errors out and the
    first agent command fails opaquely."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    calls = _mock_subprocess_run_with_reuse(monkeypatch, ps_state="exited")

    env = _make_dummy_env(task_id="reuse-stopped")

    assert env._container_id == "reused-cid"
    start_invocations = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "start"]
    assert start_invocations, "expected docker start for exited container"
    run_invocations = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert not run_invocations, "should not docker run when reusing an exited container"


@pytest.mark.parametrize(
    ("state", "expects_start"),
    [("running", False), ("exited", True), ("created", True)],
)
def test_migrated_replacement_preserves_state_before_reuse(
    monkeypatch, state, expects_start
):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    monkeypatch.setattr(
        docker_env.DockerEnvironment,
        "_remove_stale_config_containers",
        lambda *_args: ("replacement-cid", state),
    )
    calls = _mock_subprocess_run(monkeypatch)

    env = _make_dummy_env(task_id=f"migrated-{state}")

    assert env._container_id == "replacement-cid"
    start_invocations = [
        call
        for call in calls
        if isinstance(call[0], list) and call[0][1:2] == ["start"]
    ]
    assert bool(start_invocations) is expects_start
    assert not [
        call
        for call in calls
        if isinstance(call[0], list) and call[0][1:2] == ["run"]
    ]


def test_failed_docker_run_cleans_up_orphaned_container(monkeypatch):
    """When ``docker run`` fails (e.g. exit 125), the partially-created
    container must be removed by name.

    Docker can create the container object before failing to start it,
    leaving a stale ``Created`` container. The exited-only orphan reaper
    (``reap_orphan_containers``, ``status=exited``) never catches a
    ``Created`` orphan, so without this cleanup it leaks permanently.
    Regression for #7439. Salvage of #7440 (@Tranquil-Flow).
    """
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")

    cleanup_calls = []

    def _run(cmd, **kwargs):
        if isinstance(cmd, list) and len(cmd) >= 2:
            sub = cmd[1]
            if sub == "version":
                return subprocess.CompletedProcess(cmd, 0, stdout="Docker version", stderr="")
            if sub == "ps":
                # No reusable container -> fall through to a fresh `docker run`.
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if sub == "run":
                raise subprocess.CalledProcessError(
                    125, cmd, output="", stderr="docker: Error response from daemon"
                )
            if sub == "rm":
                cleanup_calls.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    with pytest.raises(subprocess.CalledProcessError):
        _make_dummy_env()

    assert len(cleanup_calls) == 1, "docker rm should be called once for the orphaned container"
    rm_cmd = cleanup_calls[0]
    assert rm_cmd[1] == "rm" and rm_cmd[2] == "-f"
    assert rm_cmd[3].startswith("hermes-"), "should remove the container by its generated name"


def test_docker_run_timeout_cleans_up_orphaned_container(monkeypatch):
    """When ``docker run`` times out (e.g. slow image pull), the
    partially-created container must be removed. Salvage of #7440
    (@Tranquil-Flow); regression for #7439.
    """
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")

    cleanup_calls = []

    def _run(cmd, **kwargs):
        if isinstance(cmd, list) and len(cmd) >= 2:
            sub = cmd[1]
            if sub == "version":
                return subprocess.CompletedProcess(cmd, 0, stdout="Docker version", stderr="")
            if sub == "ps":
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if sub == "run":
                raise subprocess.TimeoutExpired(cmd, 120)
            if sub == "rm":
                cleanup_calls.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    with pytest.raises(subprocess.TimeoutExpired):
        _make_dummy_env()

    assert len(cleanup_calls) == 1, "docker rm should be called once for the orphaned container"
    rm_cmd = cleanup_calls[0]
    assert rm_cmd[1] == "rm" and rm_cmd[2] == "-f"
    assert rm_cmd[3].startswith("hermes-"), "should remove the container by its generated name"


def test_find_reusable_handles_empty_label_string(monkeypatch):
    """Docker CLI v29.5.3 returns an empty string (NOT ``<no value>``)
    for absent labels.  The trailing tab produces ``cid\\trunning\\t\\n``;
    we must not strip the trailing tab or the three-field parser drops the
    container.  Regression test for the egilewski review on #48073."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    monkeypatch.setattr(
        docker_env.DockerEnvironment, "_stage_remote_auto_inputs", lambda self: None
    )

    def _run(cmd, **kwargs):
        if isinstance(cmd, list) and len(cmd) >= 2:
            if cmd[1] == "version":
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
            if cmd[1] == "ps":
                fmt = cmd[cmd.index("--format") + 1]
                if docker_env._TASK_KEY_LABEL_KEY in fmt:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="", stderr=""
                    )
                # Docker v29.5.3: absent label → empty string, trailing tab
                return subprocess.CompletedProcess(
                    cmd, 0,
                    stdout="safe-cid\trunning\t\n",
                    stderr="",
                )
        return subprocess.CompletedProcess(cmd, 0, stdout="fresh-cid\n", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    env = _make_dummy_env(task_id="empty-label")
    assert env._container_id == "safe-cid", (
        f"container with empty-string label should be reused, got {env._container_id!r}"
    )


# ── Cleanup correctness (issue #20561) ────────────────────────────


class _FakeThread:
    """Stand-in for threading.Thread that captures target/args and calls
    target() synchronously when .start() runs, so cleanup behavior is
    observable without actually backgrounding subprocess calls."""

    def __init__(self, target=None, daemon=None, name=None):
        self._target = target
        self.daemon = daemon
        self.name = name
        self._done = False

    def start(self):
        if self._target is not None:
            self._target()
        self._done = True

    def is_alive(self):
        return not self._done

    def join(self, timeout=None):
        self._done = True


def _install_fake_thread(monkeypatch):
    import threading
    monkeypatch.setattr(threading, "Thread", _FakeThread)


def test_cleanup_with_persist_is_noop_for_container(monkeypatch):
    """``persist_across_processes=True`` (default) cleanup must NEITHER stop
    NOR remove the container — the docs promise "ONE long-lived container
    shared across sessions", and any docker stop would kill background
    processes inside the container (npm watchers, pytest watchers, etc.).

    Resource reclamation in this mode happens via the orphan reaper on next
    Hermes startup, not on graceful exit. Issue #20561 — the first iteration
    of this PR did docker stop here, which Ben caught as contradicting the
    "ONE long-lived container" semantics."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    _mock_subprocess_run(monkeypatch)
    _install_fake_thread(monkeypatch)

    env = _make_dummy_env(task_id="cleanup-persist", persistent_filesystem=False)
    # Default persist_across_processes=True.
    container_id = env._container_id
    assert container_id

    cleanup_calls = []
    real_run = docker_env.subprocess.run

    def _capturing_run(cmd, **kwargs):
        cleanup_calls.append((list(cmd) if isinstance(cmd, list) else cmd, kwargs))
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(docker_env.subprocess, "run", _capturing_run)

    env.cleanup()

    stops = [c for c in cleanup_calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "stop"]
    rms = [c for c in cleanup_calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "rm"]
    assert not stops, (
        f"docker stop must NOT be called when persist_across_processes=True; "
        f"container has to stay running so background processes survive. "
        f"Got: {stops}"
    )
    assert not rms, (
        f"docker rm must NOT be called when persist_across_processes=True; "
        f"reuse would be impossible. Got: {rms}"
    )
    # Concurrent tasks still hold this shared environment after cleanup.
    assert env._container_id == container_id, (
        "persist-mode cleanup must preserve the shared container handle"
    )


def test_cleanup_vm_default_honors_persist_mode(monkeypatch):
    """``cleanup_vm(task_id)`` without ``force_remove=True`` must be a no-op
    for a persist-mode container.

    Regression for the bug Ben caught after commit 4: ``AIAgent.close()``
    (which is called from ``tui_gateway/server.py`` on session.close, from
    ``gateway/run.py`` on per-session teardown, and from per-turn cleanup)
    calls ``cleanup_vm(task_id)``. If that defaulted to ``force_remove=True``
    we'd tear down the container on every TUI session close, defeating the
    "ONE long-lived container shared across sessions" contract.
    """
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    _mock_subprocess_run(monkeypatch)
    _install_fake_thread(monkeypatch)

    from tools import terminal_tool

    env = _make_dummy_env(task_id="session-close-test")
    container_id = env._container_id
    terminal_tool._active_environments["session-close-test"] = env

    cleanup_calls = []
    real_run = docker_env.subprocess.run

    def _capturing_run(cmd, **kwargs):
        cleanup_calls.append((list(cmd) if isinstance(cmd, list) else cmd, kwargs))
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(docker_env.subprocess, "run", _capturing_run)

    try:
        terminal_tool.cleanup_vm("session-close-test")
    finally:
        terminal_tool._active_environments.pop("session-close-test", None)

    stops = [c for c in cleanup_calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "stop"]
    rms = [c for c in cleanup_calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "rm"]
    assert not stops, (
        f"cleanup_vm() default must not docker stop a persist-mode container; "
        f"got: {stops}"
    )
    assert not rms, (
        f"cleanup_vm() default must not docker rm a persist-mode container; "
        f"got: {rms}"
    )


def test_forced_cleanup_vm_tears_down_persistent_shared_container(monkeypatch, tmp_path):
    from tools import terminal_tool

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    _install_fake_thread(monkeypatch)
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)
    env = _make_dummy_env(task_id="default", persistent_filesystem=True)
    container_id = env._container_id
    monkeypatch.setattr(terminal_tool, "_active_environments", {"default": env})
    monkeypatch.setattr(terminal_tool, "_last_activity", {"default": 1})
    monkeypatch.setattr(terminal_tool, "_environment_leases", {})
    monkeypatch.setattr(terminal_tool, "_get_scratch_dir", lambda: tmp_path)
    calls.clear()

    terminal_tool.cleanup_vm("default", force_remove=True)

    assert env._container_id is None
    assert terminal_tool._active_environments == {}
    assert any(cmd[1] == "stop" and cmd[-1] == container_id for cmd, _ in calls)
    assert any(cmd[1] == "rm" and cmd[-1] == container_id for cmd, _ in calls)


def test_cli_cleanup_all_preserves_persistent_container(monkeypatch, tmp_path):
    from tools import terminal_tool

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    _install_fake_thread(monkeypatch)
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)
    env = _make_dummy_env(task_id="default", persistent_filesystem=True)
    container_id = env._container_id
    monkeypatch.setattr(terminal_tool, "_active_environments", {"default": env})
    monkeypatch.setattr(terminal_tool, "_last_activity", {"default": 1})
    monkeypatch.setattr(terminal_tool, "_environment_leases", {})
    monkeypatch.setattr(terminal_tool, "_get_scratch_dir", lambda: tmp_path)
    calls.clear()

    terminal_tool.cleanup_all_environments()

    assert env._container_id == container_id
    assert not any(cmd[1] in {"stop", "rm"} for cmd, _ in calls)


def test_cleanup_with_persist_disabled_stops_and_rms(monkeypatch):
    """``persist_across_processes=False`` cleanup must docker stop AND docker
    rm so containers don't leak. Crucially, this runs regardless of the
    ``persistent_filesystem`` setting — the original code only rm'd when
    ``not self._persistent``, which meant the default-on ``container_persistent:
    true`` users (the documented happy path) leaked Exited containers forever.
    Issue #20561 root-cause fix."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    _mock_subprocess_run(monkeypatch)
    _install_fake_thread(monkeypatch)

    # Note: persistent_filesystem=True (the prior-leak scenario) + the new
    # cross-process toggle OFF must still result in a clean rm.
    env = docker_env.DockerEnvironment(
        image="python:3.11", cwd="/root", timeout=60,
        task_id="cleanup-no-persist", persistent_filesystem=True,
        persist_across_processes=False,
    )

    cleanup_calls = []
    real_run = docker_env.subprocess.run

    def _capturing_run(cmd, **kwargs):
        cleanup_calls.append((list(cmd) if isinstance(cmd, list) else cmd, kwargs))
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(docker_env.subprocess, "run", _capturing_run)

    env.cleanup()

    stops = [c for c in cleanup_calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "stop"]
    rms = [c for c in cleanup_calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "rm"]
    assert stops, "expected docker stop"
    assert rms, (
        "docker rm MUST run when persist_across_processes=False, even with "
        "persistent_filesystem=True — that gating was the leak source in #20561."
    )


def test_cleanup_uses_subprocess_run_not_detached_shell(monkeypatch):
    """The pre-fix code used ``subprocess.Popen("... &", shell=True)`` which
    raced with parent-process exit and silently dropped cleanup work. The
    new code must use ``subprocess.run`` with bounded ``timeout=`` so the
    work actually completes within the process lifetime.

    Asserts cleanup never reaches into shell-mode Popen. Uses
    ``force_remove=True`` so cleanup actually issues docker calls — the
    default persist-mode path is now a no-op (commit 4) and would trivially
    pass this assertion without exercising the docker code at all.
    """
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    _mock_subprocess_run(monkeypatch)
    _install_fake_thread(monkeypatch)

    def _forbidden_popen(*args, **kwargs):
        raise AssertionError(
            f"cleanup must not use subprocess.Popen anymore (issue #20561); "
            f"got args={args} kwargs={kwargs}"
        )

    monkeypatch.setattr(docker_env.subprocess, "Popen", _forbidden_popen)

    env = _make_dummy_env(task_id="no-popen-cleanup")
    env.cleanup(force_remove=True)  # must not raise


def test_cleanup_on_env_with_no_container_id_does_not_raise(monkeypatch):
    """A DockerEnvironment whose ``__init__`` failed before the container_id
    was set (image-pull error, docker daemon down) should still be safe to
    cleanup() — the post-creation failure path in callers always tries.
    Without this guard the daemon-down case used to NameError on the cleanup
    branch."""
    env = docker_env.DockerEnvironment.__new__(docker_env.DockerEnvironment)
    env._container_id = None
    env._persistent = False
    env._workspace_dir = None
    env._home_dir = None
    # No exception expected.
    env.cleanup()


# ── Orphan reaper (issue #20561) ──────────────────────────────────


def _now_iso(offset_seconds: int = 0) -> str:
    """Return an RFC3339 timestamp ``offset_seconds`` in the past."""
    import datetime
    t = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=offset_seconds)
    # Format like Docker emits — with nanoseconds-style trailing digits.
    return t.isoformat().replace("+00:00", ".123456789Z")


def _reaper_run_mock(monkeypatch, ps_ids: list[str], inspect_responses: dict[str, str],
                      rm_succeeds: bool = True):
    """Build a subprocess.run mock for reaper tests.

    * ``ps_ids`` — what ``docker ps -a --filter ... --format '{{.ID}}'`` returns
    * ``inspect_responses[cid]`` — what ``docker inspect ... FinishedAt`` returns
      for each cid; ``""`` means "field unset".
    * ``rm_succeeds`` — whether ``docker rm -f`` returns 0.

    Captures every call so tests can assert which containers were rm'd.
    """
    calls = []

    def _run(cmd, **kwargs):
        calls.append((list(cmd) if isinstance(cmd, list) else cmd, kwargs))
        if not isinstance(cmd, list) or len(cmd) < 2:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        sub = cmd[1]
        if sub == "ps":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="\n".join(ps_ids) + ("\n" if ps_ids else ""), stderr="",
            )
        if sub == "inspect":
            # cmd is [docker, inspect, --format, '{{.State.FinishedAt}}', cid]
            cid = cmd[-1]
            return subprocess.CompletedProcess(
                cmd, 0, stdout=inspect_responses.get(cid, "") + "\n", stderr="",
            )
        if sub == "rm":
            return subprocess.CompletedProcess(
                cmd, 0 if rm_succeeds else 1,
                stdout="", stderr="" if rm_succeeds else "no such container",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    return calls


def test_reap_orphan_returns_zero_when_no_matches(monkeypatch):
    """No labeled containers → no rm calls, returns 0. Establishes the
    happy-path baseline for the orphan reaper (issue #20561)."""
    calls = _reaper_run_mock(monkeypatch, ps_ids=[], inspect_responses={})

    removed = docker_env.reap_orphan_containers(
        max_age_seconds=600, profile_filter="default", docker_exe="/usr/bin/docker",
    )

    assert removed == 0
    rms = [c for c in calls if isinstance(c[0], list) and c[0][1:2] == ["rm"]]
    assert not rms, "no rm calls expected when ps returns empty"


def test_reap_orphan_continues_after_individual_rm_failure(monkeypatch):
    """If ``docker rm -f`` fails on one container (already removed by a
    concurrent process, container locked, etc.), the reaper must log and
    continue to the next candidate rather than aborting the whole sweep."""
    old = _now_iso(offset_seconds=900)
    rm_calls = []

    def _run(cmd, **kwargs):
        if not isinstance(cmd, list) or len(cmd) < 2:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        sub = cmd[1]
        if sub == "ps":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="cid-a\ncid-b\ncid-c\n", stderr="",
            )
        if sub == "inspect":
            return subprocess.CompletedProcess(cmd, 0, stdout=old + "\n", stderr="")
        if sub == "rm":
            rm_calls.append(cmd[-1])
            # cid-b fails; cid-a and cid-c succeed.
            if cmd[-1] == "cid-b":
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="no such container")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    removed = docker_env.reap_orphan_containers(
        max_age_seconds=600, profile_filter="default", docker_exe="/usr/bin/docker",
    )

    # All three were attempted, two succeeded.
    assert removed == 2
    assert set(rm_calls) == {"cid-a", "cid-b", "cid-c"}, (
        f"reaper must attempt all candidates even when one fails; got: {rm_calls}"
    )


def test_container_finished_at_parses_nanosecond_timestamp(monkeypatch):
    """Docker emits FinishedAt with nanosecond precision (RFC3339 with up to
    9 fractional digits), but Python's fromisoformat caps at microseconds.
    The helper must trim the extra digits without raising — otherwise every
    candidate gets skipped and the reaper does nothing."""

    def _run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 0,
            stdout="2026-05-28T13:45:00.123456789Z\n",
            stderr="",
        )

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    result = docker_env._container_finished_at("/usr/bin/docker", "test-cid")
    assert result is not None, "must parse RFC3339 with nanoseconds"
    import datetime
    assert result.tzinfo == datetime.timezone.utc
    assert result.year == 2026 and result.month == 5 and result.day == 28


def test_container_finished_at_returns_none_on_zero_value():
    """Docker's zero-value ``0001-01-01T00:00:00Z`` (never finished) must
    map to None so the reaper treats the container as unreapable."""
    # Direct test of the parsing helper — no subprocess needed since the
    # check happens after the inspect call returns.
    import subprocess as _subprocess

    class _MockRun:
        def __init__(self, stdout):
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    import unittest.mock
    with unittest.mock.patch.object(
        docker_env.subprocess, "run", return_value=_MockRun("0001-01-01T00:00:00Z\n"),
    ):
        result = docker_env._container_finished_at("/usr/bin/docker", "never-finished")
    assert result is None


def test_credential_mount_skipped_when_source_is_directory(monkeypatch, tmp_path, caplog):
    """Credential mount should be skipped when source path is a directory.

    In Docker-in-Docker scenarios, Docker may auto-create the source path as
    a directory when it doesn't exist on the host.  Mounting a directory over
    a file destination causes exit 125.
    """
    # Create a directory that looks like a corrupted credential file path
    corrupted_dir = tmp_path / "google_token.json"
    corrupted_dir.mkdir()

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    # Mock get_credential_file_mounts to return the corrupted entry
    fake_mounts = [
        {"host_path": str(corrupted_dir), "container_path": "/root/.hermes/google_token.json"},
    ]
    monkeypatch.setattr(
        "tools.credential_files.get_credential_file_mounts",
        lambda: fake_mounts,
    )
    monkeypatch.setattr(
        "tools.credential_files.get_skills_directory_mount",
        lambda: [],
    )
    monkeypatch.setattr(
        "tools.credential_files.get_cache_directory_mounts",
        lambda: [],
    )

    with caplog.at_level(logging.WARNING):
        _make_dummy_env()

    # The corrupted mount should be skipped
    run_calls = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert run_calls, "docker run should have been called"
    run_args_str = " ".join(run_calls[0][0])
    assert "google_token.json" not in run_args_str

    # Should log a warning about the directory source
    assert any(
        "source is a directory" in rec.getMessage()
        for rec in caplog.records
    )


def test_credential_mount_skipped_when_source_missing(monkeypatch, tmp_path, caplog):
    """Credential mount should be skipped when source file no longer exists."""
    missing_path = tmp_path / "deleted_token.json"
    # Don't create the file — it's "missing"

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    fake_mounts = [
        {"host_path": str(missing_path), "container_path": "/root/.hermes/deleted_token.json"},
    ]
    monkeypatch.setattr(
        "tools.credential_files.get_credential_file_mounts",
        lambda: fake_mounts,
    )
    monkeypatch.setattr(
        "tools.credential_files.get_skills_directory_mount",
        lambda: [],
    )
    monkeypatch.setattr(
        "tools.credential_files.get_cache_directory_mounts",
        lambda: [],
    )

    with caplog.at_level(logging.WARNING):
        _make_dummy_env()

    run_calls = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert run_calls, "docker run should have been called"
    run_args_str = " ".join(run_calls[0][0])
    assert "deleted_token.json" not in run_args_str

    assert any(
        "source not found" in rec.getMessage()
        for rec in caplog.records
    )


# ── s6-overlay /init image handling (issue #34628) ────────────────


def _mock_subprocess_run_with_entrypoint(monkeypatch, entrypoint_json):
    """Like _mock_subprocess_run, but `docker image inspect` returns the given
    entrypoint JSON so _image_uses_init_entrypoint can be exercised end-to-end.
    """
    calls = []

    def _run(cmd, **kwargs):
        calls.append((list(cmd) if isinstance(cmd, list) else cmd, kwargs))
        if isinstance(cmd, list) and len(cmd) >= 2:
            if cmd[1] == "version":
                return subprocess.CompletedProcess(cmd, 0, stdout="Docker version", stderr="")
            if cmd[1] == "image" and len(cmd) >= 3 and cmd[2] == "inspect":
                return subprocess.CompletedProcess(cmd, 0, stdout=entrypoint_json + "\n", stderr="")
            if cmd[1] == "run":
                return subprocess.CompletedProcess(cmd, 0, stdout="fake-container-id\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    return calls


def test_s6_image_skips_docker_init_and_mounts_run_exec(monkeypatch):
    """For an s6-overlay /init image, docker run must omit --init and mount
    /run with exec (issue #34628)."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run_with_entrypoint(monkeypatch, '["/init"]')

    _make_dummy_env(image="hermes-agent:latest")

    run_calls = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert run_calls, "docker run should have been called"
    run_args = run_calls[0][0]

    assert "--init" not in run_args, "s6 /init image must not get Docker --init"

    tmpfs_vals = [run_args[i + 1] for i, a in enumerate(run_args[:-1]) if a == "--tmpfs"]
    run_mounts = [v for v in tmpfs_vals if v.startswith("/run:")]
    assert run_mounts, f"no /run tmpfs mount found in {tmpfs_vals}"
    assert "exec" in run_mounts[0] and "noexec" not in run_mounts[0], (
        f"/run must be mounted exec for s6 images, got: {run_mounts[0]}"
    )


# ---------------------------------------------------------------------------
# Out-of-band container removal recovery (issue #36266, PR #36631)
# ---------------------------------------------------------------------------


def test_execute_does_not_recover_when_not_persistent(monkeypatch):
    """A non-persistent session must NOT trigger container recreation on a
    "No such container" error — recovery is only meaningful for the persistent,
    cross-process container that can be removed out-of-band.
    """
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    _mock_subprocess_run(monkeypatch)
    env = _make_dummy_env(
        persistent_filesystem=True,
        persist_across_processes=False,
    )

    def _fake_super_execute(self, command, cwd="", **kwargs):
        return {"output": "No such container: x", "returncode": 1}

    def _fail_recreate(self):
        pytest.fail("recreation must not run when persist_across_processes is False")

    monkeypatch.setattr(docker_env.BaseEnvironment, "execute", _fake_super_execute)
    monkeypatch.setattr(
        docker_env.DockerEnvironment, "_recreate_container", _fail_recreate
    )

    result = env.execute("echo hi")
    assert result.get("returncode") == 1, "the original error must pass through unchanged"


def test_recreate_container_increments_generation(monkeypatch):
    env = docker_env.DockerEnvironment.__new__(docker_env.DockerEnvironment)
    env._container_id = "gone-cid"
    env._container_generation = 1
    env._labels = {
        "hermes-task-id": "task",
        "hermes-profile": "default",
        docker_env._EGRESS_LABEL_KEY: "off",
    }
    env._find_reusable_container = lambda *_args: ("replacement-cid", "running")
    env._snapshot_ready = True
    env.init_session = lambda: None

    assert env._recreate_container() is True
    assert env._container_id == "replacement-cid"
    assert env.container_generation == 2


@pytest.mark.parametrize("reuse_exited", [True, False], ids=["restart", "recreate"])
def test_concurrent_dead_execs_recover_once_without_blanking_handle(monkeypatch, reuse_exited):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    _mock_subprocess_run(monkeypatch)
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)
    env = _make_dummy_env(persistent_filesystem=True)
    env._container_id = "dead-cid"
    env._snapshot_ready = True
    generation = env.container_generation
    monkeypatch.setattr(env, "_find_reusable_container", lambda *_: (
        ("dead-cid", "exited") if reuse_exited else None
    ))

    dead_execs = threading.Barrier(2)
    recovering = threading.Event()
    resume = threading.Event()
    recovered = threading.Event()
    recovery_commands = []
    exec_ids = []

    def popen(cmd, stdin_data):
        cid = cmd[2]
        assert cid is not None
        exec_ids.append(cid)
        return SimpleNamespace(dead=not recovered.is_set())

    def wait(proc, **kwargs):
        if proc.dead:
            dead_execs.wait(timeout=10)
            return {"returncode": 1, "output": "Error: container dead-cid is not running"}
        return {"returncode": 0, "output": "ok"}

    def run(cmd, **kwargs):
        assert cmd[1] in {"start", "run"}
        recovery_commands.append(cmd)
        recovering.set()
        assert resume.wait(timeout=10)
        recovered.set()
        cid = "dead-cid" if reuse_exited else "replacement-cid"
        return subprocess.CompletedProcess(cmd, 0, stdout=cid + "\n", stderr="")

    monkeypatch.setattr(docker_env, "_popen_bash", popen)
    monkeypatch.setattr(env, "_wait_for_process", wait)
    monkeypatch.setattr(docker_env.subprocess, "run", run)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(env.execute, "echo ok") for _ in range(2)]
        try:
            assert recovering.wait(timeout=10)
            # Exercise the real spawn boundary while recovery is paused.
            env._run_bash("echo concurrent observer")
        finally:
            resume.set()
        results = [future.result(timeout=10) for future in futures]

    assert all(result["returncode"] == 0 for result in results)
    assert len(recovery_commands) == 1
    assert env.container_generation == generation + 1
    assert env._container_id == ("dead-cid" if reuse_exited else "replacement-cid")
    assert all(exec_ids)


def test_failed_recovery_keeps_previous_handle(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    _mock_subprocess_run(monkeypatch)
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)
    env = _make_dummy_env(persistent_filesystem=True)
    previous_id = env._container_id
    generation = env.container_generation
    monkeypatch.setattr(env, "_find_reusable_container", lambda *_: (previous_id, "exited"))

    def fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr="daemon unavailable")

    monkeypatch.setattr(docker_env.subprocess, "run", fail)
    assert env._recreate_container() is False
    assert env._container_id == previous_id
    assert env.container_generation == generation


def test_execute_does_not_recover_on_ordinary_failure(monkeypatch):
    """A genuine non-zero exit that is NOT a container-gone error must pass
    through without triggering recovery (guards against over-eager recreation).
    """
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    _mock_subprocess_run(monkeypatch)
    env = _make_dummy_env(
        persistent_filesystem=True,
        persist_across_processes=True,
    )

    def _fake_super_execute(self, command, cwd="", **kwargs):
        return {"output": "bash: badcmd: command not found", "returncode": 127}

    def _fail_recreate(self):
        pytest.fail("recreation must not run for an ordinary command failure")

    monkeypatch.setattr(docker_env.BaseEnvironment, "execute", _fake_super_execute)
    monkeypatch.setattr(
        docker_env.DockerEnvironment, "_recreate_container", _fail_recreate
    )

    result = env.execute("badcmd")
    assert result.get("returncode") == 127
    assert "command not found" in result.get("output", "")


# ── /dev/shm size tests (ported from nanocoai/nanoclaw#2748) ─────────────────


def _shm_run_args(calls):
    run_calls = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert run_calls, "docker run should have been called"
    return run_calls[0][0]


def test_shm_size_default_applied(monkeypatch):
    """Docker's 64 MB /dev/shm default breaks Chromium and PyTorch DataLoader
    workers; the sandbox must raise it by default."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env()

    run_args = _shm_run_args(calls)
    assert "--shm-size" in run_args
    assert run_args[run_args.index("--shm-size") + 1] == docker_env._DEFAULT_SHM_SIZE


def test_shm_size_custom_value(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(shm_size="256m")

    run_args = _shm_run_args(calls)
    assert run_args[run_args.index("--shm-size") + 1] == "256m"


@pytest.mark.parametrize("opt_out", ["", "0", "  ", None])
def test_shm_size_opt_out_omits_flag(monkeypatch, opt_out):
    """Empty / '0' / None fall back to Docker's built-in default (no flag)."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(shm_size=opt_out)

    run_args = _shm_run_args(calls)
    assert "--shm-size" not in run_args
    assert not any(isinstance(a, str) and a.startswith("--shm-size=") for a in run_args)


@pytest.mark.parametrize("extra", [["--shm-size", "4g"], ["--shm-size=4g"]])
def test_shm_size_skipped_when_user_sets_it_via_extra_args(monkeypatch, extra):
    """A user-supplied --shm-size in docker_extra_args must win unambiguously:
    our default is skipped rather than relying on flag-ordering behavior."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)

    _make_dummy_env(extra_args=list(extra))

    run_args = _shm_run_args(calls)
    joined = " ".join(run_args)
    assert joined.count("--shm-size") == 1, joined
    assert "4g" in joined


def test_extra_args_set_shm_size_helper():
    assert docker_env._extra_args_set_shm_size(["--shm-size", "2g"]) is True
    assert docker_env._extra_args_set_shm_size(["--shm-size=2g"]) is True
    assert docker_env._extra_args_set_shm_size(["--memory", "512m"]) is False
    assert docker_env._extra_args_set_shm_size([]) is False
    assert docker_env._extra_args_set_shm_size(None) is False
    # non-string entries must not crash (config.yaml can be malformed)
    assert docker_env._extra_args_set_shm_size([42, None, "--shm-size=1g"]) is True


def test_sandbox_terminal_output_cache_is_read_only(tmp_path, monkeypatch):
    from tools.credential_files import _CACHE_DIRS, get_cache_directory_mounts
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    _make_dummy_env()
    target = "/root/.hermes/cache/terminal-output"
    mounts = get_cache_directory_mounts()
    assert any(new == "cache/terminal-output" for new, old in _CACHE_DIRS)
    assert {"host_path": str(tmp_path / "cache/terminal-output"),
            "container_path": target} in mounts
    run = next(cmd for cmd, kw in calls if isinstance(cmd, list) and cmd[1] == "run")
    assert f"{tmp_path}/cache/terminal-output:{target}:ro" in run
    assert not any(arg.endswith(f":{target}") or arg.endswith(f":{target}:rw")
                   for arg in run)


def _capture_nested_mountpoints(monkeypatch, home):
    """Record, at ``docker run -d`` time, the host path behind every ``/root/`` mount.

    Returns ``{container_target: owned_by_this_user}``. A mountpoint missing at
    that moment is one the Docker daemon would create itself, as root.
    """
    inner = docker_env.subprocess.run
    at_run = {}

    def _snapshot(cmd, **kwargs):
        if isinstance(cmd, list) and cmd[1:3] == ["run", "-d"]:
            for flag, spec in zip(cmd, cmd[1:]):
                target = spec.split(":")[1] if flag == "-v" else ""
                if target.startswith("/root/"):
                    path = home / target.removeprefix("/root/")
                    at_run[target] = path.exists() and path.stat().st_uid == os.getuid()
        return inner(cmd, **kwargs)

    monkeypatch.setattr(docker_env.subprocess, "run", _snapshot)
    return at_run


@pytest.fixture
def persistent_sandbox(monkeypatch, tmp_path):
    """Isolated HERMES_HOME (with skills) and sandbox root; yields the sandbox home."""
    hermes_home = tmp_path / "hermes"
    (hermes_home / "skills").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("TERMINAL_SANDBOX_DIR", str(tmp_path / "sandboxes"))
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    _mock_subprocess_run(monkeypatch)
    return tmp_path / "sandboxes" / "docker" / "t1343" / "home"


def test_persistent_home_precreates_nested_mountpoints_as_host_user(
    monkeypatch, persistent_sandbox
):
    """Mountpoints under /root must exist, owned by us, before the daemon runs.

    Otherwise dockerd creates them root:root and a ``--user`` container cannot
    write beside them (e.g. ``/root/.hermes/cache/citations``).
    """
    at_run = _capture_nested_mountpoints(monkeypatch, persistent_sandbox)

    _make_dummy_env(persistent_filesystem=True, task_id="t1343")

    assert "/root/.hermes/cache/documents" in at_run
    assert "/root/.hermes/skills" in at_run
    assert all(at_run.values()), sorted(t for t, ok in at_run.items() if not ok)


def test_persistent_home_precreates_credential_file_mountpoint(
    monkeypatch, tmp_path, persistent_sandbox
):
    """A file mount needs an empty file, not a directory, as its mountpoint."""
    token = tmp_path / "token.json"
    token.write_text("host-only", encoding="utf-8")
    target = "/root/.hermes/google/token.json"
    monkeypatch.setattr(
        "tools.credential_files.get_credential_file_mounts",
        lambda: [{"host_path": str(token), "container_path": target}],
    )
    at_run = _capture_nested_mountpoints(monkeypatch, persistent_sandbox)

    _make_dummy_env(persistent_filesystem=True, task_id="t1343")

    assert at_run[target]
    mountpoint = persistent_sandbox / ".hermes/google/token.json"
    assert mountpoint.is_file()
    assert mountpoint.read_bytes() == b""


def test_mountpoint_precreation_failure_does_not_block_startup(
    persistent_sandbox, caplog
):
    persistent_sandbox.mkdir(parents=True)
    (persistent_sandbox / ".hermes").write_text("in the way", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        env = _make_dummy_env(persistent_filesystem=True, task_id="t1343")

    assert env._container_id == "fake-container-id"
    assert "could not pre-create mountpoint /root/.hermes/skills" in caplog.text


def test_precreate_nested_mountpoints_stays_inside_the_sandbox_home(tmp_path):
    home, outside, source = (tmp_path / name for name in ("home", "outside", "source"))
    for directory in (home, outside, source):
        directory.mkdir()
    (home / "link").symlink_to(outside, target_is_directory=True)

    docker_env._precreate_nested_mountpoints(str(home), [
        "--mount", f"type=bind,source={source},target=/root/bind/dir",
        "--mount=type=volume,source=pip-cache,dst=/root/.cache/pip",
        "-v", "npm-cache:/root/.npm:rw",
        "-v", f"{source}:/workspace",
        "-v", f"{source}:/root/../outside/dotdot",
        "-v", f"{source}:/root/link/escaped",
    ])

    created = {path.relative_to(home).as_posix() for path in home.rglob("*")}
    assert created == {"link", "bind", "bind/dir", ".cache", ".cache/pip", ".npm"}
    assert list(outside.iterdir()) == []
