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

from terminal_backends import docker as docker_env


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
            if cmd[1:3] == ["context", "show"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="default\n", stderr="")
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


def test_deterministic_container_name_uses_exact_immutable_identity():
    name = docker_env._deterministic_container_name(
        "task-key", "profile-key", "egress-key", "mounts-key"
    )

    assert name == docker_env._deterministic_container_name(
        "task-key", "profile-key", "egress-key", "mounts-key"
    )
    assert name.startswith("hermes-")
    assert name != docker_env._deterministic_container_name(
        "task-key", "profile-key", "egress-key", "other-mounts"
    )


def test_network_lockdown_name_is_distinct_but_mount_label_is_rollback_safe(
    monkeypatch,
):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")

    default_calls = _mock_subprocess_run(monkeypatch)
    _make_dummy_env(task_id="network-identity", network=True)
    default_run = _run_args_from_calls(default_calls)

    lockdown_calls = _mock_subprocess_run(monkeypatch)
    _make_dummy_env(task_id="network-identity", network=False)
    lockdown_run = _run_args_from_calls(lockdown_calls)

    default_name = default_run[default_run.index("--name") + 1]
    lockdown_name = lockdown_run[lockdown_run.index("--name") + 1]
    assert default_name != lockdown_name
    default_labels = _labels_in_run_args(default_run)
    lockdown_labels = _labels_in_run_args(lockdown_run)
    assert next(
        label for label in default_labels if label.startswith("hermes-mounts=")
    ) == next(
        label for label in lockdown_labels if label.startswith("hermes-mounts=")
    )
    assert f"{docker_env._NETWORK_LABEL_KEY}=default" in default_labels
    assert f"{docker_env._NETWORK_LABEL_KEY}=none" in lockdown_labels


def test_concurrent_identical_identity_reuses_single_container(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    docker_env._cgroup_limits_ok = True

    calls = []
    state = {"winner": None, "name": None}
    state_lock = threading.Lock()
    initial_probe_barrier = threading.Barrier(2)

    def _run(cmd, **kwargs):
        command = list(cmd) if isinstance(cmd, list) else cmd
        calls.append((command, kwargs))
        if not isinstance(command, list) or len(command) < 2:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if command[1] == "version":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Docker version", stderr=""
            )
        if command[1] == "ps":
            reuse_probe = any(
                str(part).startswith(f"label={docker_env._ENVIRONMENT_LABEL_KEY}=")
                for part in command
            )
            if not reuse_probe:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            with state_lock:
                winner = state["winner"]
            if winner is None:
                initial_probe_barrier.wait(timeout=5)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=f"{winner}\trunning\n",
                stderr="",
            )
        if command[1] == "inspect" and ".HostConfig.NetworkMode" in command[3]:
            return subprocess.CompletedProcess(cmd, 0, stdout="bridge\n", stderr="")
        if command[1] == "run":
            name = command[command.index("--name") + 1]
            with state_lock:
                if state["winner"] is None:
                    state["winner"] = "winner-cid"
                    state["name"] = name
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="winner-cid\n", stderr=""
                    )
                assert name == state["name"]
            raise subprocess.CalledProcessError(
                125,
                cmd,
                output="",
                stderr="container name is already in use",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    environments = []
    errors = []

    def _create_environment():
        try:
            environments.append(_make_dummy_env(task_id="same-race-task"))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_create_environment) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors
    assert all(not thread.is_alive() for thread in threads)
    assert len(environments) == 2
    assert {env._container_id for env in environments} == {"winner-cid"}
    assert {env._container_name for env in environments} == {state["name"]}
    run_calls = [cmd for cmd, _ in calls if cmd[1:2] == ["run"]]
    assert len(run_calls) == 2
    assert len({cmd[cmd.index("--name") + 1] for cmd in run_calls}) == 1
    assert not any(cmd[1:2] == ["rm"] for cmd, _ in calls)


def test_persistent_docker_run_failure_does_not_remove_deterministic_name(
    monkeypatch,
):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    calls = []

    def _run(cmd, **kwargs):
        command = list(cmd)
        calls.append((command, kwargs))
        if command[1] == "version":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Docker version", stderr=""
            )
        if command[1] == "ps":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if command[1] == "run":
            raise subprocess.CalledProcessError(
                125, cmd, output="", stderr="daemon unavailable"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    with pytest.raises(subprocess.CalledProcessError):
        _make_dummy_env(task_id="persistent-failure")

    run_cmd = next(cmd for cmd, _ in calls if cmd[1:2] == ["run"])
    name = run_cmd[run_cmd.index("--name") + 1]
    assert name.startswith("hermes-")
    assert not any(cmd[1:2] == ["rm"] for cmd, _ in calls)


def test_persistent_docker_run_oserror_reprobes_and_reuses_winner(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    calls = []
    reuse_probes = 0

    def _run(cmd, **kwargs):
        nonlocal reuse_probes
        command = list(cmd)
        calls.append((command, kwargs))
        if command[1] == "version":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Docker version", stderr=""
            )
        if command[1] == "ps":
            reuse_probe = any(
                str(part).startswith(f"label={docker_env._ENVIRONMENT_LABEL_KEY}=")
                for part in command
            )
            if not reuse_probe:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            reuse_probes += 1
            stdout = "" if reuse_probes == 1 else "winner-cid\trunning\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
        if command[1] == "inspect" and ".HostConfig.NetworkMode" in command[3]:
            return subprocess.CompletedProcess(cmd, 0, stdout="bridge\n", stderr="")
        if command[1] == "run":
            raise OSError("docker client disappeared")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    env = _make_dummy_env(task_id="persistent-oserror-race")

    assert env._container_id == "winner-cid"
    assert not any(cmd[1:2] == ["rm"] for cmd, _ in calls)


def test_persistent_failed_created_container_is_preserved_without_ownership(
    monkeypatch,
):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    calls = []
    reuse_probes = 0

    def _run(cmd, **kwargs):
        nonlocal reuse_probes
        command = list(cmd)
        calls.append((command, kwargs))
        if command[1] == "version":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Docker version", stderr=""
            )
        if command[1] == "ps":
            reuse_probe = any(
                str(part).startswith(f"label={docker_env._ENVIRONMENT_LABEL_KEY}=")
                for part in command
            )
            if not reuse_probe:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            reuse_probes += 1
            stdout = "" if reuse_probes == 1 else "created-cid\tcreated\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
        if command[1] == "inspect" and ".HostConfig.NetworkMode" in command[3]:
            return subprocess.CompletedProcess(cmd, 0, stdout="bridge\n", stderr="")
        if command[1] == "run":
            raise subprocess.CalledProcessError(
                125, cmd, output="", stderr="daemon unavailable"
            )
        if command[1] == "start":
            raise subprocess.CalledProcessError(
                1, cmd, output="", stderr="container cannot start"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    with pytest.raises(subprocess.CalledProcessError) as excinfo:
        _make_dummy_env(task_id="persistent-created-failure")

    assert excinfo.value.stderr == "daemon unavailable"
    assert not any(cmd[1:2] == ["rm"] for cmd, _ in calls)
