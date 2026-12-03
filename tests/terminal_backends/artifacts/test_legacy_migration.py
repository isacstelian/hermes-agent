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
        if cmd[1] == "inspect":
            return subprocess.CompletedProcess(cmd, 0, stdout="exited", stderr="")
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


@pytest.mark.parametrize("exact_identity", [False, True], ids=["legacy-labels", "exact-labels-without-upstream-fingerprint"])
def test_verified_persistent_legacy_container_is_migrated(monkeypatch, exact_identity):
    env, calls, mounts = _make_remote_persistent_legacy_env(
        monkeypatch, task_id="session/tenant"
    )

    row = _legacy_container_row(env)
    if exact_identity:
        row = ("legacy-cid\told-cache-layout\toff\t"
               f"{env._labels[docker_env._TASK_KEY_LABEL_KEY]}\t"
               f"{env._labels[docker_env._PROFILE_KEY_LABEL_KEY]}\n")

    def _run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["ps", "-a"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="" if "{{.State}}" in cmd[-1] else row, stderr=""
            )
        if cmd[1] == "inspect" and "hermes-environment" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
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
                cmd, 0, stdout="" if "{{.State}}" in cmd[-1] else _legacy_container_row(env), stderr=""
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
                cmd, 0, stdout="" if "{{.State}}" in cmd[-1] else _legacy_container_row(env), stderr=""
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
                cmd, 0, stdout="" if "{{.State}}" in cmd[-1] else _legacy_container_row(env), stderr=""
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
                cmd, 0, stdout="" if "{{.State}}" in cmd[-1] else _legacy_container_row(env), stderr=""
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
    monkeypatch.setattr(docker_env.DockerEnvironment, "_container_network_mode", lambda *_: "bridge")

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



def test_running_mismatched_configuration_is_not_removed(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    env = _make_dummy_env(persist_across_processes=False)
    calls.clear()
    def run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1] == "ps":
            row = ("active-cid\tother-layout\toff\t"
                   f"{env._labels[docker_env._TASK_KEY_LABEL_KEY]}\t"
                   f"{env._labels[docker_env._PROFILE_KEY_LABEL_KEY]}\n")
            return subprocess.CompletedProcess(cmd, 0, stdout=row, stderr="")
        value = "current-fingerprint" if "hermes-environment" in " ".join(cmd) else "running"
        return subprocess.CompletedProcess(cmd, 0, stdout=value, stderr="")
    monkeypatch.setattr(docker_env.subprocess, "run", run)
    env._remove_stale_config_containers("task", "default", "off", "new-layout")
    assert not any(cmd[1] == "rm" for cmd, _ in calls)
