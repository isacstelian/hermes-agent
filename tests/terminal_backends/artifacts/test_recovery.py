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
    env._container_network_mode = lambda _container_id: "bridge"
    env._snapshot_ready = True
    env._container_image = lambda _cid: None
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
        cid = cmd[cmd.index("bash") - 1]
        assert cid is not None
        exec_ids.append(cid)
        return SimpleNamespace(dead=not recovered.is_set())

    def execute(_self, _command, _cwd="", **kwargs):
        if not recovered.is_set():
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
    from terminal_backends.environment import BaseEnvironment
    monkeypatch.setattr(BaseEnvironment, "execute", execute)
    monkeypatch.setattr(env, "_container_image", lambda _cid: None)
    monkeypatch.setattr(env, "_container_network_mode", lambda _cid: "bridge")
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
