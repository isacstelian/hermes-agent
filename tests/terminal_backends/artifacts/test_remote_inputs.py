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

import pytest

from terminal_backends import docker as docker_env
from terminal_backends.artifacts import remote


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
        shared_container_key=kwargs.get("shared_container_key", ""),
        shm_size=kwargs.get("shm_size", docker_env._DEFAULT_SHM_SIZE),
    )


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
        "terminal_backends.artifacts.remote.get_credential_file_mounts",
        lambda: [{"host_path": str(credential), "container_path": "/root/.hermes/auth.json"}],
    )
    monkeypatch.setattr(
        "terminal_backends.artifacts.remote.get_skills_directory_mount",
        lambda: [{"host_path": str(skills), "container_path": "/root/.hermes/skills"}],
    )
    monkeypatch.setattr(
        "terminal_backends.credential_files.get_cache_directory_mounts",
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
        "terminal_backends.artifacts.remote.get_credential_file_mounts",
        lambda: [{
            "host_path": str(credential),
            "container_path": "/root/.hermes/token.json",
        }],
    )
    monkeypatch.setattr(
        "terminal_backends.artifacts.remote.get_skills_directory_mount",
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

    monkeypatch.setattr("terminal_backends.artifacts.remote.ArtifactBridge", _Bridge)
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
        "terminal_backends.artifacts.remote.get_credential_file_mounts", lambda: []
    )
    monkeypatch.setattr(
        "terminal_backends.artifacts.remote.get_skills_directory_mount",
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


def test_remote_persistent_auto_inputs_reconcile_credentials(monkeypatch, tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    profile_home = tmp_path / "profile"
    credential = tmp_path / "token.json"
    credential.write_bytes(b'{"token":"rotated"}')
    credential_path = "/root/.hermes/token.json"
    revoked_path = "/root/.hermes/revoked.json"
    manifest_path = remote._REMOTE_CREDENTIAL_MANIFEST
    files = {
        credential_path: b'{"token":"old"}',
        revoked_path: b'{"token":"revoked"}',
        manifest_path: json.dumps([credential_path, revoked_path]).encode(),
    }
    declared = [{
        "host_path": str(credential),
        "container_path": credential_path,
    }]

    monkeypatch.setattr(
        "terminal_backends.artifacts.remote.get_credential_file_mounts", lambda: list(declared)
    )
    monkeypatch.setattr(
        "terminal_backends.artifacts.remote.get_skills_directory_mount", lambda: []
    )

    class _Bridge:
        def __init__(self, env, **_kwargs):
            assert env is remote_env

        def push(self, host_path, container_path):
            files[container_path] = Path(host_path).read_bytes()

    monkeypatch.setattr("terminal_backends.artifacts.remote.ArtifactBridge", _Bridge)
    remote_env = docker_env.DockerEnvironment.__new__(docker_env.DockerEnvironment)
    remote_env._remote_endpoint = True
    remote_env._persistent = True
    remote_env._container_generation = 1
    remote_env.fetch_file_metadata = lambda path: (
        (len(files[path]), hashlib.sha256(files[path]).hexdigest())
        if path in files else None
    )
    remote_env.fetch_file = lambda path, destination, **_kwargs: Path(
        destination
    ).write_bytes(files[path])

    def execute(command, **_kwargs):
        parts = shlex.split(command)
        assert parts[:3] == ["rm", "-f", "--"]
        for path in parts[3:]:
            files.pop(path, None)
        return {"returncode": 0, "output": ""}

    remote_env.execute = execute
    token = set_hermes_home_override(profile_home)
    try:
        remote_env._stage_remote_auto_inputs()
        assert files[credential_path] == b'{"token":"rotated"}'
        assert revoked_path not in files
        assert json.loads(files[manifest_path]) == [credential_path]

        declared.clear()
        remote_env._stage_remote_auto_inputs()
    finally:
        reset_hermes_home_override(token)

    assert credential_path not in files
    assert json.loads(files[manifest_path]) == []


def test_remote_shared_container_key_reuses_named_volumes_across_profiles(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "docker_endpoint_is_remote", lambda _exe: True)
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda _self: None)
    monkeypatch.setattr(
        docker_env.DockerEnvironment, "_stage_remote_auto_inputs", lambda _self: None
    )
    profiles = iter(["research", "finance"])
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: next(profiles))
    calls = _mock_subprocess_run(monkeypatch)

    for _ in range(2):
        _make_dummy_env(
            task_id="shared:team/workspace",
            shared_container_key="team/workspace",
            persistent_filesystem=True,
            persist_across_processes=False,
        )

    run_commands = [cmd for cmd, _kwargs in calls if cmd[1] == "run"]

    def named_mounts(command):
        return [
            command[index + 1]
            for index, value in enumerate(command[:-1])
            if value == "--mount"
        ]

    assert named_mounts(run_commands[0]) == named_mounts(run_commands[1])


