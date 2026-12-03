from io import BytesIO
import os
import subprocess
import tarfile
from terminal_backends import docker as docker_env
from terminal_backends.artifacts.docker import DockerArtifacts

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

    DockerArtifacts(env)._fetch_file_with_tar(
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


