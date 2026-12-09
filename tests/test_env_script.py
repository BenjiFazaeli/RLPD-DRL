"""Tests for scripts/env.sh path handling and idempotence."""

import pathlib
import shlex
import shutil
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _copy_env_sh(tmp_path: pathlib.Path) -> pathlib.Path:
    """Copies env.sh into a fake repository at a path with a space.

    Args:
        tmp_path: The test's temporary directory.

    Returns:
        Path of the copied script.
    """
    fake_root = tmp_path / "repo with space"
    (fake_root / "scripts").mkdir(parents=True)
    script = fake_root / "scripts" / "env.sh"
    shutil.copy(REPO_ROOT / "scripts" / "env.sh", script)
    return script


def _source(
    script: pathlib.Path, scratch: pathlib.Path | str, body: str
) -> subprocess.CompletedProcess:
    """Sources env.sh with a given scratch root and runs a check body.

    Args:
        script: Path of the env.sh copy.
        scratch: Value for RLPD_SCRATCH before sourcing.
        body: Shell commands to run after sourcing succeeds.

    Returns:
        The completed bash process with captured output.
    """
    command = (
        f"export RLPD_SCRATCH={shlex.quote(str(scratch))} && "
        f"source {shlex.quote(str(script))} && {body}"
    )
    return subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True
    )


def test_works_from_path_with_space(tmp_path):
    """env.sh resolves RLPD_ROOT and creates scratch directories."""
    script = _copy_env_sh(tmp_path)
    scratch = tmp_path / "scratch"
    result = _source(script, scratch, 'echo "$RLPD_ROOT"')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(script.parent.parent)
    assert (scratch / "uv-cache").is_dir()
    assert (scratch / "data" / "d4rl").is_dir()


def test_refuses_scratch_with_space(tmp_path):
    """env.sh returns nonzero for an RLPD_SCRATCH containing a space."""
    script = _copy_env_sh(tmp_path)
    scratch = tmp_path / "scratch with space"
    result = _source(script, scratch, "true")
    assert result.returncode != 0
    assert "spaces" in result.stderr
    assert not scratch.exists()


def test_idempotent(tmp_path):
    """Sourcing twice succeeds and prepends the MuJoCo path once."""
    script = _copy_env_sh(tmp_path)
    scratch = tmp_path / "scratch"
    quoted = shlex.quote(str(script))
    command = (
        f"export RLPD_SCRATCH={shlex.quote(str(scratch))} && "
        f"source {quoted} && source {quoted} && "
        'echo "$LD_LIBRARY_PATH"'
    )
    result = subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    entries = result.stdout.strip().split(":")
    mujoco_bin = f"{scratch}/mujoco/mujoco210/bin"
    assert entries.count(mujoco_bin) == 1
