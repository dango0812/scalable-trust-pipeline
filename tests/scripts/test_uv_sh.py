"""scripts/uv.sh: the hooks find uv wherever it is installed, also inside a virtual environment.

Every case runs the script with a PATH that holds only stand-ins written here, so the uv
and the Python of the machine running the tests are never found.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "uv.sh"
SH = shutil.which("sh")
pytestmark = pytest.mark.skipif(SH is None, reason="needs a POSIX shell (Git for Windows has one)")

# A stand-in for uv: prints its own name and arguments.
UV = '#!/bin/sh\necho "{name} $*"\n'
# A stand-in for python: `-m uv` works only next to a file named has-uv, and
# `-c "... sys.base_prefix ..."` prints the line of the file named base-prefix.
PYTHON = """#!/bin/sh
here=${0%/*}
case "$1" in
  -m)
    [ -f "$here/has-uv" ] || exit 1
    shift 2
    echo "module-of-{name} $*"
    ;;
  -c)
    [ -f "$here/base-prefix" ] || exit 1
    IFS= read -r base <"$here/base-prefix"
    printf '%s\\r\\n' "$base"
    ;;
esac
"""


def executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    path.chmod(0o755)
    return path


def python(directory: Path, name: str, *, uv: bool, base: Path | None = None) -> None:
    executable(directory / name, PYTHON.replace("{name}", name))
    if uv:
        (directory / "has-uv").touch()
    if base is not None:
        (directory / "base-prefix").write_text(f"{base}\n", encoding="utf-8")


def run(path: Path, home: Path) -> subprocess.CompletedProcess[str]:
    assert SH is not None
    env = {"PATH": str(path), "HOME": str(home)}
    if "SYSTEMROOT" in os.environ:  # Windows programs do not start without it
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return subprocess.run(
        [SH, str(SCRIPT), "sync", "--locked"], capture_output=True, text=True, check=False, env=env
    )


def test_uv_on_the_path_runs(tmp_path: Path) -> None:
    executable(tmp_path / "bin" / "uv", UV.replace("{name}", "uv"))
    python(tmp_path / "bin", "python", uv=True)
    done = run(tmp_path / "bin", tmp_path)
    assert (done.returncode, done.stdout.strip()) == (0, "uv sync --locked")


@pytest.mark.parametrize("name", ["python", "python3"])
def test_uv_installed_as_a_module_runs(tmp_path: Path, name: str) -> None:
    python(tmp_path / "bin", name, uv=True)
    done = run(tmp_path / "bin", tmp_path)
    assert (done.returncode, done.stdout.strip()) == (0, f"module-of-{name} sync --locked")


@pytest.mark.parametrize("interpreter", ["python", "bin/python3"])
def test_in_a_virtual_environment_the_python_it_was_created_from_runs_uv(
    tmp_path: Path, interpreter: str
) -> None:
    # The environment's own python comes first on PATH and has no uv.
    base = tmp_path / "base"
    python(tmp_path / "venv", "python", uv=False, base=base)
    python((base / interpreter).parent, Path(interpreter).name, uv=True)
    done = run(tmp_path / "venv", tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f"module-of-{Path(interpreter).name} sync --locked"


def test_uv_where_its_installer_puts_it_runs(tmp_path: Path) -> None:
    python(tmp_path / "bin", "python", uv=False, base=tmp_path / "bin")
    executable(tmp_path / ".local" / "bin" / "uv", UV.replace("{name}", "installed"))
    done = run(tmp_path / "bin", tmp_path)
    assert (done.returncode, done.stdout.strip()) == (0, "installed sync --locked")


def test_without_uv_the_script_says_what_is_missing(tmp_path: Path) -> None:
    python(tmp_path / "bin", "python", uv=False)
    done = run(tmp_path / "bin", tmp_path)
    assert done.returncode == 1
    assert "uv is required" in done.stderr
