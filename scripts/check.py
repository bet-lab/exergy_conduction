"""Check one fresh environment against the lock, stable candidates, or CPython 3.15."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib


ROOT = Path(__file__).resolve().parents[1]
DARTWORK = "dartwork-mpl"
GIT_URL = "https://github.com/dartwork-repo/dartwork-mpl"
GIT_REV = "04e7f7eed873cdc02586fb7334ba695a1b966621"


def check_git_source() -> None:
    """Reject changes to the declared dartwork-mpl source or locked commit."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    sources = project["tool"]["uv"]["sources"]
    if sources.get(DARTWORK) != {"git": GIT_URL}:
        raise SystemExit(f"pyproject.toml must point {DARTWORK} to {GIT_URL}")
    locked = [package["source"] for package in lock["package"] if package["name"] == DARTWORK]
    if locked != [{"git": f"{GIT_URL}#{GIT_REV}"}]:
        raise SystemExit(f"uv.lock must pin {DARTWORK} to {GIT_URL}#{GIT_REV}")


def check_installed_git_source(python: Path, env: dict[str, str]) -> None:
    """Require PEP 610 metadata reporting the original repository and exact commit."""
    direct_url = subprocess.check_output(
        [
            python, "-IB", "-c",
            "from importlib.metadata import distribution\n"
            f"print(distribution({DARTWORK!r}).read_text('direct_url.json') or '{{}}')",
        ],
        cwd=ROOT,
        env=env,
        text=True,
    )
    source = json.loads(direct_url)
    vcs = source.get("vcs_info", {})
    if (source.get("url"), vcs.get("vcs"), vcs.get("commit_id")) != (GIT_URL, "git", GIT_REV):
        raise SystemExit(f"Installed {DARTWORK} must come from {GIT_URL}@{GIT_REV}; got {source}")
    print(f"Verified installed {DARTWORK} Git source: {GIT_URL}@{GIT_REV}", flush=True)


def main() -> None:
    """Install one environment and propagate the first failing check's exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("locked", "candidate", "probe"))
    parser.add_argument("python", help="Python version or path to a Python executable")
    args = parser.parse_args()
    check_git_source()

    env = os.environ.copy()
    for name in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    for name in (
        "UV_CONCURRENT_BUILDS", "UV_CONCURRENT_DOWNLOADS", "UV_CONCURRENT_INSTALLS",
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTHONDONTWRITEBYTECODE",
        "CMAKE_BUILD_PARALLEL_LEVEL", "CARGO_BUILD_JOBS", "MAX_JOBS",
    ):
        env[name] = "1"
    env.update(MAKEFLAGS="-j1", MPLBACKEND="Agg", TQDM_DISABLE="1")

    with TemporaryDirectory(prefix="exergy-conduction-ci-") as work:
        venv = Path(work) / "venv"
        env["UV_PROJECT_ENVIRONMENT"] = str(venv)
        env["MPLCONFIGDIR"] = str(Path(work) / "matplotlib")

        def run(*command: str | Path, cwd: Path = ROOT) -> None:
            """Log a command and stop if its subprocess fails."""
            print("+", shlex.join(map(str, command)), flush=True)
            subprocess.run(command, cwd=cwd, env=env, check=True)

        run("uv", "--version")
        download_args = ("--no-python-downloads",) if args.mode == "probe" else ()
        run("uv", "venv", *download_args, "--python", args.python, venv)
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run(python, "-VV")

        if args.mode == "probe":
            run(
                python, "-IB", "-c",
                "import sys\n"
                "if sys.implementation.name != 'cpython' or sys.version_info[:2] != (3, 15) "
                "or sys.version_info.releaselevel != 'final':\n"
                "    sys.exit('The probe requires stable CPython 3.15')",
            )

        if args.mode == "candidate":
            # Resolve the real package constraints with a fixed revision for the Git dependency.
            run(
                "uv", "pip", "install", "--python", python, "--refresh",
                "--resolution", "highest", "--prerelease", "disallow",
                "--no-sources-package", DARTWORK, "--group", "figures", ".",
                f"{DARTWORK} @ git+{GIT_URL}@{GIT_REV}",
            )
        else:
            run("uv", "lock", "--check", "--python", python)
            # The solver must install and work without the figure and notebook packages.
            # uv reuses a cached build while pyproject.toml is unchanged, even if the solver changed.
            run(
                "uv", "sync", "--locked", "--no-editable", "--no-default-groups",
                "--refresh-package", "exergy-conduction", "--python", python,
            )
            run("uv", "pip", "check", "--python", python)
            run(python, "-IB", ROOT / "tests/test_exergy.py", cwd=Path(work))
            run("uv", "sync", "--locked", "--no-editable", "--python", python)
        run("uv", "pip", "list", "--format", "freeze", "--python", python)
        check_installed_git_source(python, env)
        run("uv", "pip", "check", "--python", python)
        for suite in ("test_tdma.py", "test_exergy.py"):
            run(python, "-IB", ROOT / "tests" / suite, cwd=Path(work))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
