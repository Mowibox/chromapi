# SPDX-License-Identifier: Apache-2.0
"""Update the SDK to its latest signed release; the firmware shipped with it is then offered by ``chromapi flash``.

Works on the git clone that ``deploy/setup_rpi.sh`` installs in editable mode (Chromapi OS: ``~/chromapi``). Only a
tag signed by a key of ``deploy/allowed_signers`` (of the version installed now) is installed, never an older one.

Usage::

    chromapi update --check     # the latest signed release, if newer than this SDK
    chromapi update             # install it (asks first), then restart Chromapi
    chromapi update --pre       # release candidates too (v1.1.0-rc1)

Then root installs the release's system files (services, polkit, network: ``deploy/chromapi-system.sh``, which checks
the tag's signature again). After an update, ``chromapi run`` confirms that the new version runs. If it does not,
the services go back to the previous version after a few starts (``deploy/chromapi-update-guard.sh``, their
ExecStartPre).
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

from chromapi.chromapi import USER_CALIBRATION_PATH, sdk_version

REPO = Path(__file__).resolve().parents[3]  # src/chromapi/utils/update.py -> the clone
ALLOWED_SIGNERS = Path("deploy") / "allowed_signers"
PENDING_PATH = USER_CALIBRATION_PATH.parent / "update-pending"  # read by deploy/chromapi-update-guard.sh
EXTRAS = "[audio,rl]"  # as deploy/setup_rpi.sh
TAG_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)(?:-?rc\.?(\d+))?")
GIT_TIMEOUT_S = 60.0  # [s]
SYSTEM_UNIT = "chromapi-system.service"  # root: the release's system files (deploy/chromapi-system.sh)
PIP_TIMEOUT_S = 15 * 60.0  # [s]


class UpdateError(RuntimeError):
    """The update cannot go on; the installed version is unchanged."""


def version_key(version: str) -> Optional[Tuple[int, ...]]:
    """Sort key of ``v1.2.3``, ``1.2.3``, ``v1.2.3-rc1`` or pip's ``1.2.3rc1`` (a release after its candidates)."""
    match = TAG_RE.fullmatch(version.strip())
    if match is None:
        return None
    major, minor, patch, rc = match.groups()
    return int(major), int(minor), int(patch), int(rc) if rc is not None else sys.maxsize


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=GIT_TIMEOUT_S)
    if done.returncode:
        raise UpdateError(f"git {args[0]}: {(done.stderr or done.stdout).strip()}")
    return done.stdout.strip()


def latest(repo: Path = REPO, pre: bool = False, fetch: bool = True) -> Optional[str]:
    """Newest release tag (``--force``: a tag moved on GitHub is moved here too, then checked again)."""
    if not (repo / ".git").exists():
        raise UpdateError(f"{repo} is not a git clone: update with pip instead")
    if fetch:
        _git(repo, "fetch", "--quiet", "--tags", "--force", "origin")
    tags = [(key, tag) for tag in _git(repo, "tag", "--list", "v*").split()
            if (key := version_key(tag)) is not None and (pre or key[3] == sys.maxsize)]
    return max(tags)[1] if tags else None


def verify(tag: str, repo: Path = REPO) -> None:
    """Raise UpdateError unless ``tag`` is signed by a key of the installed version's allowed signers."""
    signers = repo / ALLOWED_SIGNERS
    if not signers.is_file():
        raise UpdateError(f"no {ALLOWED_SIGNERS}: cannot check the release")
    done = subprocess.run(["git", "-C", str(repo), "-c", f"gpg.ssh.allowedSignersFile={signers}",
                           "verify-tag", tag], capture_output=True, text=True, timeout=GIT_TIMEOUT_S)
    if done.returncode:
        raise UpdateError(f"{tag} is not signed by a Chromapi maintainer: not installed")


def check(repo: Path = REPO, pre: bool = False, installed: Optional[str] = None) -> Optional[str]:
    """The latest signed release if newer than ``installed`` (default: this SDK), else None."""
    tag = latest(repo, pre)
    if tag is None:
        return None
    key, current = version_key(tag), version_key(installed or sdk_version())
    if key is None or (current is not None and key <= current):
        return None
    verify(tag, repo)
    return tag


def _pip_install(repo: Path) -> bool:
    try:
        return subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-e", f"{repo}{EXTRAS}"],
                              timeout=PIP_TIMEOUT_S).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def install(tag: str, repo: Path = REPO, pending: Path = PENDING_PATH) -> None:
    """Check out the (verified) ``tag`` and install it; back to the previous commit if pip fails."""
    if _git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise UpdateError(f"{repo} has local changes: commit or stash them first (git -C {repo} stash)")
    previous = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "--quiet", "--detach", tag)
    if not _pip_install(repo):
        _git(repo, "checkout", "--quiet", "--detach", previous)
        _pip_install(repo)  # ponytail: best effort, the code is back anyway (editable install)
        raise UpdateError(f"installing {tag} failed: back to the previous version")
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text(f"{previous} {repo} {sys.executable} 0\n")


def install_system() -> bool:
    """The installed release's system files (services, polkit, network...), by root: chromapi-system checks its tag."""
    try:
        return subprocess.run(["systemctl", "--no-ask-password", "start", SYSTEM_UNIT], capture_output=True,
                              timeout=180).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def confirm(pending: Path = PENDING_PATH) -> None:
    """The new version runs: no going back (called by ``chromapi run`` once chromapid answers)."""
    pending.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only say whether a newer release exists")
    parser.add_argument("--pre", action="store_true", help="release candidates too")
    parser.add_argument("--yes", action="store_true", help="do not ask")
    args = parser.parse_args()
    try:
        tag = check(pre=args.pre)
        if tag is None:
            print(f"Chromapi {sdk_version()} is up to date")
            return 0
        print(f"Chromapi {tag} available (installed: {sdk_version()}), signature checked")
        if args.check:
            return 0
        if not args.yes and input(f"Install {tag}? [y/N] ").strip().lower() != "y":
            return 1
        install(tag)
    except (UpdateError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"[!] {exc}")
        return 1
    if not install_system():
        print(f"[!] The system files of {tag} (services, polkit, network) are not installed: "
              f"sudo systemctl start {SYSTEM_UNIT}, then restart")
    print(f"Installed {tag}. Restart Chromapi (sudo reboot: its system files apply at the boot), then update the "
          "firmware if the app offers it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
