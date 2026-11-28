# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the SDK update: release order, tag signatures, rollback when pip fails."""

import shutil
import subprocess
from pathlib import Path

import pytest

from chromapi.utils import update

pytestmark = pytest.mark.skipif(not (shutil.which("git") and shutil.which("ssh-keygen")), reason="needs git and ssh")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def clone(tmp_path):
    """A robot's clone of an origin with v1.0.0 (installed), v1.1.0 signed, v1.2.0-rc1 signed."""
    key = tmp_path / "key"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    origin = tmp_path / "origin"
    (origin / "deploy").mkdir(parents=True)
    git(origin, "init", "-q")
    (origin / "deploy" / "allowed_signers").write_text(f'm namespaces="git" {key.with_suffix(".pub").read_text()}')
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "1.0.0")
    git(origin, "tag", "v1.0.0")
    robot = tmp_path / "robot"
    subprocess.run(["git", "clone", "-q", str(origin), str(robot)], check=True)
    sign = ("-c", "gpg.format=ssh", "-c", f"user.signingkey={key}")
    for version in ("1.1.0", "1.2.0-rc1"):
        git(origin, "commit", "-q", "--allow-empty", "-m", version)
        git(origin, *sign, "tag", "-s", f"v{version}", "-m", version)
    return origin, robot


def test_version_order():
    """A release after its candidates, pip's 1.1.0rc1 is the tag v1.1.0-rc1; not a version: None."""
    keys = [update.version_key(v) for v in ("v1.0.9", "1.1.0rc1", "v1.1.0-rc2", "v1.1.0", "v1.10.0")]
    assert keys == sorted(keys)
    assert update.version_key("1.1.0rc1") == update.version_key("v1.1.0-rc1")
    assert update.version_key("unknown (not installed)") is None


def test_only_a_newer_signed_release_is_offered(clone):
    origin, robot = clone
    assert update.check(robot, installed="1.0.0") == "v1.1.0"
    assert update.check(robot, installed="1.0.0", pre=True) == "v1.2.0-rc1"
    assert update.check(robot, installed="1.1.0") is None  # never older nor the same
    git(origin, "commit", "-q", "--allow-empty", "-m", "1.3.0")
    git(origin, "tag", "v1.3.0")  # unsigned: refused, not skipped for an older one
    with pytest.raises(update.UpdateError, match="not signed"):
        update.check(robot, installed="1.0.0")


def test_install_and_rollback(clone, tmp_path, monkeypatch):
    _, robot = clone
    pending = tmp_path / "update-pending"
    update.latest(robot)
    before = git(robot, "rev-parse", "HEAD")
    monkeypatch.setattr(update, "_pip_install", lambda repo: False)
    with pytest.raises(update.UpdateError, match="back to the previous version"):
        update.install("v1.1.0", robot, pending)
    assert git(robot, "rev-parse", "HEAD") == before and not pending.exists()

    monkeypatch.setattr(update, "_pip_install", lambda repo: True)
    update.install("v1.1.0", robot, pending)
    assert git(robot, "describe", "--tags") == "v1.1.0"
    assert pending.read_text().split()[0] == before and pending.read_text().split()[3] == "0"  # read by the guard
    update.confirm(pending)
    assert not pending.exists()

    (robot / "deploy" / "allowed_signers").write_text("edited")
    with pytest.raises(update.UpdateError, match="local changes"):
        update.install("v1.2.0-rc1", robot, pending)


SYSTEM_SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "chromapi-system.sh"


def test_the_system_files_come_from_the_signed_tag_only(tmp_path):
    """chromapi-system (root): only a release signed by root's keys, read from the tag's objects; nothing the user's
    clone holds (working tree, config programs, replacement objects) runs as root.
    """
    key, other = tmp_path / "key", tmp_path / "other"
    for k in (key, other):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(k)], check=True)
    signers = tmp_path / "allowed_signers"  # root's copy
    signers.write_text(f'm namespaces="git" {key.with_suffix(".pub").read_text()}')
    ran, marker = tmp_path / "ran", tmp_path / "evil"
    repo = tmp_path / "clone"
    (repo / "deploy").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "deploy" / "install_system.sh").write_text(f'echo "release $1 $4" >> {ran}\n')
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "1.1.0")
    git(repo, "-c", "gpg.format=ssh", "-c", f"user.signingkey={key}", "tag", "-s", "v1.1.0", "-m", "1.1.0")
    state = tmp_path / "state" / "system-tag"
    conf = tmp_path / "system.conf"
    pending = tmp_path / "update-pending"  # what `chromapi update` leaves for the next start
    conf.write_text(f"REPO={repo}\nROBOT_USER=chromapi\nVENV=/venv\nSIGNERS={signers}\nSTATE={state}\nPENDING={pending}\n")

    def system():
        return subprocess.run(["sh", str(SYSTEM_SCRIPT), str(conf)], capture_output=True, text=True)

    # The user's clone tampered with: its working tree, programs in its config, a replacement for the commit
    (repo / "deploy" / "install_system.sh").write_text(f"touch {marker}\n")
    for option in ("gpg.ssh.program", "core.fsmonitor", "gpg.program"):
        git(repo, "config", option, f"touch {marker} #")
    git(repo, "-c", "user.name=t", "commit", "-qam", "evil")
    evil = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "--detach", "v1.1.0")
    git(repo, "replace", git(repo, "rev-parse", "v1.1.0^{commit}"), evil)
    marker.unlink(missing_ok=True)  # the test's own git commands ran the trap (fsmonitor): only chromapi-system counts

    assert system().returncode == 0 and not ran.exists()  # no update just installed: nothing, even on a release
    pending.write_text("previous repo python 0\n")
    assert system().returncode == 0
    assert ran.read_text().split()[:2] == ["release", "chromapi"] and not marker.exists()
    assert ran.read_text().split()[2] != str(repo / "deploy")  # the tag's copy ran, not the working tree's
    assert system().returncode == 0 and len(ran.read_text().splitlines()) == 1  # installed once per release

    git(repo, "-c", "gpg.format=ssh", "-c", "gpg.ssh.program=ssh-keygen", "-c", f"user.signingkey={other}",
        "tag", "-s", "v1.2.0", "-m", "1.2.0", evil)
    git(repo, "checkout", "-q", "--detach", "v1.2.0")
    marker.unlink(missing_ok=True)
    refused = system()
    assert refused.returncode == 1 and "not signed by an allowed key" in refused.stderr and not marker.exists()
    git(repo, "checkout", "-q", "--detach", "HEAD~1")  # a development commit, no release: nothing to do
    assert system().returncode == 0 and len(ran.read_text().splitlines()) == 1
