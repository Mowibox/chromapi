# SPDX-License-Identifier: Apache-2.0
"""The robot's Wi-Fi for the page: which network, the networks around, joining one, and the hotspot.

NetworkManager (``nmcli``) runs the Wi-Fi (``deploy/setup_rpi.sh``). The ``chromapi-hotspot`` connection is the robot's
own network, WPA2 only, with the password of ``HOTSPOT_PASSWORD_PATH``: ``deploy/chromapi-wifi.sh`` makes it and
starts it whenever no known network answers for 45 s. ``deploy/50-chromapi-network.rules`` lets the service's user drive
NetworkManager without a password.
"""

import logging
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

IFACE = "wlan0"
HOTSPOT = "chromapi-hotspot"  # connection name, made by deploy/chromapi-wifi.sh
HOTSPOT_ADDRESS = "10.42.0.1"  # NetworkManager's shared mode
HOTSPOT_PASSWORD_PATH = Path("/var/lib/chromapi/hotspot-password")  # root:chromapi 640
BOOT_SCAN_PATH = Path("/var/lib/chromapi/wifi-scan.txt")  # networks seen before chromapi-wifi started the hotspot
PROFILE_PREFIX = "chromapi-wifi-"  # connections added from the page
CONNECT_TIMEOUT_S = 45  # [s]
NMCLI_TIMEOUT_S = 20.0  # [s]
SCAN_FIELDS = "IN-USE,SSID,SIGNAL,SECURITY"

Runner = Callable[[List[str], float], "subprocess.CompletedProcess[str]"]


class WifiError(RuntimeError):
    """A NetworkManager request failed; the message is for the page."""


def _run(args: List[str], timeout: float) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)


def fields(line: str) -> List[str]:
    r"""Split one line of ``nmcli -t -e yes``: ``:`` separates, ``\`` escapes."""
    out, cur, escaped = [], [], False
    for ch in line:
        if escaped:
            cur.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == ":":
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def parse_networks(text: str) -> List[Dict[str, Any]]:
    """``IN-USE,SSID,SIGNAL,SECURITY`` lines -> one entry per name, strongest first; hidden networks left out."""
    best: Dict[str, Dict[str, Any]] = {}
    for line in text.splitlines():
        row = fields(line)
        if len(row) != 4 or not row[1]:
            continue
        in_use, ssid, signal, security = row
        security = "" if security in ("", "--") else security
        net = {"ssid": ssid, "signal": int(signal) if signal.isdigit() else 0, "secure": bool(security),
               "wpa3_only": "WPA3" in security and "WPA2" not in security and "WPA1" not in security,
               "in_use": in_use == "*"}
        old = best.get(ssid)
        if old is None or net["signal"] > old["signal"]:
            net["in_use"] = net["in_use"] or bool(old and old["in_use"])
            best[ssid] = net
        else:
            old["in_use"] = old["in_use"] or net["in_use"]
    return sorted(best.values(), key=lambda n: (-n["in_use"], -n["signal"], n["ssid"].lower()))


def check_credentials(ssid: str, password: str) -> None:
    """Raise WifiError unless the SSID and the WPA passphrase are acceptable (8 to 63 characters, or none)."""
    if not isinstance(ssid, str) or not 1 <= len(ssid.encode()) <= 32 or any(ord(c) < 32 for c in ssid):
        raise WifiError("The network name must be 1 to 32 bytes long")
    if not isinstance(password, str):
        raise WifiError("Invalid password")
    if password and not (8 <= len(password) <= 63 and all(32 <= ord(c) < 127 for c in password)):
        raise WifiError("A Wi-Fi password has 8 to 63 characters (letters, digits, symbols)")


class Wifi:
    """State shown by the page (:attr:`state`), and one Wi-Fi change at a time."""

    def __init__(self, run: Runner = _run, password_path: Path = HOTSPOT_PASSWORD_PATH,
                 boot_scan_path: Path = BOOT_SCAN_PATH) -> None:
        """Nothing is asked to NetworkManager until :meth:`refresh`."""
        self._run, self._password_path, self._boot_scan_path = run, password_path, boot_scan_path
        self._busy = threading.Lock()
        self._scan: Optional[List[Dict[str, Any]]] = None  # seen before the page started the hotspot
        self.state: Dict[str, Any] = {"mode": "unknown", "ssid": None, "busy": False, "message": ""}

    def _nmcli(self, *args: str, timeout: float = NMCLI_TIMEOUT_S) -> str:
        try:
            done = self._run(["nmcli", *args], timeout)
        except FileNotFoundError:
            raise WifiError("NetworkManager is not installed (deploy/setup_rpi.sh)") from None
        except subprocess.TimeoutExpired:
            raise WifiError("NetworkManager did not answer") from None
        if done.returncode:
            raise WifiError((done.stderr or done.stdout).strip().removeprefix("Error: ") or "nmcli failed")
        return done.stdout

    def refresh(self) -> Dict[str, Any]:
        """Ask NetworkManager which network the radio is on: ``mode`` client, hotspot, connecting, disconnected..."""
        try:
            mode, ssid = "unavailable", None
            for line in self._nmcli("-t", "-e", "yes", "-f", "DEVICE,TYPE,STATE,CONNECTION", "device").splitlines():
                device, kind, state, connection = (fields(line) + ["", "", "", ""])[:4]
                if kind != "wifi" or device != IFACE:
                    continue
                if not state.startswith("connected"):
                    mode = "connecting" if state.startswith("connecting") else state  # disconnected, unavailable...
                elif connection == HOTSPOT:
                    mode = "hotspot"
                else:
                    mode = "client"
                    ssid = fields(self._nmcli("-t", "-e", "yes", "-g", "802-11-wireless.ssid", "connection", "show",
                                              "id", connection).strip())[0] or connection
            self.state.update(mode=mode, ssid=ssid)
        except WifiError as exc:
            self.state.update(mode="unavailable", ssid=None, message=str(exc))
        return self.state

    def hotspot(self) -> Dict[str, Optional[str]]:
        """The hotspot's name and password, for the signed-in owner (None when not set up yet)."""
        try:
            password: Optional[str] = self._password_path.read_text().strip() or None
        except OSError:
            password = None
        name = None
        try:
            name = fields(self._nmcli("-t", "-e", "yes", "-g", "802-11-wireless.ssid", "connection", "show", "id",
                                      HOTSPOT).strip())[0] or None
        except WifiError:
            pass
        return {"ssid": name, "password": password, "address": HOTSPOT_ADDRESS}

    def saved(self) -> Dict[str, str]:
        """SSID -> a saved connection that joins it, password included (the hotspot left out)."""
        out: Dict[str, str] = {}
        for line in self._nmcli("-t", "-e", "yes", "-f", "NAME,TYPE", "connection", "show").splitlines():
            name, kind = (fields(line) + [""])[:2]
            if kind == "802-11-wireless" and name != HOTSPOT:
                ssid = fields(self._nmcli("-t", "-e", "yes", "-g", "802-11-wireless.ssid", "connection", "show", "id",
                                          name).strip())[0]
                if ssid:
                    out.setdefault(ssid, name)
        return out

    def networks(self) -> List[Dict[str, Any]]:
        """The networks around, strongest first, ``known`` when saved. As a hotspot: those seen before it started."""
        if self.refresh()["mode"] == "hotspot":
            if self._scan is not None:
                nets = self._scan
            else:
                try:
                    nets = parse_networks(self._boot_scan_path.read_text())
                except OSError:
                    nets = []
        else:
            nets = parse_networks(self._nmcli("-t", "-e", "yes", "-f", SCAN_FIELDS, "device", "wifi", "list", "ifname",
                                              IFACE, "--rescan", "yes", timeout=NMCLI_TIMEOUT_S + 10))
        saved = self.saved()
        return [dict(net, known=net["ssid"] in saved) for net in nets]

    def _exclusive(self, what: str, job: Callable[[], str]) -> None:
        """Run ``job`` (it returns the message for the page) unless another change is running."""
        if not self._busy.acquire(blocking=False):
            raise WifiError("A Wi-Fi change is already running")
        self.state.update(busy=True, message=what)
        try:
            self.state["message"] = job()
        except WifiError as exc:
            self.state["message"] = str(exc)
            raise
        finally:
            self.refresh()
            self.state["busy"] = False
            self._busy.release()

    def connect(self, ssid: str, password: str = "", wpa3_only: bool = False) -> None:
        """Join ``ssid`` (its saved password if none is given); on failure, back to the hotspot or the previous network."""
        check_credentials(ssid, password)

        def job() -> str:
            before = self.refresh().copy()
            previous = None
            if before["mode"] == "client":
                previous = (fields(self._nmcli("-t", "-e", "yes", "-g", "GENERAL.CONNECTION", "device", "show",
                                               IFACE).strip()) + [""])[0] or None
            known = None if password else self.saved().get(ssid)
            made = known is None
            name = known or PROFILE_PREFIX + ssid
            if made:
                try:
                    self._nmcli("connection", "delete", "id", name)
                except WifiError:
                    pass  # first time
                args = ["connection", "add", "type", "wifi", "ifname", IFACE, "con-name", name, "ssid", ssid,
                        "connection.autoconnect", "yes", "802-11-wireless.powersave", "2"]
                if password:
                    args += ["wifi-sec.key-mgmt", "sae" if wpa3_only else "wpa-psk", "wifi-sec.psk", password]
                self._nmcli(*args)
            try:
                self._nmcli("--wait", str(CONNECT_TIMEOUT_S), "connection", "up", "id", name,
                            timeout=CONNECT_TIMEOUT_S + 15)
            except WifiError as exc:
                logger.warning("Wi-Fi %s: %s", ssid, exc)
                back = HOTSPOT if before["mode"] == "hotspot" else previous
                cleanups: List[Tuple[str, ...]] = [("connection", "delete", "id", name)] if made else []  # saved: stays
                if back:
                    cleanups.append(("--wait", str(CONNECT_TIMEOUT_S), "connection", "up", "id", back))
                for cleanup in cleanups:
                    try:
                        self._nmcli(*cleanup, timeout=CONNECT_TIMEOUT_S + 15)
                    except WifiError as cleanup_exc:
                        logger.warning("Wi-Fi: %s: %s", " ".join(cleanup[-4:]), cleanup_exc)
                why = "wrong password or out of range" if made else "out of range, or its password changed (type it)"
                raise WifiError(f"Could not join {ssid}: {why}") from exc
            logger.info("Wi-Fi: joined %s", ssid)
            return f"Joined {ssid}"

        self._exclusive(f"Joining {ssid}...", job)

    def forget(self, ssid: str) -> None:
        """Delete the saved connections of ``ssid``, never the hotspot.

        The one in use: Chromapi leaves it for another known network, or its own Wi-Fi after a while (chromapi-wifi).
        """
        def job() -> str:
            names = [line for line in (fields(raw)[0] for raw in self._nmcli(
                "-t", "-e", "yes", "-f", "NAME,TYPE", "connection", "show").splitlines()
                if (fields(raw) + [""])[1] == "802-11-wireless") if line != HOTSPOT]
            gone = 0
            for name in names:
                if fields(self._nmcli("-t", "-e", "yes", "-g", "802-11-wireless.ssid", "connection", "show", "id",
                                      name).strip())[0] == ssid:
                    self._nmcli("connection", "delete", "id", name)
                    gone += 1
            if not gone:
                raise WifiError(f"{ssid} is not saved")
            logger.info("Wi-Fi: forgot %s", ssid)
            return f"Forgot {ssid}"

        self._exclusive(f"Forgetting {ssid}...", job)

    def set_hotspot(self, on: bool) -> None:
        """Start the robot's own network (the networks around are noted first), or go back to the known ones."""
        def job() -> str:
            if on:
                try:
                    self._scan = self.networks()
                except WifiError:
                    self._scan = None
                self._nmcli("--wait", "30", "connection", "up", "id", HOTSPOT, timeout=45)
                return "Hotspot on"
            self._nmcli("connection", "down", "id", HOTSPOT)
            return "Back to the known networks"

        self._exclusive("Starting the hotspot..." if on else "Leaving the hotspot...", job)
