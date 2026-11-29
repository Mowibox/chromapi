# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the page's Wi-Fi settings (``chromapi.web.wifi``), NetworkManager replaced by a fake ``nmcli``."""

import subprocess
import threading

import pytest

from chromapi.web import wifi as w


class FakeNmcli:
    """Answers the nmcli calls of Wifi from a tiny model: the active connection and the profiles."""

    def __init__(self, active="netplan-wlan0-home", ssids=None, join_ok=True):
        """``active``: wlan0's connection (None: disconnected); ``ssids``: profile -> SSID."""
        self.active, self.join_ok, self.calls = active, join_ok, []
        self.ssids = {"netplan-wlan0-home": "home", w.HOTSPOT: "chromapi-1a2b", **(ssids or {})}
        self.scan = "*:home:80:WPA2\n:Neighbour\\: 5G:40:WPA2 WPA3\n:home:30:WPA2\n::20:WPA2\n:cafe:55:--\n"

    def __call__(self, args, timeout):
        assert args[0] == "nmcli"
        a = [x for x in args[1:] if x not in ("-t", "-e", "yes")]
        self.calls.append(a)

        def ok(out=""):
            return subprocess.CompletedProcess(args, 0, out, "")

        def fail(err):
            return subprocess.CompletedProcess(args, 10, "", f"Error: {err}")

        if a[:3] == ["-f", "DEVICE,TYPE,STATE,CONNECTION", "device"]:
            state = "connected:" + self.active if self.active else "disconnected:"
            return ok(f"eth0:ethernet:unavailable:\nwlan0:wifi:{state}\n")
        if a[:2] == ["-g", "802-11-wireless.ssid"]:
            return ok(self.ssids[a[-1]] + "\n") if a[-1] in self.ssids else fail("unknown connection")
        if a[:3] == ["-g", "GENERAL.CONNECTION", "device"]:
            return ok((self.active or "") + "\n")
        if a[:2] == ["-f", w.SCAN_FIELDS]:
            return ok(self.scan)
        if a == ["-f", "NAME,TYPE", "connection", "show"]:
            return ok("lo:loopback\n" + "".join(f"{n}:802-11-wireless\n" for n in self.ssids))
        if a[:3] == ["connection", "delete", "id"]:
            if a[3] == self.active:
                self.active = None  # NetworkManager disconnects a deleted active connection
            return ok() if self.ssids.pop(a[3], None) else fail("unknown connection")
        if a[:2] == ["connection", "add"]:
            self.ssids[a[a.index("con-name") + 1]] = a[a.index("ssid") + 1]
            return ok()
        if a[:1] == ["--wait"] and a[2:4] == ["connection", "up"]:
            name = a[-1]
            if name != w.HOTSPOT and not self.join_ok:
                return fail("Connection activation failed: Secrets were required, but not provided")
            self.active = name
            return ok()
        if a[:3] == ["connection", "down", "id"]:
            self.active = "netplan-wlan0-home"
            return ok()
        raise AssertionError(f"unexpected nmcli call {a}")


def test_terse_fields_unescape_colons_and_backslashes():
    """``nmcli -t -e yes`` escapes ``:`` and ``\\`` inside a field."""
    assert w.fields(r"*:Neighbour\: 5G:40:WPA2") == ["*", "Neighbour: 5G", "40", "WPA2"]
    assert w.fields(r"a\\b:") == ["a\\b", ""]


def test_networks_one_per_name_strongest_first_hidden_left_out():
    """The connected one first, then by signal; the strongest of each name; no hidden network."""
    nets = w.parse_networks(FakeNmcli().scan)
    assert [n["ssid"] for n in nets] == ["home", "cafe", "Neighbour: 5G"]
    assert nets[0] == {"ssid": "home", "signal": 80, "secure": True, "wpa3_only": False, "in_use": True}
    assert nets[1]["secure"] is False and nets[2]["wpa3_only"] is False  # WPA2/WPA3: a WPA2 passphrase joins it


@pytest.mark.parametrize("ssid, password", [("", ""), ("x" * 33, ""), ("ok\n", ""), ("ok", "short"), ("ok", "é" * 8),
                                            ("ok", "x" * 64)])
def test_bad_credentials_are_refused_before_nmcli(ssid, password):
    """Trust boundary: the page sends anything."""
    fake = FakeNmcli()
    with pytest.raises(w.WifiError):
        w.Wifi(run=fake).connect(ssid, password)
    assert fake.calls == []


def test_state_client_hotspot_disconnected_unavailable():
    """The network the radio is on, as the page shows it."""
    fake = FakeNmcli()
    assert w.Wifi(run=fake).refresh() | {} == {"mode": "client", "ssid": "home", "busy": False, "message": ""}
    fake.active = w.HOTSPOT
    assert w.Wifi(run=fake).refresh()["mode"] == "hotspot"
    fake.active = None
    assert w.Wifi(run=fake).refresh()["mode"] == "disconnected"

    def missing(args, timeout):
        raise FileNotFoundError

    state = w.Wifi(run=missing).refresh()
    assert state["mode"] == "unavailable" and "not installed" in state["message"]


def test_join_adds_a_profile_and_switches():
    """A WPA2 network: a profile of its own, then up; the page sees the new network."""
    fake = FakeNmcli()
    wifi = w.Wifi(run=fake)
    wifi.connect("cafe", "s3cret-pass")
    add = next(c for c in fake.calls if c[:2] == ["connection", "add"])
    assert add[add.index("ssid") + 1] == "cafe" and add[add.index("wifi-sec.key-mgmt") + 1] == "wpa-psk"
    assert add[add.index("wifi-sec.psk") + 1] == "s3cret-pass"
    assert wifi.state["mode"] == "client" and wifi.state["ssid"] == "cafe" and wifi.state["message"] == "Joined cafe"
    assert not wifi.state["busy"]


def test_failed_join_goes_back_to_the_hotspot_and_forgets_the_network(tmp_path):
    """Wrong password from the hotspot: the profile is deleted and the hotspot comes back, so the phone finds it again."""
    fake = FakeNmcli(active=w.HOTSPOT, join_ok=False)
    wifi = w.Wifi(run=fake)
    with pytest.raises(w.WifiError, match="wrong password"):
        wifi.connect("cafe", "wrong-password")
    assert fake.active == w.HOTSPOT and w.PROFILE_PREFIX + "cafe" not in fake.ssids
    assert wifi.state["mode"] == "hotspot" and "Could not join cafe" in wifi.state["message"]


def test_one_change_at_a_time():
    """A second request while the first one runs is refused, not queued."""
    fake, started, release = FakeNmcli(), threading.Event(), threading.Event()

    def slow(args, timeout):
        if "up" in args:
            started.set()
            release.wait(2)
        return fake(args, timeout)

    wifi = w.Wifi(run=slow)
    first = threading.Thread(target=wifi.connect, args=("cafe", ""))
    first.start()
    assert started.wait(2) and wifi.state["busy"]
    with pytest.raises(w.WifiError, match="already running"):
        wifi.set_hotspot(True)
    release.set()
    first.join(2)
    assert not wifi.state["busy"]


def test_as_a_hotspot_the_networks_are_those_seen_before(tmp_path):
    """The radio cannot scan as a hotspot: the page's own scan, or the boot's."""
    fake = FakeNmcli()
    boot_scan = tmp_path / "wifi-scan.txt"
    boot_scan.write_text(":boot-net:60:WPA2\n")
    wifi = w.Wifi(run=fake, boot_scan_path=boot_scan)
    wifi.set_hotspot(True)  # scans first, then starts the hotspot
    assert fake.active == w.HOTSPOT and wifi.state["mode"] == "hotspot"
    assert [n["ssid"] for n in wifi.networks()] == ["home", "cafe", "Neighbour: 5G"]
    assert [n["ssid"] for n in w.Wifi(run=fake, boot_scan_path=boot_scan).networks()] == ["boot-net"]
    wifi.set_hotspot(False)
    assert fake.active == "netplan-wlan0-home"


def test_hotspot_password_shown_only_when_readable(tmp_path):
    """root:chromapi 640 on the robot; missing before the first boot of chromapi-wifi."""
    fake, path = FakeNmcli(), tmp_path / "hotspot-password"
    assert w.Wifi(run=fake, password_path=path).hotspot() == {"ssid": "chromapi-1a2b", "password": None,
                                                               "address": w.HOTSPOT_ADDRESS}
    path.write_text("abcdefgh2345\n")
    assert w.Wifi(run=fake, password_path=path).hotspot()["password"] == "abcdefgh2345"


def test_saved_networks_are_marked_and_joined_without_their_password():
    """No password for a saved network: its own connection goes up, nothing is added or deleted."""
    fake = FakeNmcli(active=w.HOTSPOT)
    wifi = w.Wifi(run=fake)
    wifi._scan = w.parse_networks(fake.scan)
    assert {n["ssid"]: n["known"] for n in wifi.networks()} == {"home": True, "cafe": False, "Neighbour: 5G": False}
    wifi.connect("home")
    assert fake.active == "netplan-wlan0-home" and wifi.state["ssid"] == "home"
    assert not any(c[:2] in (["connection", "add"], ["connection", "delete"]) for c in fake.calls)


def test_a_password_typed_for_a_saved_network_replaces_it():
    """Changing the password: the page's own connection is made with it."""
    fake = FakeNmcli()
    w.Wifi(run=fake).connect("home", "new-password")
    add = next(c for c in fake.calls if c[:2] == ["connection", "add"])
    assert add[add.index("wifi-sec.psk") + 1] == "new-password" and fake.active == w.PROFILE_PREFIX + "home"


def test_forget_deletes_the_saved_network_never_the_hotspot():
    """Every saved connection of the SSID goes; the hotspot stays; an unsaved network: an error for the page."""
    fake = FakeNmcli(ssids={w.PROFILE_PREFIX + "home": "home", "cafe-profile": "cafe"})
    wifi = w.Wifi(run=fake)
    wifi.forget("home")
    assert set(fake.ssids) == {w.HOTSPOT, "cafe-profile"} and wifi.state["message"] == "Forgot home"
    with pytest.raises(w.WifiError, match="not saved"):
        wifi.forget("chromapi-1a2b")  # the hotspot's own SSID: never deleted
    assert w.HOTSPOT in fake.ssids
