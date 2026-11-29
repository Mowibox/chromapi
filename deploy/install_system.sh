#!/usr/bin/env bash
# Chromapi: the system files of deploy/ (services, udev, polkit, ALSA, network), installed as root. Safe to run again.
#
#   sudo deploy/install_system.sh <robot's user> <its venv> <its clone> [<deploy dir>]
#
# Run by setup_rpi.sh, and by chromapi-system after each update. Changes apply at the next boot.
set -euo pipefail

[ "$(id -u)" -eq 0 ] || { echo "Run as root (sudo)." >&2; exit 1; }
ROBOT_USER="$1" VENV="$2" REPO="$3"
DEPLOY="${4:-$REPO/deploy}"

# udev (the fan's PWM, the controller, Wi-Fi power saving), polkit (power, network, updates), ALSA
rm -f /etc/udev/rules.d/99-pwm.rules  # older name of 99-chromapi-pwm.rules
install -m 644 "$DEPLOY/99-chromapi-pwm.rules" "$DEPLOY/99-chromapi-gamepad.rules" /etc/udev/rules.d/
# Wi-Fi power saving delays packets (~100 ms): the page's sticks stutter
echo 'ACTION=="add", SUBSYSTEM=="net", KERNEL=="wlan*", RUN+="/usr/sbin/iw dev %k set power_save off"' \
    > /etc/udev/rules.d/70-chromapi-wifi-powersave.rules
udevadm control --reload-rules
install -m 644 "$DEPLOY/50-chromapi-power.rules" "$DEPLOY/50-chromapi-network.rules" /etc/polkit-1/rules.d/
install -m 644 "$DEPLOY/asound.conf" /etc/asound.conf

# Network: NetworkManager, with the networks of netplan (taken at the boot: the Wi-Fi in use stays up until then)
install -m 600 "$DEPLOY/99-chromapi-network-manager.yaml" /etc/netplan/
# Read after Ubuntu's default-wifi-powersave-on.conf (alphabetical order, the last one wins)
rm -f /etc/NetworkManager/conf.d/50-chromapi.conf  # its older name, read before Ubuntu's
install -m 644 "$DEPLOY/chromapi-networkmanager.conf" /etc/NetworkManager/conf.d/zz-chromapi.conf
# networkd manages nothing now: its wait-online would hold network-online.target (and chromapi@) for 2 min
systemctl disable systemd-networkd-wait-online.service 2>/dev/null || true
systemctl enable NetworkManager.service NetworkManager-wait-online.service

# Services
install -m 644 "$DEPLOY/chromapi-audio-keepalive.service" /etc/systemd/system/
install -m 755 "$DEPLOY/chromapi-audio-check.sh" /usr/local/sbin/chromapi-audio-check  # its ExecStartPre
install -m 755 "$DEPLOY/chromapi-update-guard.sh" /usr/local/sbin/chromapi-update-guard  # ExecStartPre of both
# chromapid@: the robot (it alone opens the serial port); chromapi@: the web app, a client of chromapid
for unit in chromapid@.service chromapi@.service chromapi-fan@.service; do  # the venv's Python instead of the system one
    sed "s|/usr/bin/python3|$VENV/bin/python|g" "$DEPLOY/$unit" > "/etc/systemd/system/$unit"
done
# At each boot: default hostname -> chromapi-xxxx, network-config edited on a PC applied, missing SSH host keys made
install -m 755 "$DEPLOY/chromapi-boot.sh" /usr/local/sbin/chromapi-boot
install -m 644 "$DEPLOY/chromapi-boot.service" /etc/systemd/system/
# The robot's own Wi-Fi when no known network answers (password in /boot/firmware/chromapi-hotspot.txt)
install -m 755 "$DEPLOY/chromapi-wifi.sh" /usr/local/sbin/chromapi-wifi
install -m 644 "$DEPLOY/chromapi-wifi.service" /etc/systemd/system/
# chromapi.local alias
install -m 755 "$DEPLOY/chromapi-alias.sh" /usr/local/sbin/chromapi-alias
install -m 644 "$DEPLOY/chromapi-alias.service" /etc/systemd/system/
# The next updates' system files: the signers' keys and the clone's place, root's own (the clone is the user's)
install -d -m 755 /etc/chromapi
install -m 644 "$DEPLOY/allowed_signers" /etc/chromapi/allowed_signers
install -m 755 "$DEPLOY/chromapi-system.sh" /usr/local/sbin/chromapi-system
install -m 644 "$DEPLOY/chromapi-system.service" /etc/systemd/system/
PENDING="$(getent passwd "$ROBOT_USER" | cut -d: -f6)/.config/chromapi/update-pending"  # `chromapi update` wrote it
printf 'REPO=%q\nROBOT_USER=%q\nVENV=%q\nSIGNERS=/etc/chromapi/allowed_signers\nSTATE=/var/lib/chromapi/system-tag\nPENDING=%q\n' \
    "$REPO" "$ROBOT_USER" "$VENV" "$PENDING" > /etc/chromapi/system.conf
systemctl daemon-reload
systemctl enable chromapi-boot chromapi-alias chromapi-audio-keepalive chromapi-wifi "chromapi-fan@$ROBOT_USER" \
    "chromapid@$ROBOT_USER" "chromapi@$ROBOT_USER" avahi-daemon
