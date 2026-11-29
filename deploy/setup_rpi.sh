#!/usr/bin/env bash
# Chromapi set-up of a Raspberry Pi 4, 5 or Zero 2W on Ubuntu Server 24.04, without a prompt. Safe to run again.
#
#   git clone https://github.com/Mowibox/chromapi.git && ./chromapi/deploy/setup_rpi.sh && sudo reboot
#
# Run as the robot's user (not root): its venv, groups and services. Then, after the reboot:
#   chromapi flash      # the firmware shipped with this version
#   chromapi health     # check what is still wrong
# and the web app at https://<hostname>.local:5000.
set -euo pipefail

[ "$(id -u)" -ne 0 ] || { echo "Run as the robot's user, not root (sudo is called when needed)." >&2; exit 1; }
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEPLOY="$REPO/deploy"
VENV="$HOME/.venvs/chromapi"
BOOT=/boot/firmware
step() { printf '\n== %s\n' "$*"; }

step "Packages"
sudo apt-get update
# stm32flash, gpiod: firmware flash. libportaudio2, alsa-utils: audio. bluez: controller. avahi: <hostname>.local and
# chromapi.local. openssl: HTTPS certificate. iw: Wi-Fi power saving.
sudo apt-get install -y git python3-venv stm32flash gpiod libportaudio2 alsa-utils bluez avahi-daemon avahi-utils openssl iw
# network-manager, dnsmasq-base: the page's Wi-Fi settings and the robot's own Wi-Fi (its DHCP). Not started now
# (policy-rc.d): it would take the Wi-Fi from systemd-networkd and drop the SSH session this set-up may run in. It takes
# it at the reboot, with the networks of netplan (99-chromapi-network-manager.yaml, below).
if ! systemctl is-active --quiet NetworkManager && [ ! -e /usr/sbin/policy-rc.d ]; then
    printf '#!/bin/sh\nexit 101\n' | sudo tee /usr/sbin/policy-rc.d >/dev/null
    sudo chmod 755 /usr/sbin/policy-rc.d
    trap 'sudo rm -f /usr/sbin/policy-rc.d' EXIT
    sudo apt-get install -y network-manager dnsmasq-base
    sudo rm -f /usr/sbin/policy-rc.d
    trap - EXIT
else
    sudo apt-get install -y network-manager dnsmasq-base
fi
# vcgencmd (support report only): optional
sudo apt-get install -y libraspberrypi-bin || echo "libraspberrypi-bin not available: the support report has no vcgencmd"

step "Boot configuration ($BOOT/config.txt)"
CONFIG="$BOOT/config.txt"
MODEL="$(tr -d '\0' </proc/device-tree/model)"
echo "Board: $MODEL"
[ -e "$CONFIG.chromapi.bak" ] || sudo cp "$CONFIG" "$CONFIG.chromapi.bak"
# Legacy camera stack (/dev/video0) needs the fake KMS driver; the Pi 5 has libcamera only
# (camera_auto_detect: Ubuntu's default loads the sensor's libcamera driver, which takes it from the legacy stack)
case "$MODEL" in "Raspberry Pi 5"*) ;; *) sudo sed -i -e 's/^dtoverlay=vc4-kms-v3d/dtoverlay=vc4-fkms-v3d/' \
    -e 's/^camera_auto_detect=1/camera_auto_detect=0/' "$CONFIG" ;; esac
sudo sed -i '/^gpu_mem=/d' "$CONFIG"
# Lines an older set-up appended under [all]: now in the board sections below
for line in enable_uart=1 start_x=1 gpu_mem=128 dtoverlay=pwm,pin=13,func=4 dtoverlay=miniuart-bt core_freq_min=500 \
    dtoverlay=googlevoicehat-soundcard; do
    sudo sed -i "/^${line//\//\\/}\$/d" "$CONFIG"
done
# Chromapi's block, rewritten on each run, per board ([pi4], [pi5], [pi02]):
#  - miniuart-bt: ttyAMA0 to the STM32; core_freq_min keeps the mini-UART's baud rate (Bluetooth) steady
#  - pwm: the fan on GPIO 13 (not checked on a Pi 5)
#  - googlevoicehat-soundcard: speaker and microphone (I2S)
sudo sed -i '/^# chromapi begin$/,/^# chromapi end$/d' "$CONFIG"
sudo tee -a "$CONFIG" >/dev/null <<'BLOCK'
# chromapi begin
[all]
enable_uart=1
dtoverlay=googlevoicehat-soundcard
[pi4]
start_x=1
gpu_mem=128
dtoverlay=pwm,pin=13,func=4
dtoverlay=miniuart-bt
core_freq_min=500
[pi02]
start_x=1
gpu_mem=128
dtoverlay=pwm,pin=13,func=4
dtoverlay=miniuart-bt
core_freq_min=400
[pi5]
dtparam=uart0=on
[all]
# chromapi end
BLOCK
# No Linux console on the bridge's serial port
sudo sed -i -E 's/console=(serial0|ttyAMA0),[0-9]+ ?//g' "$BOOT/cmdline.txt"

step "Groups"
sudo groupadd -f gpio
sudo groupadd -f chromapi
# dialout: serial port. gpio: PWM, flash. plugdev, input: controller. video: camera. audio. chromapi: power off.
sudo usermod -aG dialout,gpio,plugdev,input,video,audio,chromapi "$USER"

step "Python ($VENV)"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -e "$REPO[audio,rl]"  # editable: a git pull updates the code
mkdir -p "$HOME/.local/bin" && ln -sf "$VENV/bin/chromapi" "$HOME/.local/bin/chromapi"  # on PATH at next login
ACTIVATE="source $VENV/bin/activate  # chromapi: python3 is the venv's (setup_rpi.sh)"
grep -qxF "$ACTIVATE" "$HOME/.bashrc" 2>/dev/null || echo "$ACTIVATE" >> "$HOME/.bashrc"  # at next login

step "System files: services, udev, polkit, ALSA, network (deploy/install_system.sh, again after each update)"
# NetworkManager takes the Wi-Fi at the reboot: the one in use (and this SSH session) stays up until then
sudo bash "$DEPLOY/install_system.sh" "$USER" "$VENV" "$REPO"
# No unattended apt upgrade
sudo systemctl disable --now unattended-upgrades apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
# Stay on Ubuntu 24.04 LTS
[ ! -f /etc/update-manager/release-upgrades ] || sudo sed -i 's/^Prompt=.*/Prompt=never/' /etc/update-manager/release-upgrades

sudo /usr/local/sbin/chromapi-boot  # now: the name given below is the robot's

step "Done"
echo "Reboot (sudo reboot): boot configuration, groups and services apply then."
echo "Then: chromapi flash, chromapi health, and https://$(hostname).local:5000"
echo "(or https://chromapi.local:5000 when it is the only robot on the network)"
