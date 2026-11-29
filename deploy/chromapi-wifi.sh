#!/bin/sh
# Chromapi, from the boot on (chromapi-wifi.service): the robot's own Wi-Fi when no known network answers.
#  - Makes the "chromapi-hotspot" connection of NetworkManager: named like the robot, WPA2 only, with a password of its
#    own, made once (/var/lib/chromapi/hotspot-password, shown to the signed-in owner by the page) and written in
#    /boot/firmware/chromapi-hotspot.txt (read the card on a PC). Never copied in an image: clean_image.sh removes them.
#  - No Wi-Fi network for WAIT_S, at any time (at boot, a network forgotten or out of range later): notes the networks
#    around (the radio cannot scan as a hotspot: the page lists these), then starts the hotspot. The page
#    (Settings > Wi-Fi) joins a network from there.
# Installed as /usr/local/sbin/chromapi-wifi by deploy/install_system.sh.
set -u
HOTSPOT=chromapi-hotspot
IFACE=wlan0
STATE=/var/lib/chromapi
PASSWORD_FILE=$STATE/hotspot-password
SCAN_FILE=$STATE/wifi-scan.txt
INFO_FILE=/boot/firmware/chromapi-hotspot.txt
ADDRESS=10.42.0.1  # NetworkManager's shared mode
WAIT_S=45

command -v nmcli >/dev/null || { echo "chromapi-wifi: NetworkManager is not installed"; exit 0; }
mkdir -p "$STATE"
if [ ! -s "$PASSWORD_FILE" ]; then
    (umask 077; tr -dc 'abcdefghijkmnpqrstuvwxyz23456789' </dev/urandom 2>/dev/null | head -c 12 >"$PASSWORD_FILE")
fi
chgrp chromapi "$PASSWORD_FILE" 2>/dev/null && chmod 640 "$PASSWORD_FILE"  # the app's group
password="$(cat "$PASSWORD_FILE")"
ssid="$(hostname)"

if ! nmcli -g NAME connection show | grep -qxF "$HOTSPOT"; then
    nmcli connection add type wifi ifname "$IFACE" con-name "$HOTSPOT" ssid "$ssid" connection.autoconnect no \
        802-11-wireless.mode ap 802-11-wireless.band bg 802-11-wireless.powersave 2 \
        ipv4.method shared ipv4.addresses "$ADDRESS/24" ipv6.method disabled \
        wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp \
        wifi-sec.psk "$password" >/dev/null && echo "chromapi-wifi: hotspot $ssid made"
elif [ "$(nmcli -s -g 802-11-wireless.ssid,802-11-wireless-security.psk connection show "$HOTSPOT")" != \
       "$(printf '%s\n%s' "$ssid" "$password")" ]; then
    nmcli connection modify "$HOTSPOT" 802-11-wireless.ssid "$ssid" wifi-sec.psk "$password"  # renamed robot
fi

info="Chromapi's own Wi-Fi, when it has no known network for $WAIT_S s
(or Settings > Wi-Fi in the web app):
  network:  $ssid
  password: $password
then open https://$ADDRESS:5000"
if [ -d "$(dirname "$INFO_FILE")" ] && [ "$(cat "$INFO_FILE" 2>/dev/null)" != "$info" ]; then
    printf '%s\n' "$info" >"$INFO_FILE"
fi

# Watch for good (network forgotten, box off); connecting (NM states 40-90) is not down: a join is never cut short
down=0
while true; do
    state="$(nmcli -g GENERAL.STATE device show "$IFACE" 2>/dev/null | cut -d' ' -f1)"
    if [ "${state:-0}" -lt 40 ]; then down=$((down + 1)); else down=0; fi
    if [ "$down" -ge "$WAIT_S" ]; then
        nmcli -t -e yes -f IN-USE,SSID,SIGNAL,SECURITY device wifi list ifname "$IFACE" --rescan yes >"$SCAN_FILE.new" \
            2>/dev/null && chmod 644 "$SCAN_FILE.new" && mv "$SCAN_FILE.new" "$SCAN_FILE"
        echo "chromapi-wifi: no Wi-Fi network for $WAIT_S s, starting the hotspot $ssid"
        nmcli --wait 30 connection up "$HOTSPOT" || echo "chromapi-wifi: the hotspot did not start, trying again"
        down=0
    fi
    sleep 1
done
