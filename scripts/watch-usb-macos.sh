#!/usr/bin/env bash
# macOS counterpart of scripts/watch-usb-log.sh:
# Poll `ifconfig -a` every 0.2s for the SWEET CDC-ECM MAC (02:00:5e:77:ee:01)
# and assign 192.168.7.1/24 as soon as it appears.
set -euo pipefail
[[ $(id -u) -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }

prev=""
while true; do
  iface="$(ifconfig -a | awk '
    /^[a-z0-9]+:/ { cur = $1; sub(/:$/, "", cur) }
    tolower($0) ~ /ether 0?2:0?0:5e:77:ee:0?1/ { print cur; exit }
  ')"
  if [[ -n "$iface" ]]; then
    if ! ifconfig "$iface" 2>/dev/null | grep -q "inet 192.168.7.1 "; then
      ifconfig "$iface" inet 192.168.7.1 netmask 255.255.255.0 up 2>/dev/null || true
      ping -c 1 -W 300 192.168.7.2 >/dev/null 2>&1 &
    fi
    if [[ "$iface" != "$prev" ]]; then
      echo "$(date '+%Y-%m-%dT%H:%M:%S'): SWEET ECM on $iface -> 192.168.7.1/24"
    fi
  elif [[ -n "$prev" ]]; then
    echo "$(date '+%Y-%m-%dT%H:%M:%S'): SWEET ECM disconnected ($prev)"
  fi
  prev="$iface"
  sleep 0.2
done
