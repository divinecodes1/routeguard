#!/usr/bin/env bash
# Start, stop or check the PiCar OS services.
#
#   ./services.sh start   [all|os|ros]   start PiCar OS (then the ROS bridge)
#   ./services.sh stop    [all|os|ros]   stop the ROS bridge (then PiCar OS); motors and servos are reset
#   ./services.sh restart [all|os|ros]
#   ./services.sh status
#   ./services.sh logs    [os|ros]       follow the log (Ctrl+C to quit)
#
# Default target is "all". The ROS bridge (picar-ros-bridge) is skipped if it isn't installed.
# Stopping does not change start-at-boot; use "sudo systemctl disable picar-os" for that.
# Stop PiCar OS before running SunFounder's own examples: only one program can use the camera and motors.
set -euo pipefail

OS=picar-os
ROS=picar-ros-bridge

# grep without -q reads all input: with pipefail an early grep exit could SIGPIPE systemctl and read as "not installed"
installed() { systemctl list-unit-files "$1.service" --no-legend 2>/dev/null | grep "^$1.service" >/dev/null; }

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

# services for a target, in start order -> global array SVCS (runs in this shell so errors exit)
resolve() {
    SVCS=()
    case "${1:-all}" in
        all) SVCS=("$OS"); if installed "$ROS"; then SVCS+=("$ROS"); fi ;;
        os)  SVCS=("$OS") ;;
        ros) if installed "$ROS"; then SVCS=("$ROS")
             else echo "The ROS bridge service isn't installed (see ros/picar-ros-bridge.service)." >&2; exit 1; fi ;;
        *)   echo "Unknown target '$1' (use all, os or ros)." >&2; exit 1 ;;
    esac
}

show_status() {
    for svc in "$OS" "$ROS"; do
        if installed "$svc"; then
            printf '%-18s %-10s (start at boot: %s)\n' "$svc" "$(systemctl is-active "$svc" || true)" \
                "$(systemctl is-enabled "$svc" 2>/dev/null || true)"
        else
            printf '%-18s %s\n' "$svc" "not installed"
        fi
    done
    if systemctl is-active --quiet "$OS"; then
        ip=$(hostname -I | awk '{print $1}')
        echo "App: http://$ip:8080   (voice/GPS/compass: https://$ip:8443)"
    fi
}

action=${1:-}
target=${2:-all}
case "$action" in
    start)
        resolve "$target"
        for svc in "${SVCS[@]}"; do
            echo "Starting $svc..."
            sudo systemctl start "$svc"
        done
        sleep 2
        show_status ;;
    stop)
        # reverse order: the bridge goes first so it can't send commands to a stopping PiCar OS
        resolve "$target"
        for (( i=${#SVCS[@]}-1; i>=0; i-- )); do
            svc=${SVCS[i]}
            echo "Stopping $svc..."
            sudo systemctl stop "$svc"
        done
        show_status ;;
    restart)
        resolve "$target"
        for svc in "${SVCS[@]}"; do
            echo "Restarting $svc..."
            sudo systemctl restart "$svc"
        done
        sleep 2
        show_status ;;
    status)
        show_status ;;
    logs)
        case "${target}" in
            all|os) exec journalctl -u "$OS" -f ;;
            ros)    exec journalctl -u "$ROS" -f ;;
            *)      echo "Unknown target '$target' (use os or ros)." >&2; exit 1 ;;
        esac ;;
    -h|--help|help) usage ;;
    *) usage 1 ;;
esac
