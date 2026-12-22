# Release checklist (on the car)

Run these on the real car before tagging a release (for 1.0.0: `git tag v1.0.0`). The automated tests use
simulated hardware only; this list covers what they cannot. Note the result of each step; anything that does
not match the expected result blocks the release.

`<pi>` below is the car's address (for example `192.168.178.44` or `raspberrypi.fritz.box`).

## 0. Preparation

| # | Step | Expected result |
|---|---|---|
| 0.1 | Charge the battery to full first (USB-C on the Robot HAT, power switch on). | Top bar shows a full pack; "Fully charged" event. |
| 0.2 | `cd ~/Documents/project && git status && git log --oneline -1` | Clean tree on the commit being released. |
| 0.3 | `./install_service.sh` | Ends with "PiCar OS is running"; `systemctl show picar-os -p Type,WatchdogUSec` shows `notify` and `10s`. |
| 0.4 | `journalctl -u picar-os -b \| grep "PiCar OS .* starting"` and `curl -s http://127.0.0.1:8080/api/info` | Log line "PiCar OS 1.0.0 starting"; `"version": "1.0.0"`. |
| 0.5 | `python3 tools/motor_stop.py` (car on its stand) | Prints "motor controller reset". |

## 1. Service

| # | Step | Expected result |
|---|---|---|
| 1.1 | `sudo systemctl restart picar-os`, then `sudo systemctl status picar-os` | `active (running)` within about a minute (the IMX500 network upload takes 32-45 s); no traceback in the log. |
| 1.2 | Keep the app open during 1.1. | After the restart the app reconnects by itself and new events and chat replies appear without reloading the page. |
| 1.3 | Open `http://<pi>:8080` and `https://<pi>:8443` on the phone. | Both load (accept the self-signed certificate once). |
| 1.4 | `curl -s -o /dev/null -w "%{http_code}\n" -H "Host: evil.example" http://<pi>:8080/api/state` | `403`. Opening the app by IP, `raspberrypi`, `raspberrypi.local` or `raspberrypi.fritz.box` works. |

## 2. Cameras

| # | Step | Expected result |
|---|---|---|
| 2.1 | Drive view, front camera. | Live, smooth video; detection boxes appear on people/objects. |
| 2.2 | Rear camera button (and reverse with the joystick if "Switch to it while reversing" is on). | Rear video appears within about 1 s; the badge says "Rear camera". |
| 2.3 | `curl -s http://127.0.0.1:8080/api/state \| python3 -m json.tool \| grep -E '"(frame_age\|stale\|stalled\|stalls)"'` | Front: `frame_age` well under 1, `stale` false, `stalled` false, `stalls` 0. Rear: present; `stale` false while idle. |
| 2.4 | Frozen-camera recovery. A freeze cannot be forced safely; after every long session check `journalctl -u picar-os \| grep -iE "stalled\|delivers frames again\|camera not delivering"` and `stalls` in `/api/state`. | Normally nothing. If a stall happened: a "stalled ... reopening" error, then "delivers frames again", `stalled` false again, the Drive view showed "Front camera stalled - reconnecting" only meanwhile, and autopilot was limited to 20 % until frames returned. |

## 3. Stopping

| # | Step | Expected result |
|---|---|---|
| 3.1 | **Lift the car or put it on a stand (wheels off the ground) for 3.1-3.3.** Manual: drive forward slowly, press STOP (or Space). | Wheels stop at once; button shows RESUME; "EMERGENCY STOP" event; mode switches to Manual; autopilot modes are refused while it is on. |
| 3.2 | With a PIN set (section 7): open the app in a private tab without entering the PIN and press STOP. Then press RESUME. | STOP works without the PIN; RESUME asks for the PIN. |
| 3.3 | Collision stop (wheels still off the ground): Manual, joystick forward, then hold a hand or a box about 15 cm in front of the ultrasonic sensor. | Forward drive is blocked and the reason is shown on screen; reversing still works. |
| 3.4 | Stop the service while driving slowly on the stand: `sudo systemctl stop picar-os`. | Wheels stop immediately; `journalctl -u picar-os` shows "shutting down" and the ExecStopPost motor reset. Start it again afterwards. |

## 4. Driving

| # | Step | Expected result |
|---|---|---|
| 4.1 | On the floor, Manual: drive forward, back, left, right; release the joystick. | Smooth control; the car stops within 0.6 s of releasing or losing the phone connection. |
| 4.2 | Explore (avoid) mode in a clear room, then stop it. | Drives, steers around obstacles, stops when switched back to Manual. |

## 5. Map and GPS

| # | Step | Expected result |
|---|---|---|
| 5.1 | Map tab. | OpenStreetMap tiles load (no grey/blocked tiles). |
| 5.2 | Outdoors with a GPS fix (phone GPS over HTTPS, or the GPS module): wait for the fix, then drive about 4 m straight. | Fix with accuracy shown; after about 4 m the car's heading appears and points the right way. |
| 5.3 | With the online AI agent, indoors without a fix, ask "drive to latitude 48.1, longitude 11.5". | It refuses: it needs a GPS fix first. The car does not move. |

## 6. Voice (owner-initiated only)

| # | Step | Expected result |
|---|---|---|
| 6.1 | Garage › Settings: turn **Enable voice input and output** on (leave "Always listen for Hey car" off). | Takes effect without a restart; `journalctl -u picar-os` shows no "voice listener unavailable". The microphone stays closed until you press Talk. |
| 6.2 | Press **Talk** and say "what do you see?". | The app shows it listening, then the car answers; nothing is picked up without pressing Talk. |
| 6.3 | Turn voice off again, then press Talk. | Nothing is recorded or spoken; queued speech is dropped. |

## 7. Security

| # | Step | Expected result |
|---|---|---|
| 7.1 | Optional PIN: `sudo systemctl edit picar-os`, add `[Service]` and `Environment=PICAR_OS_PIN=<6+ digits>`, then `sudo systemctl restart picar-os`. | The app asks for the PIN on the first control action and works after entering it. |
| 7.2 | Enter 5 different wrong PINs from one phone, then the right one. | After the 5th wrong PIN a warning event names the address and every request, even with the right PIN, answers "Too many wrong PINs - try again in N s" (HTTP 429); after 60 s the right PIN works. STOP still works during the lockout. |

## 8. Data

| # | Step | Expected result |
|---|---|---|
| 8.1 | Drive view: Record, drive for about 20 s, then Save. | Recording bar counts steps for both cameras; no "camera frozen" warning. |
| 8.2 | `python3 training/vla/convert_to_lerobot.py qa --src data/teleop` | The new episode is listed as success with front (and rear) images and no broken images. Never delete episodes in `data/teleop`. |

## 9. Battery

| # | Step | Expected result |
|---|---|---|
| 9.1 | When the battery is really low (at or below the critical level, 8 % by default), try to start an autopilot mode. | Refused with "Battery is critically low ... please charge me"; Manual is capped at 40 %. A low-battery warning came earlier at 20 %. |

## 10. Reboot

| # | Step | Expected result |
|---|---|---|
| 10.1 | `sudo reboot` (car on its stand). | The wheels do not move during boot; after about a minute `sudo systemctl status picar-os` shows `active (running)` and the app loads. |
| 10.2 | `sudo systemctl status picar-os picar-motor-stop` | `picar-os` active (running) without restarts in the log; `picar-motor-stop` ran at boot (inactive/exited, success). |

When everything matches: `git tag v1.0.0` (and `git push --tags` if the repository is shared).
