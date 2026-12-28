# Ai-Cam (Phase 1 — Remote CP Plus ezyKam+ Cloud Surveillance)

Monitor your **CP Plus ezyKam+ Wi-Fi camera** from an **Oracle Cloud server**—with **zero extra computer or router setup in the village**—and receive instant **Telegram suspect alerts** with annotated snapshots and video clips.

---

## Why Python?

This project uses **Python 3.11+ + PyAV (`libx264`)**:
- **EzyKam+ Cloud WebRTC (`aiortc` + `aiomqtt`):** Connects to `web.ezykam.com` over MQTT-over-WSS and WebRTC (no RTSP, no port forwarding, no village PC required).
- **Fast Local AI (`ultralytics` YOLO + OpenCV motion gate):** Runs free on your Oracle ARM (2 OCPU / 12 GB RAM) server. OpenCV motion pre-filtering skips idle frames so CPU stays low, while a periodic heartbeat ensures stationary people aren't missed.
- **Native MP4 Recording (`PyAV` / `libx264`):** Records 24/7 or scheduled time-to-time `.mp4` segments plus 10-second pre/post-event alert clips playable directly inside Telegram.
- **Optional Gemini Vision Check:** When a person is detected, optionally sends that snapshot to Gemini Flash to describe what the person is doing and filter false alarms.

---

## What Phase 1 Supports (vs Phase 2)

| Feature | Phase 1 (Available Now — No Village Visit) | Phase 2 (When You Visit the Village) |
| :--- | :--- | :--- |
| **Connection** | `ezykam_cloud` (`web.ezykam.com` QR login) | Direct RTSP + ONVIF via Router WireGuard VPN / Public IP |
| **24/7 & Time-to-Time Recording** | ✅ Saved safely on Oracle Cloud disk | ✅ Saved on Oracle Cloud disk |
| **AI Suspect Detection + Telegram Photo & Clip** | ✅ Local YOLO + optional Gemini Vision | ✅ Same AI pipeline |
| **Auto-Rotate** | ✅ Cloud PTZ timed sweep (`PATROL_ENABLED=true`) + app Motion Tracking | ✅ ONVIF preset patrol + power-cut re-home |
| **Session Renewal** | Scan QR sent to Telegram every ~3 days | ✅ Permanent (no cloud expiry) |

---

## Quick Setup on Oracle Cloud (Ubuntu ARM 2 OCPU / 12 GB)

### 1. Create Your Telegram Bot (1 minute)
1. Open Telegram and message **`@BotFather`** → send `/newbot` → copy your **`TELEGRAM_BOT_TOKEN`**.
2. Leave `TELEGRAM_CHAT_ID=` empty if you want — **sending `/start` to your bot pairs your chat automatically!** (Or look up your ID with `@userinfobot`.)

### 2. Install on Your Oracle Server
```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-dev git pkg-config \
    libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev \
    libswscale-dev libopus-dev libsrtp2-dev

sudo mkdir -p /opt/ai-cam
sudo chown "$USER":"$USER" /opt/ai-cam
git clone https://github.com/Ankushsup/Ai-Cam.git /opt/ai-cam
cd /opt/ai-cam

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
# Recommended for local YOLO person detection:
# (On x86_64 Linux PCs without GPU, install CPU torch first to avoid 2.5GB CUDA download:)
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics
```

### 3. Configure `.env`
```bash
cp .env.example .env
nano .env
```
Fill in at minimum:
```env
TELEGRAM_BOT_TOKEN=123456:ABC...
TELEGRAM_CHAT_ID=
EZYKAM_STREAM_PROFILE=sub
RECORDING_MODE=24x7
RECORDING_FPS=5
AI_ENABLED=true
AI_SCHEDULE=24x7
MAX_STORAGE_GB=40
TIMEZONE=Asia/Kolkata
```

### 4. Run & Scan the QR Code From Telegram
```bash
python -m ai_cam
```
1. Open your Telegram bot and tap **`Start`** (`/start`) — your bot pairs to your Telegram account and immediately sends a **QR code image**.
2. Open the **`ezyKam+`** app on your phone → tap **`+` / Scan** → scan the QR code.
   *(Tip: If `ezyKam+` is on the same phone, view the Telegram QR on your laptop / Telegram Web and scan it.)*
3. Once approved, Ai-Cam saves your session to `data/session/ezykam_session.json` and starts streaming, recording, and watching for suspects!

### 5. Run 24/7 as a Background Service (`systemd`)
Edit `User=` in [`deploy/ai-cam.service`](deploy/ai-cam.service) if your Oracle user is not `ubuntu` (e.g., `opc` or `ubuntu`), then:
```bash
sudo cp deploy/ai-cam.service /etc/systemd/system/ai-cam.service
sudo systemctl daemon-reload
sudo systemctl enable --now ai-cam
sudo journalctl -u ai-cam -f
```

---

## Telegram Bot Commands

* `/status` — Camera online state, stream resolution/FPS, patrol status, session age (~3-day countdown), recording mode, and disk usage
* `/snap` — Instant live snapshot photo
* `/clip` — Record and send a live MP4 video clip
* `/move left|right|up|down` — Rotate camera remotely and send a snapshot
* `/patrol on|off` — Enable or pause 24/7 auto-rotate patrol
* `/arm` / `/disarm` — Enable or pause AI suspect alerts
* `/ignore` (`hours` | `clear`) — Mute a false-alarm spot (e.g., hanging clothes) for N hours or clear mutes
* `/record 24x7` | `schedule` | `event` | `off` — Switch recording mode remotely
* `/login` — Send a fresh QR code to connect or renew the 3-day `ezyKam+` session

---

## Running Tests Locally

```bash
pip install -e ".[dev]"
pytest
```

## License & Attribution

Licensed under the MIT License ([`LICENSE`](LICENSE)). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for attribution of the `ezyKam+` web protocol layer adapted from [`JerryInd/EzyKam-HA-integration`](https://github.com/JerryInd/EzyKam-HA-integration).
