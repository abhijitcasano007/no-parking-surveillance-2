# Automated No-Parking Surveillance System

##Demo
https://github.com/user-attachments/assets/5473d40f-3a13-4c80-98ef-c7e87a997bf2

A computer-vision system that watches a no-parking zone in a recorded video, detects any vehicle that stays parked there for **30 seconds**, reads its **Indian number plate**, identifies the **registered owner or rider** (by plate, or by face if there is no helmet), saves **photo evidence**, and sends **Telegram alerts** with the photo, time and location to the officers and the person.

**Hardware used:** an iPhone 15 Pro (to record the video) and a MacBook (to run the system).

**Tech stack:** Python · OpenCV · Ultralytics YOLO11 · ByteTrack · EasyOCR · OpenCV YuNet + SFace (faces) · SQLite · Streamlit · Telegram Bot API · Twilio SMS (optional)

---

## Contents

1. [What the project does](#1-what-the-project-does)
2. [How it works](#2-how-it-works)
3. [Project structure](#3-project-structure)
4. [One-time setup (Mac)](#4-one-time-setup-mac)
5. [Full process, step by step](#5-full-process-step-by-step)
6. [Demo for faculty, step by step](#6-demo-for-faculty-step-by-step)
7. [Demo results](#7-demo-results)
8. [Settings (config.yaml)](#8-settings-configyaml)
9. [Troubleshooting](#9-troubleshooting)
10. [Privacy](#10-privacy)
11. [Limitations and future work](#11-limitations-and-future-work)
12. [Viva questions and answers](#12-viva-questions-and-answers)

---

## 1. What the project does

| # | Feature | Details |
|---|---|---|
| 1 | **Detects vehicles** | Cars, motorcycles, buses and trucks, using YOLO11. |
| 2 | **Tracks each vehicle** | Gives every vehicle an ID and follows it across frames (ByteTrack). |
| 3 | **No-parking zone** | You draw the zone once by clicking its corners. |
| 4 | **Parking rule** | A vehicle that stays **still inside the zone for 30 s** is a violation. Short stops and vehicles passing through are ignored. If someone walks in front of it for up to 5 s, the timer keeps running. |
| 5 | **Reads the number plate** | Reads it **while the vehicle enters** (before it turns sideways), fixes OCR mix-ups (O/0, B/8, S/5…), accepts only valid Indian formats (`KA01AB1234`, `DL3CAB1234`, `22BH1234AA`, two-line bike plates) and keeps the most common reading across frames. |
| 6 | **Late plate update** | If the plate becomes readable only later (e.g. when the vehicle leaves), the record is updated and a follow-up alert is sent. |
| 7 | **Identifies the person** | From a list of **registered people who agreed**: first by **number plate**, otherwise by **face** if the rider wasn't wearing a helmet. |
| 8 | **Saves evidence** | Annotated full-scene photo + vehicle close-up, saved by date. Every violation is logged in a SQLite database. |
| 9 | **Alerts officers** | Telegram photo with vehicle, plate, person, **location + Google Maps link**, time and how long it was parked. Optional SMS copies. |
| 10 | **Notifies the person** | Telegram message (or SMS) to the registered person asking them to move the vehicle. |
| 11 | **Dashboard** | Web page listing all violations, search by plate, photos, CSV download. |
| 12 | **Smooth result video** | Annotated output video at normal speed with boxes, timers, plates and names. |
| 13 | **Tests** | 25 automated tests for the parking rule, plate reading, zone, registry and messages. |

---

## 2. How it works

```
Recorded video
   │
   ▼
1. Read frames (about 4 per second are analysed)
   │
   ▼
2. YOLO11 finds vehicles  ──►  3. ByteTrack gives each one an ID
   │
   ▼
4. Is the vehicle inside the no-parking zone?
   │            └── while it approaches/enters: read plate (EasyOCR) + check face (YuNet/SFace)
   ▼
5. Has it stayed still in the zone for 30 s?
   │
   ▼  YES = VIOLATION
6. Save evidence photos + log in violations.db
   │
   ├──► 7. Identify person (plate → registry, else face → registry)
   │
   ├──► 8. Officers: Telegram photo + plate + person + location + map link + time
   │
   └──► 9. Person: Telegram / SMS notice
```

| Step | What happens | Code |
|---|---|---|
| Read video | Reads the recording frame by frame; analyses ~4 frames/s but draws every frame so the output is smooth. | `nopark/stream.py`, `main.py` |
| Zone | Zone is stored as a polygon in 0–1 coordinates, so it works at any resolution. | `zone_picker.py`, `nopark/zone.py` |
| Detect + track | YOLO11n (pre-trained on COCO) + ByteTrack. | `nopark/detector.py` |
| Parking rule | Stays inside the zone and moves less than 12% of its own size for 30 s → violation. Handles hidden vehicles (5 s grace) and tracker ID changes. | `nopark/parking.py` |
| Plate reading | Crop vehicle → grayscale, resize, contrast boost → EasyOCR → clean text → fix mix-ups by position → check Indian format and state code → vote across frames. | `nopark/plates.py` |
| Face matching | Finds the rider's face above the vehicle → 128-number face embedding → compares with registered people (similarity ≥ 0.45 in 2+ frames). | `nopark/faces.py` |
| Registry | People who agreed: name, phone, Telegram id, plates, face embeddings. | `nopark/registry.py`, `tools/enroll_person.py` |
| Evidence + log | Photos in `violations/<date>/`, records in `violations.db`. | `nopark/evidence.py` |
| Alerts | Officer and person messages, Telegram and Twilio SMS. | `nopark/notify.py`, `nopark/alerts.py` |
| Dashboard | Streamlit web page. | `dashboard.py` |

---

## 3. Project structure

```
no-parking-surveillance/
├── main.py                     main program (run this)
├── zone_picker.py              draw the no-parking zone
├── dashboard.py                web dashboard of violations
├── config.yaml                 all settings
├── zone.json                   zone matching the demo videos
├── requirements.txt            Python packages
├── train_plate_detector.ipynb  optional: train a plate detector on Google Colab
├── models/
│   ├── yolo11n.pt                          vehicle detection
│   ├── face_detection_yunet_2023mar.onnx   face detection
│   └── face_recognition_sface_2021dec.onnx face recognition
├── nopark/                     the system's code
│   ├── stream.py      video reading
│   ├── zone.py        zone polygon
│   ├── detector.py    YOLO + ByteTrack
│   ├── parking.py     30-second parking rule
│   ├── plates.py      number plate reading
│   ├── faces.py       face matching
│   ├── registry.py    registered people
│   ├── evidence.py    photos + database
│   ├── notify.py      officer/person messages, SMS
│   ├── alerts.py      Telegram
│   ├── overlay.py     drawing boxes and labels
│   └── config.py      loads config.yaml
├── tools/
│   ├── enroll_person.py   register / list / remove people
│   └── extract_frames.py  save frames from a video (for training data)
├── tests/                 automated tests
├── recordings/            put your videos here
└── demo/                  demo result videos + evidence images
```

Created when you run it: `violations/` (evidence photos), `violations.db` (log), `registry/` (registered people).

---

## 4. One-time setup (Mac)

Open the project folder in **VS Code** (File → Open Folder), then **Terminal → New Terminal**.

**1. Check Python** (needs 3.10 or newer):
```bash
python3 --version
```
If missing, install Python from python.org.

**2. Create the environment and install packages:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Fix internet certificates** (python.org Python on Mac needs this once, otherwise model downloads fail):
```bash
open "/Applications/Python 3.14/Install Certificates.command"
```
(Use your Python version number in the path.)

**4. Check everything works:**
```bash
pytest
```
You should see `25 passed`.

**Every time you come back:** open a terminal and run `source .venv/bin/activate` first. The line must start with **(.venv)**.

---

## 5. Full process, step by step

### Step 1 – Record the video (iPhone)
- Settings → Camera → Formats → **Most Compatible**; Record Video → **4K 60 fps** (60 fps reduces blur).
- Phone **high and steady** (tripod/railing), **landscape**, facing the parking spot from 3–8 m.
- Long-press on the spot until **AE/AF LOCK** appears, then record.
- Plan for a 2-minute clip: empty spot → vehicle rides in **slowly, plate facing the camera** → parks **40 s** → leaves → a short 15 s stop → a ride-through.
- AirDrop to the Mac and put it in `recordings/`.

### Step 2 – Draw the no-parking zone
```bash
python zone_picker.py --source recordings/IMG_4634.MOV
```
Left-click the corners of the area (make it slightly bigger than the spot), right-click to undo, **S** to save, **Q** to quit. (The included `zone.json` already fits the demo videos.)

### Step 3 – Set the location
In `config.yaml`:
```yaml
location:
  name: "Basement parking, Block A"
  latitude: 12.9716
  longitude: 77.5946
```
Google Maps → long-press the place → copy the two numbers.

### Step 4 – Set up Telegram alerts
1. Telegram → **@BotFather** → `/newbot` → choose a name and a username ending in `bot` → copy the **token** (keep it secret).
2. Open your bot, tap **Start**, send `hi`.
3. Get your chat id:
   ```bash
   curl -s "https://api.telegram.org/bot<TOKEN>/getUpdates"
   ```
   Find `"chat":{"id": NUMBER`.
4. Save both:
   ```bash
   echo 'export TELEGRAM_BOT_TOKEN="YOUR_TOKEN"' >> ~/.zshrc
   echo 'export TELEGRAM_CHAT_ID="YOUR_CHAT_ID"' >> ~/.zshrc
   source ~/.zshrc
   ```
5. Test:
   ```bash
   curl -s "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/sendMessage" -d chat_id=$TELEGRAM_CHAT_ID -d text="Test"
   ```

### Step 5 – Register a person (with their consent)
The person sends `hi` to your bot. Find everyone's chat id:
```bash
curl -s "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/getUpdates" | python3 -c "import sys,json; [print(u['message']['chat']['first_name'], u['message']['chat']['id']) for u in json.load(sys.stdin)['result'] if 'message' in u]"
```
Register them (phone with **no spaces**; `--times` = seconds in the video where their face is clear; or use `--photos a.jpg b.jpg`):
```bash
python tools/enroll_person.py add --name "Albin" --phone +91XXXXXXXXXX \
    --telegram-chat-id YOUR_CHAT_ID --plates KL59D0588 \
    --video recordings/IMG_4634.MOV --times 15 18 20 --consent
python tools/enroll_person.py list
```
To remove someone: `python tools/enroll_person.py remove --id p001`

### Step 6 – Run the system
```bash
python main.py --source recordings/IMG_4634.MOV --no-window
```
- Takes several minutes for a 2-minute 4K video. Don't type in the terminal while it runs (no `%` prompt = still running).
- To also save a smooth annotated video, set `save_output_video: "demo_output.mp4"` in `config.yaml` first.
- To watch it live in a window, leave out `--no-window` (it will be slower/choppy).

### Step 7 – See the results
- **Terminal:**
  ```
  [VIOLATION #1] motorcycle ID 8 | plate: KL59D0588 | person: Albin (number plate) | parked 30s
  [run] Done in 555 s. 1 violation(s) logged to violations.db
  ```
- **Telegram (officers):** evidence photo + plate + person + location + map link + time.
- **Telegram (person):** "Dear Albin, your motorcycle (KL59D0588) was parked in a no-parking zone…"
- **Evidence photos:** `violations/<date>/…_frame.jpg` and `…_vehicle.jpg`.
- **Database:** `violations.db`.

### Step 8 – Dashboard
```bash
streamlit run dashboard.py
```
Opens in the browser: totals, table, search by plate, photos, CSV download. Stop with Ctrl+C.

### Step 9 – Tests
```bash
pytest
```

### Optional – SMS
Sign up at twilio.com (free trial can only text verified numbers), then:
```bash
echo 'export TWILIO_ACCOUNT_SID="AC..."' >> ~/.zshrc
echo 'export TWILIO_AUTH_TOKEN="..."' >> ~/.zshrc
echo 'export TWILIO_FROM_NUMBER="+1..."' >> ~/.zshrc
source ~/.zshrc
```
Officer SMS numbers go in `config.yaml` → `notifications.officer_sms`. People without a Telegram id get an SMS instead.

### Optional – Better plate reading
Open `train_plate_detector.ipynb` in Google Colab (free GPU), follow the cells, save the result as `models/plate.pt`. The system uses it automatically.

---

## 6. Demo for faculty, step by step

**Total: about 15 minutes.**

### The day before
1. Make sure Telegram works (Step 4 test message).
2. In Finder, move `violations.db` and the `violations` folder to the Trash so the demo starts at violation #1.
3. Practise the full demo once.
4. Ask the registered person (Albin) to keep his phone with him, or keep a screenshot of his message.

### On the day – open beforehand
VS Code with the project, Telegram on your phone, and `demo/result_IMG_4634.mp4` ready.

| # | Time | What to do | What to say |
|---|---|---|---|
| 1 | 1 min | Introduce | "Vehicles in no-parking zones block traffic and manual checking is slow. My system watches the zone, detects vehicles parked over 30 seconds, reads the plate, identifies the owner and alerts officers and the owner." |
| 2 | 30 s | Start the run: `source .venv/bin/activate` then `python main.py --source recordings/IMG_4634.MOV --no-window` | "This takes a few minutes, so I'll explain while it runs." |
| 3 | 3 min | Play `demo/result_IMG_4634.mp4` | Point out: box + ID when the bike enters → plate read on entry → amber timer → red **VIOLATION** at 30 s → short stop and ride-through **not** fined. |
| 4 | 3 min | Open this README, section 2 | Walk through: detect → track → zone → 30 s rule → plate → identify → evidence → alerts. |
| 5 | 2 min | When the terminal shows `[VIOLATION #1]` | Show your Telegram (photo, plate, person, location, time), tap the map link, show the person's message. |
| 6 | 1 min | Open `violations/` photo, then `streamlit run dashboard.py` | "Every violation is saved with photo proof and searchable." |
| 7 | 1 min | Play `demo/result_IMG_4635.mp4` | "Here the plate was blurred and the rider isn't registered. The fine and alert still happen, and it doesn't wrongly name anyone." |
| 8 | 30 s | Run `pytest` | "25 automated tests pass." |
| 9 | 1 min | Section 10–11 | Privacy (consent, local storage) and future work. |

---

## 7. Demo results

Two 2-minute videos, iPhone 15 Pro (4K, 30 fps), basement car park, one motorcycle (KL59D0588), 30-second rule.

| | Video 1 (`IMG_4634`) | Video 2 (`IMG_4635`) |
|---|---|---|
| Scenario | Rides in plate-first, parks, rider walks away; then a short stop and a ride-through | Rides in fast and turns, parks sideways, leaves sideways; then a short stop by a different rider |
| Fine | Yes, after 30 s parked | Yes, after 30 s parked |
| Plate | **KL59D0588** – read on entry | Not read – visible ~1 s, motion-blurred in low light |
| Person | **Albin** – identified by number plate (and by face in a face-only test, similarity 0.75) | Not identified – rider not registered (correct) |
| Short stop / ride-through | Not fined ✓ | Not fined ✓ |
| Alerts | Officer + person Telegram messages sent | Officer alert sent |

Files in `demo/`:
- `result_IMG_4634.mp4`, `result_IMG_4635.mp4` – smooth annotated result videos (made during testing with a test registration, so the label shows "Test Rider A").
- `evidence_IMG_4634.jpg`, `evidence_IMG_4635.jpg` – the evidence photos saved for each fine.

---

## 8. Settings (`config.yaml`)

| Setting | Default | Meaning / when to change |
|---|---|---|
| `source` | `recordings/IMG_4634.MOV` | Video to check (or use `--source`). |
| `parking.limit_seconds` | 30 | How long a vehicle may stand still before it's a violation. |
| `parking.move_tolerance` | 0.12 | Movement allowed while "parked" (12% of vehicle size). Raise if parked vehicles keep resetting. |
| `parking.lost_grace_seconds` | 5 | Keeps the timer if the vehicle is hidden briefly. |
| `conf` | 0.35 | Detection confidence. Lower if vehicles are missed, raise if false boxes appear. |
| `process_fps` | 4 | Frames analysed per second. Lower to 2 on a slow laptop. |
| `zone_point` | center | `center` for high cameras, `bottom` for eye-level. |
| `plates.read_area_margin` | 0.5 | Also reads plates in a 50% bigger area around the zone, so plates are caught on entry. |
| `plates.read_every_seconds` | 0.25 | How often a plate is read. Raise to 0.5–1 on a slow laptop. |
| `faces.match_threshold` | 0.45 | Face similarity needed. Raise (0.55) if wrong people match. |
| `faces.min_matches` | 2 | Frames a face must match in. |
| `location` | – | Name + coordinates sent with every alert. |
| `notifications.officer_sms` | [] | Officer phone numbers for SMS copies. |
| `save_output_video` | "" | File name to save the annotated video. |
| `smooth_output` | true | Draws on every frame so the output video plays smoothly. |

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `command not found: python` | Run `source .venv/bin/activate` first. |
| `bad interpreter` / `.Trash` in an error | The terminal is using an old environment. Close all terminals, open a new one, `rm -rf .venv`, then repeat setup step 2. |
| `CERTIFICATE_VERIFY_FAILED` | Run the Install Certificates command (setup step 3). |
| Spinning rainbow wheel | Normal while processing 4K video. Wait, or use `--no-window`. |
| Choppy live window | Normal (only ~4 frames/s are analysed). Use `save_output_video` for a smooth video. |
| Telegram `Error 401 Unauthorized` | Wrong or revoked bot token. Save the current token again (Step 4) and open a new terminal. |
| Commands I typed did nothing | You typed while the program was running. Wait for the `%` prompt or press Ctrl+C. |
| `unrecognized arguments` when registering | Remove spaces in the phone number: `+919876543210`. |
| Plate never read | Plate must be sharp and ~100 px wide: ride in slowly, record at 60 fps, add light, train `models/plate.pt`. |
| Same vehicle fined twice | It left the zone in between. Draw the zone a little bigger. |
| Person not identified by face | Face must be front-facing without a helmet. Register with clearer photos. |

---

## 10. Privacy

- Number plates and faces are personal data (India's DPDP Act, 2023).
- Only people who **agreed** are registered (`--consent` is required). Faces are stored as numbers (embeddings), not photos, in `registry/` on this computer only. Anyone can be removed with `enroll_person.py remove`.
- Faces of unregistered people are never stored.
- Messages to people are a **notice**; an officer confirms any fine from the photo evidence.
- `violations/`, `violations.db`, `registry/`, `recordings/` and `demo/` are in `.gitignore`, so they are not uploaded to GitHub. Blur plates and faces before sharing videos publicly.
- Never share or screenshot the Telegram bot token. If it leaks, revoke it in @BotFather.

---

## 11. Limitations and future work

**Limitations**
- Plates can't be read if they never face the camera or are motion-blurred (low light).
- Face matching needs no helmet, a front-facing face and good enrolment photos.
- A 2-minute 4K video takes several minutes to process on a laptop CPU.

**Future work**
- Live camera mounted on the no-parking signboard (Raspberry Pi or CCTV camera, solar power, 4G).
- Trained plate detector and IR lighting for night.
- Second camera angle for vehicles that hide their plate.
- Multiple zones and cameras feeding one dashboard.

---

## 12. Viva questions and answers

| Question | Answer |
|---|---|
| How do you decide a vehicle is parked, not just stopped? | It must stay inside the zone and move less than 12% of its own size for 30 s. Any real movement restarts the timer. |
| What if someone walks in front of the vehicle? | The timer is kept for up to 5 s while the vehicle is hidden; if the tracker gives it a new ID at the same spot, it's matched back. |
| Why read the plate on entry? | Riders can park sideways to hide the plate; on entry the plate usually faces the camera. |
| How do you handle OCR mistakes? | Position-based fixes (O/0, I/1, B/8, S/5, Z/2, G/6), Indian format and state-code checks, and voting across many frames. |
| What if the plate is never readable? | The violation is still logged with photos and officers are alerted; the face is checked if visible. |
| Plate vs face identification? | Plate identifies the **owner** (reliable); face identifies the **rider** (less reliable, only without a helmet). Plate is checked first. |
| Which models? | YOLO11n (vehicles), ByteTrack (tracking), EasyOCR (text), YuNet + SFace (faces). |
| Why YOLO11n? | Small and fast enough for a laptop CPU, pre-trained on cars, bikes, buses and trucks. |
| How is privacy handled? | Consent-based registry, embeddings not photos, local storage, notices not automatic fines. |
| What was the hardest case? | Video 2: low light and a fast turn blurred the plate, and the rider wasn't registered. The system still logged the violation without naming the wrong person. |
