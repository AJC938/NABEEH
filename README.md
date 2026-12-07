<p align="center">
  <img src="brand/nabeeh-banner.png" alt="NABEEH: Find the missing in the crowd" width="100%">
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/nabeeh-lockup-dark.svg">
    <img src="brand/nabeeh-lockup-light.svg" alt="NABEEH نبيه" height="56">
  </picture>
</p>

<h3 align="center">Enhancing Emergency Situational Awareness in High-Density Public Areas</h3>

<p align="center">
  Senior Design Project · EE 499 · Team 07 · King Abdulaziz University · December 2026
</p>

<p align="center">
  <a href="https://drive.google.com/file/d/14VyzUzOTeZKZvkb4FFnedVUzI3OC6aBY/view">
    <img src="media/nabeeh-preview.gif" alt="NABEEH preview: click to watch the full demo video" width="90%">
  </a>
  <br>
  <a href="https://drive.google.com/file/d/14VyzUzOTeZKZvkb4FFnedVUzI3OC6aBY/view"><b>▶ Watch the full demo video</b></a> ·
  <a href="docs/NABEEH-Final-Presentation.pdf">Final presentation (PDF)</a> ·
  <a href="docs/TECHNICAL.md">Technical deep dive</a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-0a0b0d?logo=python&logoColor=6ccaff">
  <img alt="YOLO" src="https://img.shields.io/badge/Detector-YOLO11s-0a0b0d">
  <img alt="Tracker" src="https://img.shields.io/badge/Tracker-ByteTrack-0a0b0d">
  <img alt="Re-ID" src="https://img.shields.io/badge/Re--ID-OSNet%20%2B%20DIFFER-0a0b0d">
  <img alt="Dashboard" src="https://img.shields.io/badge/Dashboard-Streamlit-0a0b0d?logo=streamlit&logoColor=6ccaff">
  <img alt="Tests" src="https://img.shields.io/badge/tests-579%20passing-ffd43b">
</p>

---

## Contents

1. [The problem](#1-the-problem) · 2. [Our solution](#2-our-solution)
3. [Objectives and how we measure them](#3-objectives-and-how-we-measure-them)
4. [Constraints and standards](#4-constraints-and-standards)
5. [Choosing the design](#5-choosing-the-design)
6. [System architecture and network](#6-system-architecture-and-network)
7. [Hardware](#7-hardware)
8. [The AI pipeline](#8-the-ai-pipeline) · [The identity algorithm](#the-identity-algorithm)
9. [The dashboard](#9-the-dashboard)
10. [Engineering numbers](#10-engineering-numbers)
11. [Testing and results](#11-testing-and-results)
12. [Impact, ethics and next steps](#12-impact-ethics-and-next-steps)
13. [Repository layout](#13-repository-layout) · 14. [Run it](#14-run-it) · 15. [Team](#15-team)

---

## 1. The problem

In crowded places such as malls, stadiums and large gatherings, emergencies are noticed too late. Operators watch many camera feeds at once, finding one lost person means replaying camera after camera, and a fall or an overcrowded area is often seen only after it has escalated.

## 2. Our solution

**NABEEH** (نبيه, "the attentive one") turns the cameras a venue already has into an early-warning assistant. It watches every feed for the operator, gives each person one anonymous number (`P-number`) across all cameras, and raises crowd and fall alerts with evidence. NABEEH never uses names or face recognition to identify people, and the **operator always makes the final decision**.

<p align="center"><img src="docs/diagrams/overview.png" width="100%" alt="Problem to solution"></p>

## 3. Objectives and how we measure them

The high-level goal supports safer mass gatherings, faster decisions and Edge AI for Vision 2030. We split it into three measurable objectives:

| Objective | Design specification (pass criteria) |
|---|---|
| **LLO-1 · Detect events** | Accuracy ≥ 85% · false alerts ≤ 15% |
| **LLO-2 · Keep one identity** | ≥ 54/60 correct handoffs between cameras · 0 wrong merges · typed, timed event records |
| **LLO-3 · Deliver on time** | Alert ≤ 3 s · ≥ 10 FPS per camera · data loss ≤ 5% · ≥ 60 min continuous run |


## 4. Constraints and standards

| Constraint | Limit |
|---|---|
| Budget | SAR 3,000 for hardware |
| Power | 6.5 W per camera |
| Privacy | Record only with consent |
| Installation | Two fixed cameras |
| Environment | Indoor |

| Standard | How it shaped the design |
|---|---|
| **IEEE 802.3af** (Power over Ethernet) | One cable powers each camera and carries its video |
| **IETF RFC 7826** (RTSP 2.0) | How we read both camera streams |
| **IEC 62676-4** (video surveillance) | Camera placement and coverage |
| **Saudi PDPL** (personal data protection) | Anonymous IDs, consent, limited access |


## 5. Choosing the design

We compared three concepts: an **aerial drone**, **fixed CCTV** and a **smartphone app**. The drone was rejected for safety: it can fall on the crowd, flying over people is not permitted, and it is hard to use indoors (risk score 15 vs 8 for CCTV). Fixed CCTV has no flying hardware, works indoors and uses cameras that sites already have.

**Two key choices:**

- **Why a Mac mini?** It ran both cameras at **18.9 FPS** (need ≥ 10) with everything local. The Jetson Orin Nano we tried first was not fast enough for the full model set.
- **Why a 0.82 identity threshold?** Views of the same person scored 0.89–0.96 and different people at most 0.78, so 0.82 sits in the gap. See [the identity algorithm](#the-identity-algorithm).

## 6. System architecture and network

<p align="center"><img src="docs/diagrams/architecture.png" width="100%" alt="System architecture and network"></p>

| Layer | What we used | Why |
|---|---|---|
| Input | 2 × Hikvision IP cameras, main stream (channel 101) | Live video from two fixed views |
| Power + network | TP-Link PoE switch, **IEEE 802.3af** | One cable per camera carries power and video |
| Streaming | **RTSP over TCP** (RFC 7826), decoded by FFmpeg to 960 × 540 | TCP avoids broken frames from lost packets |
| Addressing | Fixed IPs on one local subnet (`192.168.1.x`) | Cameras are always found at the same address |
| Processing | Mac mini M4 runs the whole AI pipeline | Nothing leaves the site (Saudi PDPL) |
| Output | Dashboard at `127.0.0.1:8502` | Camera logins are typed in and kept in memory only |

## 7. Hardware

<p align="center">
  <img src="media/hardware/demo-tower.jpg" height="520" alt="NABEEH demo tower">
  <br><b>NABEEH demo tower</b>: both cameras, the PoE switch and the live dashboard in one stand
</p>

<table>
  <tr>
    <td align="center" width="50%"><img src="media/hardware/hikvision-camera.jpg" width="100%"><br><b>2 × Hikvision IP cameras</b><br><sub>Input · live video over RTSP</sub></td>
    <td align="center" width="50%"><img src="media/hardware/poe-switch.jpg" width="100%"><br><b>TP-Link PoE switch</b><br><sub>Network · powers both cameras</sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="media/hardware/mac-mini-m4.png" width="100%"><br><b>Apple Mac mini · M4 · 16 GB</b><br><sub>AI host · runs the whole pipeline and the dashboard</sub></td>
    <td align="center" width="50%"><img src="media/hardware/jetson-orin-nano.jpg" width="80%"><br><b>NVIDIA Jetson Orin Nano</b><br><sub>Edge option · tested first, not fast enough for the full model set</sub></td>
  </tr>
</table>

## 8. The AI pipeline

<p align="center"><img src="docs/diagrams/pipeline.png" width="100%" alt="AI pipeline"></p>

| Step | What happens | Model / method |
|---|---|---|
| 1 · Capture | Read live frames from both cameras | FFmpeg over RTSP |
| 2 · Detect | Find every person in the frame | **YOLO11s** |
| 3 · Track | Keep each person's box from frame to frame inside one camera | **ByteTrack** |
| 4 · Quality gate | Keep only clear views (sharp, bright enough, ≥ 9 body points visible) | Our rules |
| 5 · Appearance | Turn a clear view into an appearance vector | **OSNet** (fast) + **DIFFER EVA02-L** (accurate) |
| 6 · Match | Compare with known people and give one global ID | Our identity algorithm |
| In parallel | Body pose for fall alerts, zones for crowd alerts | **YOLO26n-pose** + zone rules |

### The identity algorithm

This is our own work. It decides when a person keeps their number, waits, or gets a new one:

<p align="center"><img src="docs/diagrams/identity.png" width="100%" alt="Identity algorithm"></p>

More detail on every model, dataset and threshold in the [technical deep dive](docs/TECHNICAL.md).

## 9. The dashboard

**The same person keeps one ID in both cameras.** P30 is tracked on one camera, then keeps the same number on the other. A new person stays *Identifying* until the evidence is enough.

| Camera 5 | Camera 4 |
|---|---|
| <img src="media/tracking-cctv5.jpg" width="100%"> | <img src="media/tracking-cctv4.jpg" width="100%"> |

**Search in Arabic, review ranked candidates.** The operator types or says a description like "someone in black"; NABEEH returns the top 5 candidates, and the operator confirms one and jumps to its video. Search also works by photo or by P-number.

| Query | Top 5 candidates |
|---|---|
| <img src="media/search.jpg" width="100%"> | <img src="media/search-candidates.jpg" width="100%"> |

**Every alert comes with evidence the operator can check.**

| Capacity zone | Restricted zone | Person down |
|---|---|---|
| <img src="media/alert-capacity-zone.jpg" width="100%"> | <img src="media/alert-restricted-zone.jpg" width="100%"> | <img src="media/alert-person-down.jpg" width="100%"> |

<p align="center"><img src="media/dashboard-live.jpg" width="100%" alt="Live wall"><br><sub>The live wall: both cameras, alerts and identities in one screen</sub></p>

## 10. Engineering numbers

Four questions we answered with numbers before trusting the design:

| Question | Answer | How |
|---|---|---|
| Is it fast enough? | **18.9 FPS** per camera (need ≥ 10) | Measured live for 71 min, both cameras |
| Can an alert arrive in time? | **65 ms** frame → result (need ≤ 3 s) | Measured live; the rest of the 3 s budget covers the crowd rule and display |
| How much disk do we need? | **≈ 118 GB / day** | Camera bitrate × 24 h, plus a 25% margin |
| Can the switch power both cameras? | **16.25 W** | 2 cameras × 6.5 W, plus a 25% margin |


## 11. Testing and results

We ran **eight experiments, one per requirement**, using held-out test data, rules fixed before testing, a second label reviewer, and every failure counted.


| Result | Value | Target |
|---|---|---|
| Speed (live, 2 cameras) | **19.7 FPS** per camera (18.9 on the second), 71 min | ≥ 10 FPS |
| Instant identity | **92%** recognised on their first clean view (82 / 89) | > 85% |
| Identity records | **3 / 3** records for 3 people, no duplicates | 0 wrong merges |
| Time to an ID | **2.0 s** longest wait, 0 of 135 late | ≤ 3 s alert budget |
| Software | **579** automated tests passing | — |

<p align="center"><img src="docs/diagrams/results.png" width="100%" alt="Results"></p>

How each number was measured is explained in [docs/TECHNICAL.md](docs/TECHNICAL.md#how-the-results-were-measured).


## 12. Impact, ethics and next steps

| | Before (manual CCTV) | With NABEEH |
|---|---|---|
| **Safety** | Staff miss events on many screens | Crowd and fall alerts, no flying drone |
| **Economic** | New cameras or cloud costs | Reuses existing CCTV and one local computer |
| **Environment** | Servers running, everything recorded | About 13 W of cameras, keep only needed clips |
| **Global** | Built for one site | Works in indoor venues, set up per site |

**Ethics (Saudi PDPL).** A wrong ID can hurt an innocent person, so a human decides. NABEEH never guesses, and identity is used only for an approved purpose.

**Next:** secure cloud access, a faster edge AI box (Jetson), more cameras on bigger sites, real crowd density, a bigger identity test, and new alert types such as fire and smoke.


## 13. Repository layout

```
NABEEH/                      main application
├── src/
│   ├── live/                capture, live tracking, cross-camera identity (P-numbers), fall detection
│   ├── dashboard/           operator dashboard: live wall, search, recordings, settings
│   ├── pipeline/            detection pipeline, storage, recorded-video runs
│   ├── models/              YOLO, OSNet, CLIP, Whisper and translation wrappers
│   ├── search/              search by photo, Arabic text and voice
│   ├── features/            crowd density, zones, restricted areas, fall alerts
│   └── alerts/              one alert path for every feature
├── config/                  cameras, thresholds, trackers, live identity settings
├── tests/                   automated tests (run without cameras)
├── eval/                    evaluation scripts (tracking, search, density)
└── tools/                   verification tools
ai_vision/                   DIFFER appearance encoder + unmodified DIFFER files (Apache-2.0)
docs/                        diagrams, technical deep dive, final presentation (PDF)
media/                       screenshots and the demo preview
brand/                       NABEEH logo and banner
```

## 14. Run it

Requires Python 3.11 and FFmpeg. Developed on Windows; the final demo runs on macOS (Apple Silicon).

```bash
git clone https://github.com/AJC938/NABEEH.git
cd NABEEH/NABEEH
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Model weights are not in this repository** (about 3.8 GB). Place them before running live:

| Model | Path |
|---|---|
| YOLO11s detector | downloaded by Ultralytics on first run |
| OSNet (`osnet_ain_x1_0_msmt17.pth`) | `NABEEH/data/weights/` (`python -m src.models.download_weights`) |
| YOLO26n-pose | `ai_vision/models/yolo26n-pose.pt` |
| DIFFER EVA02-L (`eva02_l_bio_best.pth`) | `ai_vision/weights/differ/` (from the [DIFFER project](https://github.com/xliangp/DIFFER)) |

Set your camera addresses in `NABEEH/config/cameras.yaml`, then start the dashboard from the `NABEEH/` folder:

```bash
python -m src.dashboard.serve      # then open http://127.0.0.1:8502
```

Enter the camera login under **Live Feed → Camera connection**. It is kept in memory only.

No cameras? The demo profile replays the public MOT17 videos listed in `config/demo/cameras.yaml` (download MOT17 into `NABEEH/data/mot17/` first):

```bash
SENTRY_DASHBOARD_PROFILE=demo python -m src.dashboard.serve
```

Run the tests (no cameras or weights needed):

```bash
python -m pytest tests
```

### Privacy

No recorded footage, face images, appearance records or databases are published here. The camera addresses in the config are examples. NABEEH stores appearance vectors locally and deletes unused IDs after 15 minutes.

## 15. Team

**EE 499 Senior Design · Team 07 · King Abdulaziz University · Electrical and Computer Engineering**

| | |
|---|---|
| Abdulrahman Alhindi | Team member |
| Abdullah Almutairi | Team member |
| Hossam Kaaki | Team member |
| **Dr. Mohammed Awedh** | Advisor and customer |

## License

NABEEH's own code is released under the [MIT License](LICENSE). Files in `ai_vision/third_party/DIFFER_inference/` keep their original [Apache-2.0 license](ai_vision/third_party/DIFFER_inference/LICENSE). The dashboard fonts (IBM Plex) are under the SIL Open Font License.
