# NABEEH · Technical deep dive

This page explains how NABEEH works under the hood: the models, the data they were trained on, our identity algorithm, the network, and how every result was measured. For the project story, start with the [README](../README.md).

---

## Models, datasets and our own work

NABEEH combines **pretrained models** (we did not retrain them) with **our own identity algorithm** that ties them together in real time.

| Part | Type | Trained on | What it does in NABEEH |
|---|---|---|---|
| **YOLO11s** | Object detector | COCO | Finds every person in each frame (`imgsz 960`, low confidence on purpose so ByteTrack can use weak boxes) |
| **ByteTrack** | Tracking algorithm | — (no training) | Links a person's boxes from frame to frame inside one camera |
| **OSNet-AIN** (`osnet_ain_x1_0`) | Re-ID model (CNN) | MSMT17 | **Fast** appearance vector; gives the first answer as soon as a clear view arrives |
| **DIFFER** (EVA02-L backbone) | Re-ID model (Vision Transformer) | PRCC | **Accurate** 1024-d identity vector that separates the person (body, build) from their clothes; gives the final verdict |
| **YOLO26n-pose** | Pose estimation model | COCO Keypoints | 17 body keypoints for fall detection and for the quality gate |
| **CLIP** (ViT-B/32) | Image–text model | Web image–text pairs | Matches a text description ("someone in black") to people for search |
| **MarianMT** (ar → en) | Translation model | OPUS | Translates Arabic search text to English for CLIP |
| **Whisper small** | Speech recognition | Multilingual speech | Turns a spoken Arabic query into text |
| **Identity algorithm** | **Our code** | — | Decides when a person keeps an old ID, gets a new one, or two records are merged |

> **Pose estimation** is a task, not a model. We solve it with the YOLO26n-pose model.

---

## The identity algorithm (our contribution)

Code: [`NABEEH/src/live/`](../NABEEH/src/live) · settings: [`NABEEH/config/live_identity.yaml`](../NABEEH/config/live_identity.yaml)

1. **Sample.** Every 0.3 s, each tracked person may give one picture.
2. **Quality gate.** The picture is used only if detection confidence ≥ 0.50, the person is ≥ 80 px tall and ≥ 32 px wide, the crop is sharp and bright enough, and **≥ 9 body keypoints** are visible.
3. **Fast vector.** OSNet turns the clear view into a vector and compares it with every known person.
4. **Accurate verdict.** DIFFER encodes the same view and confirms or corrects the fast answer.
5. **Match rule.** A track joins a known person only if similarity is **≥ 0.82** *and* beats the next closest person by **≥ 0.08**. Otherwise it stays *Identifying* or gets a new P-number.
6. **No duplicates.** If two records of one person become **≥ 0.85** alike, they are merged, so nobody keeps two numbers.
7. **Clean up.** An unused ID is deleted after **15 minutes**.

**Why 0.82?** From our own measurements: views of the same person scored **0.89–0.96**, different people scored at most **0.78**. 0.82 sits in the gap between them with a safety margin.

---

## Network

```
 Hikvision camera 1 ─┐
                     ├─ TP-Link PoE switch ─ Ethernet ─ Mac mini M4 ─ dashboard (127.0.0.1:8502)
 Hikvision camera 2 ─┘
```

| Item | Choice | Why |
|---|---|---|
| Camera power | PoE (IEEE 802.3af), 6.5 W per camera | One cable for power and data |
| Switch power budget | 16.25 W | 2 × 6.5 W + 25% margin |
| Streaming | RTSP (IETF RFC 7826) over **TCP**, main stream (channel 101) | TCP avoids broken frames from lost packets |
| Decoding | FFmpeg → 960 × 540, BGR frames | Same size for every model |
| Addressing | Fixed IPs on one local subnet (`192.168.1.x`) | Cameras are always found at the same address |
| Credentials | Typed in the dashboard, kept in memory only | Nothing secret is written to disk |
| Cloud | None | All processing stays on the local machine (Saudi PDPL) |

---

## How the results were measured

All results were measured **live, on both cameras, indoors**. NABEEH writes every identity decision to a log (one JSON line per event: who got which number, after how long, and why), and the numbers below come from that log.

| Result | Value | How it was measured |
|---|---|---|
| **Speed** | 19.7 FPS (18.9 on the second camera) | NABEEH counts processed frames per second on each camera. Held for a 71-minute continuous run with both cameras |
| **Frame → result** | 65 ms | Time from a camera frame arriving to its result being ready |
| **Instant identity** | 92% (82 / 89) | When a known person appears, the fast model (OSNet) picks a match from their **first clean view**. We then check that pick against DIFFER's final verdict. The pick was right in 82 of 89 cases. In the other 7, the ID was set by DIFFER's verdict instead of the fast pick |
| **Identity records** | 3 / 3 | Three people took part; the system made exactly three records, with no duplicate IDs |
| **Time to an ID** | 2.0 s longest | Each time a person received a number, the log stores how long they waited. Longest wait 2.0 s; 0 of 135 numbers were late |
| **Software** | 579 tests | Automated tests in [`NABEEH/tests`](../NABEEH/tests) covering tracking, identity, alerts and the dashboard |

**Test rules:** held-out test data, rules fixed before testing, a second label reviewer, and every failure counted.

**Limits:** tested indoors with a small group of people. The next step is a bigger identity test with more people, lighting conditions and camera angles.

---

## Engineering calculations

| Quantity | Calculation | Result |
|---|---|---|
| Speed margin | (18.9 − 10) ÷ 10 | **+89%** |
| Processing time | measured: camera frame → result | **65 ms** |
| Alert budget | 0.4 + 0.4 + 1.0 + 0.6 + 0.3 + 0.3 | **3.0 s** |
| Storage per hour | (3.959 + 4.745) Mbit/s × 3600 ÷ 8 | **3.92 GB** |
| Storage per day | 3.92 GB × 1.25 × 24 | **117.5 GB** |
| PoE power | 2 × 6.5 W × 1.25 | **16.25 W** |
| Frame memory | 2 × 960 × 540 × 3 B | **2.97 MiB** |
