# ai_vision

Support files the live system loads for DIFFER appearance matching.

- `src/identity/differ_encoder.py`: wraps the DIFFER EVA02-L model and turns a person crop into an appearance vector.
- `third_party/DIFFER_inference/`: the minimum unmodified files from [DIFFER](https://github.com/xliangp/DIFFER) needed for inference, with their Apache-2.0 license and source note.

Weights are not included. Put them here before running live:

```
ai_vision/weights/differ/eva02_l_bio_best.pth
ai_vision/models/yolo26n-pose.pt
```

`NABEEH/config/live_identity.yaml` points to this folder (`sentry_root: ../ai_vision`).
