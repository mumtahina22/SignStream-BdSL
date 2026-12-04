# SignStream: live word-level Bangla Sign Language recognition

A complete redesign of the BdSLW60 recogniser, built around one rule:
**the model is trained, selected and evaluated on exactly what the live app
will see.** Your previous system scored 99% offline and failed in the app;
every component here exists to close one of the gaps that caused that.

## Why the old system failed, and what replaces each part

| Old pipeline | What went wrong live | SignStream |
|---|---|---|
| Random clip split, 99% val | Same signers in train and val. The BdSLW60 authors note a random split biases accuracy upward and test on held-out signers U4, U8, where the best published result is far lower. | Signer-independent splits only (`make_splits.py`, default test = U4, U8). Model selection on held-out signers. |
| Pose + face only, no hand model | Handshape had to come from a 64×64 RGB thumbnail | MediaPipe Hand landmarks (21 per hand) as first-class input; handshape features (wrist-centred, palm-scaled coordinates and joint-angle cosines). |
| Landmarks detected on 64×64 frames | Training landmarks were missing or noisy; the app's were not | Detection on full-resolution frames, same code offline and live (`extractor.py`). |
| RGB CNN stream | Learns backgrounds, clothes, lighting of 18 people | Landmarks only. Nothing to memorise but motion. |
| Raw [0,1] coordinates | Distance, position, phone orientation, aspect ratio all change the input | In-graph canonicalisation: body frame, roll, aspect-safe units, dominant-hand mirroring. |
| Wrong flip augmentation | Flipped x without swapping left/right | Proper mirror (x and slots), and the featurizer is mirror-invariant by construction (unit-tested). |
| 16 frames spread over a trimmed clip | A live window has a different time span and includes rest and transitions | Fixed 15 fps time base from real timestamps; Synthetic Stream Composition trains on stream-like windows. |
| Always outputs one of 60 words | Random movement became a word | Per-frame activity head + "no sign" class + confidence threshold. |
| Preprocessing re-implemented in the app | Any mismatch silently breaks predictions | Featurizer is inside the exported model; the app sends raw landmarks only. Parity-tested export. |

## Architecture

```
camera frame (full res, RGB, NOT mirrored)
  -> MediaPipe Pose + Hands + Face  (extractor.py, identical offline/live)
  -> 102 landmarks x (x,y,z) in image-height units, missing = 0
  -> StreamResampler: fixed 15 fps from timestamps
  -> ┌──────────── exported model (ONNX / TorchScript) ────────────┐
     │ Featurizer (466 features/frame)                             │
     │   body frame · dominant-hand mirror · roll · handshape ·    │
     │   hand-to-face location · velocities · mouth & eyebrows     │
     │ Encoder: 3 × [ConvBlock, ConvBlock, Attention] (no abs. PE) │
     │ Heads: activity per frame | gated pooling -> cosine         │
     │        classifier + "no sign" | embedding (L2)              │
     └─────────────────────────────────────────────────────────────┘
  -> LiveDecoder: hysteresis segmentation on activity, classify each
     finished segment once, accept / "unsure" (show top 3) / reject
  -> optional Personalizer: user's own 3–5 examples per word as prototypes
```

**Ideas that are new relative to published BdSL work**

1. **Synthetic Stream Composition (SSC).** Isolated clips are embedded in synthetic idle periods (hands down, hands resting, fidgeting), interpolated transitions, and fragments of other words, with per-frame activity labels. A quarter of windows contain no complete word and are labelled "no sign". Most windows are cut exactly the way the live decoder cuts segments.
2. **Activity-gated pooling.** The same activity head that segments the stream decides which frames the classifier attends to.
3. **Invariance by construction, not by hope.** Translation, scale, camera roll, mirror and handedness are removed analytically inside the graph and verified by property tests, instead of relying on augmentation alone.
4. **Deployment-matched evaluation.** `evaluate.py` runs the real decoder on continuous streams of unseen signers, at a simulated camera frame rate, and reports word recall, precision, latency and false words per minute of idle.
5. **Calibration-free personalisation.** The cosine classifier puts class weights and user embeddings in one space, so the app can adapt to a user from 3 examples per word with no retraining.

## Pipeline check on synthetic signers (not real accuracy)

BdSLW60 videos and MediaPipe models were not downloadable where this was
built, so the full pipeline was run on synthetic signers: 40 words in
confusable groups (same movement, different handshape; same handshape,
different place), 14 signers with different bodies, distances, camera tilt,
speed and tracking dropouts. Test signers: one left-handed, one filmed in
portrait. Same network and training budget for both rows; the baseline only
switches off canonicalisation and stream composition (`--no-canon --no-ssc`).

| unseen test signers | SignStream | baseline |
|---|---|---|
| isolated top-1 | 98.8% | 98.0% |
| distance 0.6× (top-1) | 97.3% | 89.2% |
| live stream: words recognised | 96.9% | 78.1% |
| live stream: emitted words correct | 96.9% | 82.4% |
| false words per minute while idle | 0.0 | 5.8 |
| median delay after the sign ends | 0.41 s | 0.87 s |

The isolated numbers are almost the same while the live numbers are not:
the failure you saw in your app, reproduced, and removed. Synthetic data is
far easier than real signing. Only `evaluate.py` on BdSLW60 test signers
U4/U8 gives the real numbers; published results on that split are 75.1%
(BdSLW60 paper) and 84.48% (BdSLW401 paper).

## Run it

Kaggle: open `kaggle_signstream.ipynb` (steps below in order).

```bash
pip install -r requirements.txt
python tests/test_contract.py                       # invariance + contract tests
python scripts/extract_dataset.py --data <BdSLW60 clips dir> --models mp_models --out bdslw60.npz
python scripts/make_splits.py --data bdslw60.npz --out splits.json --test U4 U8
python scripts/train.py   --data bdslw60.npz --splits splits.json --out runs/v1
python scripts/export.py  --ckpt runs/v1/best.pt --data bdslw60.npz --splits splits.json --out export
python scripts/evaluate.py --model export/signstream.onnx --data bdslw60.npz --splits splits.json \
                           --prototypes export/prototypes.json
python scripts/live_demo.py --export export --mp-models mp_models          # webcam
python scripts/record.py --export export --mp-models mp_models --word aam --count 3 --profile me.json
```

MediaPipe model files go in `mp_models/` (URLs in `bdsl_live/extractor.py`).
`extract_dataset.py` prints clip durations and per-part detection rates: check
them before training. If many clips exceed 4 s, raise `WINDOW` in `contract.py`.

## App integration contract (Android / iOS / Web)

Per camera frame:
1. Run Pose, Hand (2 hands) and Face landmarkers on the **full-resolution, unmirrored** frame in video/live mode.
2. Build the 102 × 3 array exactly as `extractor.pack_frame` does: listed indices, x and z multiplied by width/height, hands assigned to the person's left/right by nearest pose wrist, missing = 0.
3. Push `(timestamp_seconds, array)` into the decoder, a direct port of `bdsl_live/decoder.py` (resampler + segmenter + thresholds; values are in `export/contract.json`).
4. The decoder calls the model with `[1, T, 102, 3]` float32 and reads `probs`, `activity`, `embedding`.

Never: mirror the frame before MediaPipe, downscale before detection, normalise coordinates in the app, or call the model on a fixed sliding window without the segmenter.

Runtime: ONNX Runtime (Android/iOS/Web) runs `signstream.onnx` directly. `signstream_ts.pt` is for an existing PyTorch-Mobile app.

## Files

```
bdsl_live/contract.py    landmark layout, units, FPS, window: single source of truth
bdsl_live/extractor.py   MediaPipe Tasks wrapper, hand slot assignment, resampler
bdsl_live/featurizer.py  in-graph canonicalisation and features
bdsl_live/model.py       SignStream network
bdsl_live/augment.py     deployment-shift augmentations on raw landmarks
bdsl_live/data.py        clip store + Synthetic Stream Composition
bdsl_live/decoder.py     live decoder + personaliser (port this to the app)
scripts/                 extract, split, train, export, evaluate, live demo, record
tests/                   property tests + synthetic signers for pipeline testing
```
