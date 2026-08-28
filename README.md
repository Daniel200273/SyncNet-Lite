# SyncNet-Lite

End-to-end multitask learning pipeline for synchronized audio and facial animation from text.

One model reads a phoneme sequence and emits two aligned streams: a mel spectrogram
and per-frame blendshape coefficients. Both come from a shared encoder and a shared
expanded time base, so lip sync is a property of the architecture rather than a
post-processing step.

```
        text
          |
    [ G2P frontend ]
          |
     phoneme ids
          |
  ┌───────────────────┐
  │  PhonemeEncoder   │   shared representation
  └─────────┬─────────┘
            │
  ┌─────────▼─────────┐
  │ DurationPredictor │ ──► LengthRegulator     phoneme time ──► frame time
  └───────────────────┘            │
                    ┌──────────────┴──────────────┐
                    │                             │
            ┌───────▼────────┐          ┌─────────▼────────┐
            │   AudioHead    │          │    FaceHead      │
            └───────┬────────┘          └─────────┬────────┘
                    │                             │
            mel (T, 80)                  blendshapes (T, 51)
                    │                             │
                 vocoder                    decimate to 60 fps
                    │                             │
                  .wav                         .json
```

Both outputs are indexed by the same `T`. That is the whole idea.

This is a university course project. It exists to test one claim: that speech and
lip motion share a common articulatory origin, so joint multitask learning should
beat both a cascade pipeline and single-task training. `CLAUDE.md` holds the
research goal, the invariants, and the decisions that look like bugs until you know
why they are there — read it before changing anything in `data/`.

## The frame rate invariant

`frame_rate = sample_rate / hop_length` = 22050 / 256 ≈ **86.13 fps**.

Video arrives at 25 fps and is resampled onto that grid once, during preprocessing.
After that, frame `t` of the mel tensor and frame `t` of the blendshape tensor refer
to the same instant, everywhere in the codebase. Change `hop_length` and every
preprocessed face array becomes invalid — rebuild from raw rather than trusting a
partial re-run.

## Layout

```
configs/
  grid.yaml                 system M, the joint model
  grid_b1.yaml              system B1, face head only
  grid_b2_tts.yaml          system B2 stage 1, audio head only
  debug.yaml                tiny overrides for overfitting a few utterances
scripts/
  prepare_mfa.py            export the lexicon as MFA's dictionary
  preprocess.py             raw corpus -> mels, faces, manifests
  train.py                  training
  synthesize.py             text -> wav + animation json
  validate_manifest.py      pre-flight check on a manifest
src/syncnet_lite/
  config.py                 dataclass config, YAML loading, strict key checking
  losses.py                 multitask objective incl. cross-modal sync term
  train.py                  training loop, checkpointing, evaluation
  infer.py                  synthesis, decimation, animation export
  utils.py                  seeding, parameter accounting
  data/
    grid.py                 GRID vocabulary, grammar, pronunciation table
    alignment.py            TextGrid/.align parsing, interval -> frame conversion
    text.py                 symbol table, normalisation, G2P
    audio.py                mel extraction (defines the time base)
    face.py                 MediaPipe extraction, resampling, smoothing
    dataset.py              manifest dataset, collation, validation
  models/
    encoder.py              shared phoneme encoder
    variance.py             duration predictor, length regulator
    heads.py                audio head (+ postnet), face head
    model.py                SyncNetLite
tests/                      shape, gradient, alignment and data tests
```

## The four systems

`model.heads` selects which output heads get built, so the systems differ by one
config line and nothing else. That is what makes M vs B1 attributable to the
multitask objective rather than to some second difference.

| Config | System | `heads` | Isolates |
|---|---|---|---|
| `grid.yaml` | **M** joint | `[audio, face]` | the proposal |
| `grid_b1.yaml` | **B1** single-task | `[face]` | M vs B1 = the multitask effect |
| `grid_b2_tts.yaml` | **B2** stage 1 | `[audio]` | feeds the cascade's face stage |

Still to build: **B0** (per-phoneme mean lookup) and **B2 stage 2** (the audio→face
model the TTS stage feeds).

## Setup

```bash
pip install -e ".[dev,data,face]"
make test          # ~1s, no dataset needed
make lint
make smoke         # parameter counts per submodule
```

MediaPipe needs its model bundle, which is not on PyPI:

```bash
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

Forced alignment needs MFA, which is conda-only:

```bash
conda create -n mfa -c conda-forge montreal-forced-aligner -y
```

## Corpus

GRID, from Zenodo record 3625687. For a single-speaker experiment you need
`audio_25k.zip` (2.6 GB, all talkers — there is no per-speaker audio download),
one speaker archive such as `s1.zip`, and `alignments.zip`. Video for talker 21
does not exist.

`alignments.zip` is **required**, not optional: GRID's audio is trimmed to the
speech region while its video is the full three seconds, and the `.align` files are
the only record of where one sits inside the other. See `CLAUDE.md`.

```
data/raw/
  audio/s1/bbaf2n.wav      25 kHz
  video/s1/bbaf2n.mpg      25 fps, 75 frames
  align/s1/bbaf2n.align    word level
```

No transcript file is needed — GRID encodes the prompt in the filename, so
`bbaf2n` *is* "bin blue at f two now".

## Pipeline

```bash
python scripts/prepare_mfa.py --out data/mfa/grid.dict
python scripts/preprocess.py mfa-corpus --raw data/raw --out data/mfa/corpus --speakers s1
```

```bash
conda activate mfa
mfa model download acoustic english_us_arpa
mfa align data/mfa/corpus data/mfa/grid.dict english_us_arpa data/mfa/aligned --clean
```

```bash
python scripts/preprocess.py build --config configs/grid.yaml --raw data/raw \
  --aligned data/mfa/aligned --out data/processed --speakers s1
python scripts/validate_manifest.py --manifest data/processed/train.jsonl
python scripts/train.py --config configs/grid.yaml --out runs/m_seed1234
```

The acoustic model must be an ARPAbet one, and the dictionary must be ours —
`data/grid.py` is the single pronunciation authority, and MFA reading a different
lexicon corrupts every duration target without raising.

Manifest format is JSON Lines:

```json
{"id": "s1_bbaf2n", "phoneme_ids": [1, 23, 47], "durations": [4, 7, 11],
 "mel": "mels/s1_bbaf2n.npy", "face": "faces/s1_bbaf2n.npy"}
```

`sum(durations)` must equal the frame count of both arrays. `validate_manifest.py`
checks this across the whole corpus; run it before the first long job rather than
discovering a stale file at step 40,000.

## Training notes

**Turn the sync loss on late.** `loss.sync` defaults to `0.0`. It refines an
alignment that already roughly exists; enabled from step zero it mostly adds
gradient noise. Get both reconstruction losses descending, then set it to ~0.05.

**The sync loss is a placeholder.** It correlates mel energy against the `jawOpen`
channel. That buys temporal alignment and nothing else — it cannot distinguish /m/
from /b/, and will reward a face that flaps in time with the volume envelope while
forming wrong shapes. The intended upgrade is a small contrastive scorer over
(audio window, face window) pairs with time-shifted negatives, which is the original
SyncNet objective. `losses.sync_loss` keeps a stable signature so the swap is local.

**Equal loss weights are not equal task priority.** The audio head holds roughly five
times the parameters of the face head. Watch the per-term values in the logs, not
just the total.

**Duration gradients are detached** from the shared encoder. The encoder is already
being pulled in two directions; letting a third objective reshape it tends to
destabilise both heads early in training.

Measured on an M5 Pro (MPS), batch 16, 259 frames: M is 93 ms/step, B1 32, B2 TTS 76.
Three seeds of three systems is about ten hours locally.

## License

MIT
