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
            mel (T, 80)                  blendshapes (T, 52)
                    │                             │
                 vocoder                    decimate to 60 fps
                    │                             │
                  .wav                         .json
```

Both outputs are indexed by the same `T`. That is the whole idea.

## The frame rate invariant

`frame_rate = sample_rate / hop_length` = 22050 / 256 ≈ **86.13 fps**.

Face capture arrives at 30 or 60 fps and is resampled onto that grid once, during
preprocessing. After that, frame `t` of the mel tensor and frame `t` of the
blendshape tensor refer to the same instant, everywhere in the codebase. Change
`hop_length` and every preprocessed face array becomes invalid — rebuild from raw
rather than trusting a partial re-run.

## Layout

```
configs/                    YAML configs (base.yaml, debug.yaml)
scripts/                    CLI entry points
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
    text.py                 symbol table, normalisation, G2P hook
    audio.py                mel extraction (defines the time base)
    face.py                 blendshape loading, resampling, smoothing
    dataset.py              manifest dataset, collation, validation
  models/
    encoder.py              shared phoneme encoder
    variance.py             duration predictor, length regulator
    heads.py                audio head (+ postnet), face head
    model.py                SyncNetLite
tests/                      shape, gradient and data tests on synthetic input
```

## Status

The model, losses, training loop and tests are implemented and pass. Four functions
are deliberately left as `NotImplementedError` because they depend on which corpus
and toolchain you choose:

| Function | File | What it needs |
|---|---|---|
| `text_to_phonemes` | `data/text.py` | `g2p_en`, or `phonemizer` + espeak-ng |
| `load_wav` / `wav_to_mel` | `data/audio.py` | `librosa` or `torchaudio` |
| `load_blendshapes` | `data/face.py` | ARKit JSON, MediaPipe, or a 3DMM fit |
| `forced_align` | `scripts/preprocess.py` | MFA, `torchaudio` alignment, or attention durations |
| `mel_to_wav` | `infer.py` | Griffin-Lim to start, HiFi-GAN for quality |

Every one of them has a docstring listing the concrete options and the trade-off.

## Quickstart

```bash
pip install -e ".[dev]"
make test          # 22 tests, no dataset needed, ~3s
make smoke         # parameter counts per submodule
```

Default config: **12.7M parameters** (encoder 3.2M, audio head 7.5M, face head 1.6M,
duration predictor 0.4M).

Once the five functions above are filled in:

```bash
python scripts/preprocess.py --config configs/base.yaml --raw data/raw --out data/processed
python scripts/validate_manifest.py --manifest data/processed/train.jsonl
python scripts/train.py --config configs/base.yaml --out runs/exp01
python scripts/synthesize.py --checkpoint runs/exp01/best.pt --text "hello world" --out samples/hello
```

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

## Data requirements

You need a corpus with synchronized audio, video (or motion capture) and transcripts
of the same speaker. Candidates worth looking at: GRID, TCD-TIMIT, LRS3, or your own
capture using ARKit face tracking on an iPhone, which gives 52 coefficients at 60 fps
with audio already aligned.

Manifest format is JSON Lines:

```json
{"id": "spk01_0042", "phoneme_ids": [1, 23, 47], "durations": [4, 7, 11],
 "mel": "mels/spk01_0042.npy", "face": "faces/spk01_0042.npy"}
```

`sum(durations)` must equal the frame count of both arrays. `validate_manifest.py`
checks this across the whole corpus; run it before the first long job rather than
discovering a stale file at step 40,000.

## License

MIT
