# SyncNet-Lite

Read `README.md` for layout and `docs/architecture.md` for design rationale. This
file holds what those cannot: the research goal, and the decisions that look like
bugs until you know why they are there.

## What this project is

A university deep learning course project. It is not a product — it exists to test
a hypothesis:

> Speech and lip motion share a common articulatory origin, so joint multitask
> learning should outperform both a cascade pipeline and single-task training.

Every architectural choice is subordinate to that claim being cleanly testable.
When a change would improve output quality but muddy the comparison between
systems, the comparison wins.

Deliverable is a **two-page report** with fixed sections (introduction, related
work, method, results, discussion/conclusions) plus an unlimited appendix. Two
primary artifacts: **one comparison table** and **one scarcity curve figure**.
Infrastructure work belongs in the appendix, not the main body.

## Invariants — do not break these

**Shared time base.** `frame_rate = sample_rate / hop_length` ≈ 86.13 fps. Frame
`t` of the mel tensor and frame `t` of the blendshape tensor are the same instant.
Face capture is resampled onto this grid once, at preprocessing. Changing
`hop_length` invalidates every preprocessed face array — rebuild from raw, do not
trust a partial re-run.

**One lexicon, two consumers.** `data/grid.py` holds the pronunciation table.
`scripts/prepare_mfa.py` writes that same table out as MFA's dictionary. The
aligner and the frontend must never read different lexicons — if they do, a
phoneme's learned duration describes a sound the model no longer emits for that
word, and nothing raises. Do not switch MFA to its bundled English dictionary.

**Stress lives in the table; the model never sees it.** MFA's `english_us_arpa`
acoustic model has no bare vowels in its phone inventory — only `AA0 AA1 AA2`,
`EH0 EH1 EH2` and so on. `LEXICON` therefore stores stressed vowels (bare
consonants), `mfa_dictionary_lines()` emits them as-is, and `strip_stress`
derives the 33-phone unstressed inventory the model embeds. Both views come from
one table.

An unstressed dictionary does not make MFA complain: it marks every word
out-of-vocabulary, aligns the corpus to `spn`, and writes TextGrids that parse
cleanly, sum correctly, and contain no phonetic information. `normalise_labels`
raises on `spn` rather than folding it into `sil`, so that failure is loud.

**No BOS/EOS in the phoneme sequence.** This is deliberate, not an oversight.
The aligner emits explicit `sil` at utterance edges, which delimits just as well
and has real duration. BOS/EOS were trained with zero duration while
`durations_from_log` floors every phoneme at 1 frame at inference — a two-frame
train/inference shift. `phonemes_to_ids(..., add_boundaries=False)` in the
preprocessing path is intentional.

**Boundary rounding, not per-phone rounding.** In `data/alignment.py`, durations
come from rounding interval *boundaries* onto the frame grid and differencing.
Rounding each phone's duration independently accumulates error across an utterance.
`test_boundary_rounding_does_not_accumulate_error` guards this.

**`sum(durations) == n_frames` for every record**, and equal to the frame count of
both the mel and face arrays. `scripts/validate_manifest.py` checks it corpus-wide.

**No phoneme may have zero frames.** A zero-duration phoneme vanishes from the
length regulator's output entirely. Floor is 1.

## Decisions that look wrong but are not

- **Duration gradients are detached** from the shared encoder (`models/model.py`).
  The encoder already serves two objectives; a third reshaping it destabilises both
  heads early in training.
- **The face head is shallower than the audio head** and has no postnet. 51 smooth
  coefficients need far less capacity than 80 mel bins, and a postnet on face
  output mostly learns to low-pass it — the opposite of what plosives need.
- **Smoothing happens at export, not on training targets** (`data/face.py::smooth`).
  Smoothed targets teach the model to predict sluggish motion.
- **`loss.sync` defaults to 0.0.** Turn it on around 20k steps, once both
  reconstruction losses are descending. From step zero it is mostly gradient noise.
- **The sync loss is a known placeholder.** It correlates mel energy against
  `jawOpen`. It buys temporal alignment only — it cannot distinguish /m/ from /b/.
  The intended replacement is a contrastive audio-visual scorer with time-shifted
  negatives. Keep the `(mel, face, mask) -> scalar` signature so the swap is local.

## Corpus: GRID

Closed vocabulary of 51 words under a fixed six-word grammar
(command + colour + preposition + letter + digit + adverb). W is excluded from the
letters. Consequence: **G2P has no OOV case**, so it is a dictionary lookup, not a
model. Do not reintroduce `g2p_en` or a neural fallback.

Audio 25 kHz, video **25 fps**, video a fixed 3 seconds. Audio is resampled to
22050 Hz so pretrained HiFi-GAN checkpoints work on their native mel settings.

Preprocessed, speaker 1 is **1000 utterances / 129k frames / 25 minutes of
speech** — the wavs are trimmed to the speech region, so utterances run 97-192
frames (mean 129), not the ~258 a full 3 seconds would give. 25 minutes is small
for TTS; all four systems get the same data, so the comparison holds, but say so
in the report rather than letting a reader assume 50 minutes.

**Known limitation, keep it in the report:** 25 fps upsampled to 86.13 fps is a
3.4× stretch, so blendshapes are band-limited to a 12.5 Hz Nyquist. Plosive
closures are faster than the camera sampled. This constrains all four systems
identically, so the comparison holds — but do not over-claim temporal precision.

## Current state

Implemented and tested: config system, encoder, duration predictor, length
regulator, both heads, multitask loss, training loop, inference/export, GRID
lexicon and G2P, MFA dictionary export, `.align` parsing, TextGrid parsing,
interval→frame conversion, mel extraction, Griffin-Lim, MediaPipe blendshape
extraction, two-stage GRID preprocessing. No `NotImplementedError` stubs remain.
**69 tests passing, lint clean.**

Verified against speaker 1's real data: `ALIGN_UNITS_PER_SECOND = 25000` (every
`.align` ends at 74500 = 2.98 s), zero is spelled `z` in the digit slot (`0`
never appears), all 1000 filenames decode under the grammar, all 1000 decoded
prompts match their `.align` word tier exactly, MediaPipe detects a face on
75/75 frames, and `face.jaw_open_index: 24` is correct (`jawOpen` is raw index
25; dropping `_neutral` shifts it to 24). Extraction runs ~17 min for 1000
utterances.

**Pin `mediapipe < 1.0`.** 1.0.x aborts the process on macOS arm64 as soon as a
FaceLandmarker graph opens — `Check failed: service_ Service is unavailable` from
`DrishtiMetalHelper` — in both IMAGE and VIDEO modes, and forcing the CPU
delegate does not help. 0.10.35 works on the same machine.

In VIDEO mode MediaPipe wants timestamps monotonically increasing over the
landmarker's whole lifetime, not per clip. `blendshapes_from_video` builds one
per call for that reason; reusing a landmarker across utterances without a
continuing clock fails on the second one.

## The two streams do not share a clock

**This is the corpus's one real trap.** GRID's video is the full three seconds —
75 frames at 25 fps, 360×288, decodes cleanly with OpenCV. The *audio* is trimmed
to the speech region: speaker 1's wavs run 1.12–2.22 s, mean 1.50 s, never 3 s.

Measured across all 1000 utterances, with zero variance:

```
wav duration == (last speech end - first speech start) + 20 ms
```

So audio sample 0 sits roughly one second into the video, and the offset differs
per utterance. `scripts/preprocess.py::video_offset_seconds` recovers it from the
corpus's own `.align` file — which is why `alignments.zip` is a **required**
download, not a convenience — and passes it to
`face.resample_to_frame_rate(..., source_offset=)`.

Get this wrong and nothing raises. The mel and blendshape arrays still come out
the same length, still batch, still train; the face is simply a second out of
step with the voice for every utterance in the corpus, and the first sign is a
sync loss that will not descend.

Correlating mel energy against `jawOpen` over 59 utterances gives **+0.35 with
the offset applied, −0.09 without it** — ignoring it does not degrade the
alignment, it destroys it.

The pad's exact value is not settleable and does not need to be. Do not tune
`AUDIO_TRIM_PAD` against that correlation: it conflates clock offset with the
mouth genuinely moving before sound comes out, and is flat (~2%) across the whole
plausible range. At 25 fps the video samples every 40 ms, so the residual sits
below what the corpus resolves.

The video is `.mpg`, 75 frames at 25 fps, 360×288 — note the Zenodo record's
description wrongly says the speaker archives hold "jpg videos". `data/face.py`
reads either a container or a directory of numbered frames; the directory case
sorts by the number in the filename, since `10.jpg` precedes `2.jpg`
lexicographically and misordered frames give a trajectory of the right shape,
right length, and entirely wrong content.

Audio is a single 2.6 GB `audio_25k.zip` covering all 34 talkers — there is no
per-speaker audio download, so a single-speaker experiment still pays for the
whole archive. Video for talker 21 does not exist; do not plan around s21.

Base model reference is `ming024/FastSpeech2`. Forced alignment is MFA.

### The four systems are one codebase

`model.heads` selects which output heads get built, so B1 is M with a head
removed and *nothing else changed*. That is what makes M vs B1 attributable to
the multitask objective rather than to some second difference:

| Config | System | `heads` | Isolates |
|---|---|---|---|
| `configs/grid.yaml` | **M** joint | `[audio, face]` | the proposal |
| `configs/grid_b1.yaml` | **B1** single-task | `[face]` | M vs B1 = multitask effect |
| `configs/grid_b2_tts.yaml` | **B2** stage 1 | `[audio]` | feeds the cascade's face stage |

Still unbuilt: **B0** (per-phoneme mean lookup, needs a manifest to fit against)
and **B2 stage 2** (the audio→face model the TTS stage feeds).

### Measured on an M5 Pro (MPS), batch 16, 259 frames

| System | Params | ms/step | 60k steps |
|---|---|---|---|
| M | 12.7M | 93 | 1.6 h |
| B1 | 5.2M | 32 | 0.5 h |
| B2 TTS | 11.1M | 76 | 1.3 h |

MPS is ~11× faster than CPU here, so the main comparison table (3 seeds × 3
trained systems ≈ 10 h) runs locally. The scarcity sweep is the part that may
want rented compute: 7 points × (M + B1) × 3 seeds ≈ 44 h.

**Keep `train.num_workers: 0`.** One epoch is ~59 batches, and PyTorch respawns
its workers every epoch by default; on macOS each spawned worker re-imports
torch, which costs far more than loading a few mmap'd `.npy` files. Measured on M:
0.45 s/step with 4 workers, 0.093 s/step with none — a 4.8× difference, and the
per-step time *rises* with workers rather than settling. `build_dataloaders` sets
`persistent_workers` when the count is raised, but there is nothing here to
parallelise.

## Running an experiment

Every run writes `runs/<name>/metrics.jsonl`: the full config, per-log-interval
train rows, eval rows, and a closing summary. Nine runs feed one comparison
table, and a number living only in terminal scrollback is a number you re-train
to recover.

`train.grad_cosine_every` logs the cosine similarity between the two task
gradients on the shared encoder. It is the mechanistic evidence for the
hypothesis and can only be measured *during* training — leaving it at 0 for the
main runs means re-running them. It is skipped automatically for B1 and B2,
which have only one head to differentiate.

`--seed`, `--sync-weight` and `--max-steps` override the config from the command
line, so seeds do not need cloned YAML files — three near-identical configs per
system is exactly how B1 drifts from M and quietly confounds the comparison.

## Still to build (the actual experiments)

Four systems for the comparison table:

- **B0** — data-derived lookup baseline
- **B1** — single-task viseme model
- **B2** — cascade pipeline (TTS → audio-to-face)
- **M** — joint multitask model (this repo)

Then:

- **Label-scarcity sweep**: viseme error vs. fraction of viseme labels available.
  This is the scarcity curve figure, and the experiment most likely to show
  multitask advantage — shared representations help most when the auxiliary task
  is label-poor.
- **Gradient cosine similarity** between the two task losses, logged during
  training. Positive alignment is mechanistic evidence for the hypothesis; near-zero
  or negative is an honest negative result and should be reported as such.

Evaluation metrics: viseme MAE/RMSE, mel L1, MCD with DTW, temporal smoothness,
sync lag, compute cost.

## Working conventions

```bash
make test          # pytest, ~3s, no dataset needed
make lint          # ruff check + format --check
make smoke         # per-submodule parameter counts
```

- Run the tests before reporting a task complete. They are fast and they catch
  the frame-alignment class of bug that is otherwise invisible until training.
- ARKit 52 blendshapes and viseme sets are distinct concepts. Do not conflate them.
- Prefer adding a test that would have caught a bug over describing the bug.
- Do not add time estimates to plans.