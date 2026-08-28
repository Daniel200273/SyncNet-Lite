# Architecture notes

Rationale for the choices baked into the scaffold, and what to reconsider if the
model misbehaves in a particular way.

## Why a shared encoder and a shared time base

The alternative — train a TTS model, train a separate audio-to-face model, chain
them — is easier to build and is what most production pipelines do. It has one
structural weakness: the face model consumes the *acoustic output* of the TTS model,
so any error in the audio propagates into the animation, and the two systems have no
shared notion of when a phoneme happens.

Here, the duration predictor produces one alignment and both heads expand against it.
A duration error moves audio and face together. The worst case degrades to "the
utterance is paced slightly wrong", not "the mouth is a beat behind".

The cost is that the encoder serves two objectives with different information
requirements, and the two can fight. If face reconstruction plateaus while mel keeps
improving, the encoder has likely been captured by the acoustic task — the responses
are, in escalating order: raise `loss.face`, widen `d_model`, or split off the last
encoder layer into two task-specific branches.

## Non-autoregressive by choice

FastSpeech-style parallel decoding, not Tacotron-style autoregression.

Autoregressive decoders produce better prosody but derive alignment from attention,
which can skip or repeat, and which gives you no clean handle on duration at all.
For a system whose entire selling point is alignment, an explicit duration predictor
is worth more than the prosody you give up. It also makes the speaking-rate control
in `synthesize(duration_scale=...)` a one-line operation that necessarily affects
both streams.

## Where durations come from

Training uses forced-alignment targets, teacher-forced. Inference uses the predictor.
This is the standard arrangement and it carries the standard risk: the predictor is
never trained on its own mistakes, so systematic bias compounds across long
utterances.

If long sentences drift, the usual fixes are scheduled sampling on durations, or
predicting durations at word rather than phoneme granularity and distributing within
the word.

## Blendshapes rather than vertices or landmarks

51 ARKit coefficients, sigmoid-bounded (MediaPipe's 52 categories minus the
`_neutral` residual).

- **vs. mesh vertices:** thousands of correlated outputs, most of which have nothing
  to do with speech. Learning the manifold from scratch wastes capacity on cheekbones.
- **vs. 2D landmarks:** view-dependent and conflate head pose with expression. You end
  up modelling camera motion.
- **vs. 3DMM expression parameters:** a reasonable alternative, and unbounded, so drop
  the sigmoid in `FaceHead` and standardise the targets if you switch.

Blendshapes also drop straight into game engines and DCC tools without a retargeting
step.

## The sync loss, honestly

`losses.sync_loss` computes the correlation between per-frame mel energy and the
`jawOpen` coefficient, after standardising both.

It is a proxy, and a crude one. It rewards "mouth open when loud", which is true of
speech in aggregate but says nothing about place of articulation. A model could
satisfy it perfectly while producing a bilabial where a fricative belongs.

The reason it is here anyway: it costs nothing, it needs no extra training, and it
catches gross temporal drift that the two reconstruction losses — each blind to the
other modality — cannot see.

The real version is a contrastive audio-visual scorer: sample short windows, pair
audio with the co-occurring face window as positive and time-shifted windows as
negatives, train a small two-tower embedding, then use its score as a loss. That is
what the original SyncNet does. Keep the `(mel, face, mask) -> scalar` signature and
the swap touches one function.

## Postnet on audio, none on face

The audio head gets a five-layer conv postnet; the face head does not.

Mel spectrograms have fine harmonic structure that a frame-independent linear
projection cannot represent, and the residual conv stack recovers it. Blendshape
trajectories are smooth and low-dimensional — a postnet there mostly learns to
low-pass the output, which is the opposite of what you want, since the perceptually
important moments are the fast transitions on plosives.

Smoothing does happen, but at export (`data.face.smooth`), not in the loss. Smoothing
training targets teaches the model to predict smoothed motion, which reads as
sluggish; smoothing the output removes single-frame jitter without that cost.

## Things deliberately left out

- **Speaker conditioning.** Single-speaker assumed. Multi-speaker means a speaker
  embedding added to the encoder output, and a decision about whether face identity
  and voice identity share it — they probably should not.
- **Pitch and energy predictors.** FastSpeech 2's other variance adaptors. They
  improve prosody and are straightforward to add alongside the duration predictor.
- **Emotion or style tokens.** Would need to condition both heads, and the interesting
  question is whether a single style vector can drive both consistently.
- **The vocoder.** Out of scope; mel to waveform is a solved and separable problem.

## Failure modes and where to look

| Symptom | Likely cause | Where |
|---|---|---|
| Mouth moves, audio silent (or vice versa) | one loss weight collapsed | `configs/*.yaml` loss section |
| Face and audio drift apart over a sentence | duration predictor bias compounding | `models/variance.py` |
| Jittery single-frame animation | no export smoothing | `data/face.py::smooth` |
| Jaw hyperextends on plosives | targets not clamped, or cubic resampling | `data/face.py::clamp_to_valid_range` |
| Trains well, synthesises noise | mel normalisation mismatch with vocoder | `data/audio.py::wav_to_mel` |
| Loss NaN early | length regulator runaway | `models/variance.py`, `model.max_frames` |
| Face loss plateaus, mel keeps falling | encoder captured by acoustic task | raise `loss.face`, or branch the encoder |
