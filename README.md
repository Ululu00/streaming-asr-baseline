# Streaming ASR System Baseline

This project implements a baseline streaming subtitle system for Project 1,
"Streaming ASR System".

The target clips are only:

- `dataset/clip00_raw.mp4`
- `dataset/clip01_raw.mp4`
- `dataset/clip02_raw.mp4`
- `dataset/clip03_raw.mp4`
- `dataset/clip04_raw.mp4`

The pipeline does not load, parse, or use demo annotations from `clip05` to
`clip09` for target generation.

## Setup

Install ffmpeg and make sure it is available on `PATH`.

Install Python packages in your conda environment:

```powershell
pip install -r requirements.txt
```

Pyannote models may require Hugging Face access. If needed, set one of:

```powershell
$env:HF_TOKEN="your_huggingface_token"
```

or:

```powershell
$env:HUGGINGFACE_TOKEN="your_huggingface_token"
```

## Run One Clip

```powershell
python -m src.main --data_dir dataset --output_dir outputs --clips clip00 --model_size small.en
```

If faster-whisper fails with `cublas64_12.dll is not found`, force CPU ASR:

```powershell
python -m src.main --data_dir dataset --output_dir outputs --clips clip00 --model_size small.en --asr_device cpu --asr_compute_type int8
```

If your pyannote installation uses another embedding checkpoint, pass it
explicitly:

```powershell
python -m src.main --data_dir dataset --output_dir outputs --clips clip00 --model_size small.en --pyannote_model pyannote/embedding
```

## Run All Target Clips

```powershell
python -m src.main --data_dir dataset --output_dir outputs --model_size small.en
```

## Outputs

The system writes:

- `outputs/annotation.json`
- `outputs/clip00_annotation.json`
- `outputs/clip01_annotation.json`
- `outputs/clip02_annotation.json`
- `outputs/clip03_annotation.json`
- `outputs/clip04_annotation.json`
- `outputs/clip00_subtitled.mp4`
- `outputs/clip01_subtitled.mp4`
- `outputs/clip02_subtitled.mp4`
- `outputs/clip03_subtitled.mp4`
- `outputs/clip04_subtitled.mp4`

Check outputs with:

```powershell
Get-ChildItem outputs -File | Sort-Object Name | Select-Object Name,Length
```

## Streaming Constraint

The simulator loads each WAV into memory for convenience, but every model call
receives an `AudioWindow` whose `end_sample` is asserted to be no later than the
current simulated playback sample. VAD, ASR, and speaker attribution all call
this assertion immediately before inference.

Whisper is never called once on the full clip before streaming simulation. It is
called only on the rolling buffer ending at the current playback time.

## Local Agreement

The stabilizer compares ASR hypotheses at the word level after whitespace
normalization. A word prefix is committed only when it appears consistently
across `local_agreement_n` consecutive decode steps. Committed words are
append-only and are never modified after commitment. The unstable suffix remains
partial text and may change over time.

## Rendering

Rendered videos are generated from time-indexed subtitle snapshots captured
during streaming. They are not rendered from final committed JSON alone. Stable
committed text and unstable partial text are displayed separately.

## Speaker Attribution

Normal speaker attribution uses pyannote audio embeddings for recent streaming
audio and cosine similarity against the provided `clipXX_spkA_embedding.npy` and
`clipXX_spkB_embedding.npy` vectors.

For dependency debugging only, `--debug_speaker_fallback` labels speech as
speaker `A` if pyannote cannot run. Do not use that fallback for final normal
generation.
