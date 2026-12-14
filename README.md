# Vocal Forge (`vocal-forge`)

<p align="center">
  <img src="assets/vocal-forge-256.png" width="96" height="96" alt="Vocal Forge" />
</p>

**Zero-NuGet `.NET 10` From-Scratch Voice, TTS & Singing Timbre Studio**

Sibling sovereign Forge pillar alongside `model-studio-ide` (LLMs), `diffusion-forge` (from-scratch image models), `lora-forge` (LoRA adapters), and `haven-server-cs` (control plane) — built 100% natively in `.NET 10` with **zero external NuGet dependencies**.

## Highlights (`v0.3.0`)

- **Native Binary RIFF/WAVE Codec & Broadcast Mastering (`NativeWavCodec`, `VocalDspProfiler`)**: Parses PCM 8/16/24/32-bit and IEEE float32 WAV chunks (including `JUNK` and `WAVE_FORMAT_EXTENSIBLE`), applies Blackman-windowed sinc anti-aliasing downsampling to `24 kHz`, 70 Hz 2nd-order Butterworth high-pass rumble filtering, smooth `tanh` soft-limiting, and 8 ms edge de-click fades.
- **SIMD Spectral DSP, Formant-Shifted HNM Vocoder & Voice Conversion**: `Vector<float>` SIMD `Dot`/`Axpy`/`Rms`, cached 80-bin Slaney log-mel filterbank, sub-sample parabolic autocorrelation $F_0$ pitch & energy extraction, **Fast Griffin-Lim** (momentum `0.99`), **Harmonic-Plus-Noise (HNM) Vocoder** with independent pitch shift (`-12..+12 st`), **vocal-tract formant shifting (`-6..+6 st` without chipmunking)**, sinusoidal vibrato, **Musical Melody Score Singing** (`C4:0.4 E4:0.4 G4:0.8` with portamento), and **Voice-to-Voice Conversion + Reference Timbre Transfer**.
- **Built-In 24 kHz Mic Capture Studio (Web & Native Windows WinMM)**: Guided phonetically balanced recording prompts with live VU meters in both the Headless Web Studio (zero-dep Web Audio PCM16) and the native WPF Desktop Studio (pure `winmm.dll` P/Invoke), saving mastered 24 kHz `.wav` + `.txt` pairs straight into Dataset Foundry.
- **Clean-Room G2P, Text Normalizer & Multi-Speaker VAD Dataset Foundry**: Normalizes numbers, years, decimals, percentages, units (`24kHz`), contractions, and acronyms into 49 ARPAbet + prosody tokens; VAD-slices recordings, auto-tags speakers from subfolders (`raw/<speaker>/*.wav`), deduplicates via SHA-256, supports Whisper / `haven-server-cs` ASR hooks, and packs POSIX `ustar` `.tar` + `manifest.jsonl` shards.
- **SIMD Residual Rectified Flow Trainer (`VFMEL003` + V1/V2 Compat)**: 2-layer residual SiLU MLP with **Classifier-Free Guidance (CFG)** conditioning dropout, **AdamW + warmup/cosine LR**, **EMA weights**, **2nd-order Heun ODE sampler**, SafeTensors export, streaming `VocalCheckpointInspector`, and **1-click Quick Demo Train** (synthetic 2-speaker formant corpus → curate → train → synth).
- **Production CUDA & Cloud TPU DiT Kernel Emitter (`VocalBlueprint`)**: Emits a complete, runnable single-file PyTorch CUDA / `torch_xla` TPU Flow-Matching DiT training script with phoneme cross-attention, AdaLN speaker/$F_0$ modulation, SwiGLU, LoRA adapters (`SingingTimbreLora`), BF16 autocast, EMA, and SafeTensors export.
- **OpenAI-Compatible TTS Server, Live `haven-server-cs` Bridge & Native Dark-Chrome WPF Studio**:
  - `VocalForgeApiServer` (`:18940`) exposes `POST /v1/audio/speech` (`wav` & raw `pcm`), `GET /v1/models`, `GET /v1/audio/voices`, live `haven-server-cs` probe, binary WAV audit/convert uploads, mic capture save, async training/demo jobs, and optional fail-closed Bearer / `X-API-Key` auth.
  - `dotnet run` (or `VocalForge.exe`) on Windows launches the custom dark-chrome WPF Desktop Studio with native `WriteableBitmap` waveform & 80-bin mel/F0 visualizations, drag-and-drop WAV auditing, live loss curve, and WinMM mic recording.

## Quick Start

```bash
# Build & run full verification test suite
dotnet build VocalForge.csproj -c Release
dotnet run -c Release --no-build -- test

# Launch Native WPF Desktop Studio (Windows)
dotnet run -c Release --no-build

# Runtime & SIMD check + live haven-server-cs probe
dotnet run -c Release --no-build -- doctor
dotnet run -c Release --no-build -- haven-check

# 1-Click end-to-end demo (generate 2-speaker corpus -> curate -> train VFMEL003)
dotnet run -c Release --no-build -- demo-train ./demo_out --steps 90

# Synthesize speech or musical singing with formant shift, CFG & melody contour
dotnet run -c Release --no-build -- synth ./demo_out/model/vocal_model.vfckpt "Sovereign voice shining bright" ./sing.wav \
  --speaker ash --melody "C4:0.4 E4:0.4 G4:0.5 C5:0.8" --formant 1.0 --vibrato 0.25

# Voice-to-Voice pitch, formant shift & reference speaker timbre transfer
dotnet run -c Release --no-build -- convert ./input.wav ./converted.wav --pitch 4 --formant -1.5 --vibrato 0.2

# Launch Headless Web Studio + OpenAI /v1/audio/speech TTS server on :18940
dotnet run -c Release --no-build -- serve --open
```

### OpenAI-Compatible TTS (`haven-server-cs` Plug-In Ready)

```bash
curl -X POST http://127.0.0.1:18940/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"vocal-forge-default","voice":"ash","input":"Hello from Vocal Forge!","speed":1.0,"pitch_semitones":0,"formant_semitones":0,"response_format":"wav"}' \
  --output speech.wav
```

### Windows Self-Contained Publish (`win-x64` & `linux-x64`)

```powershell
dotnet build VocalForge.slnx -c Release
.\publish.ps1
```

## License

Multi-licensed under GNU AGPLv3 (`LICENSE`), Vocal Forge Commercial License (`COMMERCIAL_LICENSE.md`), and Vocal Forge Resell Commercial License (`RESELL_COMMERCIAL_LICENSE.md`). Copyright (C) 2026 Daniel Elliott / Barrer Software.
