# Vocal Forge (`vocal-forge`)

<p align="center">
  <img src="assets/vocal-forge-256.png" width="96" height="96" alt="Vocal Forge" />
</p>

**Zero-NuGet `.NET 10` From-Scratch Voice Model Creation Studio**

Build, train, audition, and package **brand-new portable voice models (`.safetensors` & native GGUF v3)** from your own recordings — 100% natively in `.NET 10` with **zero external NuGet dependencies**.

Sibling creation studio alongside [`diffusion-forge`](https://github.com/ash-forge/diffusion-forge) (from-scratch image models), [`lora-forge`](https://github.com/ash-forge/lora-forge) (LoRA adapters), and [`mind-forge`](https://github.com/ash-forge/mind-forge) (LLMs) — dedicated strictly to **voice model creation** (while separate runtime engines such as `haven-server-cs` / `haven-voice` serve the finished models).

## The 5-Step From-Scratch Voice Model Workflow

1. **New Model & Blueprint (`init`, `blueprint`, `doctor`)**:
   - Scaffolds a clean project workspace (`raw_audio/`, `dataset_24k/`, `out/`, `vocal_project.vfproj.json`, and `out/train_vocal_kernel.py`) with parameter/VRAM/GFLOPs planners across `TinyFlow`, `HavenVoice` (42M DiT + Vocoder), and `SingingTimbreLora`.
2. **Voice Capture, Audio Hygiene & Dataset Foundry (`audit`, `curate`, `repack`)**:
   - **Universal Audio Import (`NativeWavCodec`)**: Native RIFF/WAVE decoding (PCM 8/16/24/32-bit & float32) plus automatic `.m4a`, `.mp3`, `.flac`, `.ogg`, `.opus`, `.aac`, `.webm` import via local `ffmpeg`.
   - **Musical Vocal Range Profiler (`VocalDspProfiler`)**: Parallel 25 ms YIN CMND scanner reporting lowest/highest sustained musical notes (e.g. `A2 → A4`), P5–P95 tessitura, octave span, and voice classification, alongside SNR, clipping, waveform, and 80-bin Slaney log-mel visualizations.
   - **24 kHz Mic Capture Studio, Dataset Foundry & Transcript Review Studio (`VoiceDatasetFoundry`)**: Guided recording prompts (Web Audio + native Windows WinMM P/Invoke), VAD silence slicing, anti-aliased sinc 24 kHz resampling, 70 Hz Butterworth HPF + `tanh` broadcast mastering, SHA-256 deduplication, multi-speaker folder tagging, optional Whisper/Haven ASR hooks, interactive clip playback & transcript editing with live G2P re-encoding, and POSIX `ustar` `.tar` + `manifest.jsonl` shards.
3. **Train Your Voice Model (`train`, `emit-kernel`, `demo-train`)**:
   - **Native Zero-Python SIMD Trainer (`NativeVocalTrainer` VFMEL003)**: 2-layer residual SiLU Flow-Matching MLP with Classifier-Free Guidance (CFG), AdamW + cosine LR, EMA weights, and 2nd-order Heun ODE sampling.
   - **CUDA & Cloud TPU PyTorch Kernel (`VocalBlueprint.EmitTrainingKernel`)**: Single-file runnable PyTorch CUDA / Google Cloud TPU (`torch_xla`) trainer with BOTH **Acoustic Flow-Matching DiT (`HavenVocalFlow` + LoRA)** AND a clean-room **HiFi-style Neural Vocoder (`HavenNeuralVocoder`)** (`--phase acoustic|vocoder|all`).
4. **Audition Checkpoints & Reference Voice Tools (`audition`, `convert`)**:
   - Audition your trained `.vfckpt` checkpoints with speed, pitch, vocal-tract formant shifting (`-6..+6 st`), vibrato, singing melody contours (`C4:0.4 E4:0.4 G4:0.8`), and Voice-to-Voice conversion — plus optional Kokoro-82M visual voice blending & acoustic reference voice matching for studio prototyping.
5. **Package, Verify & Export Portable Voice Models (`package`, `export-gguf`, `inspect`, `verify`)**:
   - **`VoiceModelPackager`**: Streams your trained acoustic Flow DiT (`.vfckpt` or `.safetensors`), optional trained neural vocoder, speaker roster, and Clean-Room G2P vocab into a portable **`HavenVoiceBundle` `.safetensors`** (`BF16`/`F16`/`F32` with FP32 precision guards on norms/biases/embeddings) and exports constant-RAM native **GGUF v3** (`Q8_0`/`BF16`/`F16`/`F32`).
   - **`VocalCheckpointInspector`**: Streaming header-only inspector AND deep numerical `verify` suite for `.vfckpt`, `.safetensors`, and `.gguf` voice models (zero-NaN/Inf weight scanning, `Q8_0` dequantization checks, 32-byte alignment, and embedded G2P vocabulary validation).

## Quick Start

```bash
# Launch Native Dark-Chrome WPF Desktop Studio (Windows)
dotnet run -c Release

# Build & run full verification suite (25 unit tests)
dotnet build VocalForge.slnx -c Release
dotnet run -c Release --no-build -- test

# 1. Initialize a brand-new Voice Model project
dotnet run -c Release --no-build -- init ./my_voice --name my_voice --arch HavenVoice

# 2. Audit audio hygiene & Musical Vocal Range (.wav, .m4a, .mp3, .flac, .ogg)
dotnet run -c Release --no-build -- audit ./my_voice/raw_audio

# 3. Curate raw recordings into 24 kHz multi-speaker manifest + POSIX .tar shards (repack after transcript edits)
dotnet run -c Release --no-build -- curate ./my_voice/raw_audio ./my_voice/dataset_24k
dotnet run -c Release --no-build -- repack ./my_voice/dataset_24k

# 4. Train natively on CPU (SIMD) or on NVIDIA CUDA / Google Cloud TPU v5e/v6e
dotnet run -c Release --no-build -- train ./my_voice/dataset_24k ./my_voice/out --steps 200
python ./my_voice/out/train_vocal_kernel.py --phase all --steps 2000 --vocoder-steps 1000 --tpu

# 5. Package & deep-verify trained voice weights into portable HavenVoiceBundle .safetensors + GGUF v3
dotnet run -c Release --no-build -- package ./my_voice/out/vocal_model.vfckpt ./my_voice/out/my_voice_bundle.safetensors \
  --precision BF16 --gguf ./my_voice/out/my_voice-q8_0.gguf --quant Q8_0
dotnet run -c Release --no-build -- verify ./my_voice/out/my_voice-q8_0.gguf

# Optional: launch Headless Web Model Creation Workbench on :18940
dotnet run -c Release --no-build -- serve --open
```

### Windows & Linux Self-Contained Publish / Installers

```powershell
dotnet build VocalForge.slnx -c Release
.\publish.ps1
pwsh -File installer\build-installer-license.ps1   # generates INSTALLER_LICENSE.txt for installer\VocalForge.iss
```

## License

Multi-licensed under GNU AGPLv3 (`LICENSE`), Vocal Forge Commercial License (`COMMERCIAL_LICENSE.md`), and Vocal Forge Resell Commercial License (`RESELL_COMMERCIAL_LICENSE.md`). Copyright (C) 2026 Daniel Elliott / Barrer Software. Your recordings, datasets, and trained voice models are always 100% yours.
