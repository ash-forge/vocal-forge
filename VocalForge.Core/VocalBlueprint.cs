// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Globalization;
using System.Text;
using System.Text.Json;

namespace VocalForge.Core;

/// <summary>
/// Architecture presets, VRAM/GFLOPs capacity planner, project persistence (.vfproj.json),
/// and single-file production CUDA / Google Cloud TPU (torch_xla) Flow-Matching DiT training kernel emitter.
/// </summary>
public static class VocalBlueprint
{
    public static VocalBlueprintConfig CreatePreset(VocalModelArchitecture arch) => arch switch
    {
        VocalModelArchitecture.TinyFlow => new VocalBlueprintConfig
        {
            ProjectName = "tiny-flow-cpu",
            Architecture = VocalModelArchitecture.TinyFlow,
            SampleRate = 24000,
            MelBins = 80,
            HiddenDim = 192,
            Layers = 4,
            Heads = 4,
            SpeakerEmbedDim = 64,
            VocabSize = CleanRoomG2p.Inventory.Length,
            LoraRank = 8,
            LoraAlpha = 8f,
            LearningRate = 3e-4f
        },
        VocalModelArchitecture.SingingTimbreLora => new VocalBlueprintConfig
        {
            ProjectName = "singing-timbre-lora",
            Architecture = VocalModelArchitecture.SingingTimbreLora,
            SampleRate = 24000,
            MelBins = 80,
            HiddenDim = 512,
            Layers = 12,
            Heads = 8,
            SpeakerEmbedDim = 256,
            VocabSize = CleanRoomG2p.Inventory.Length,
            LoraRank = 32,
            LoraAlpha = 32f,
            LearningRate = 1e-4f
        },
        _ => new VocalBlueprintConfig
        {
            ProjectName = "haven-voice-24k",
            Architecture = VocalModelArchitecture.HavenVoice,
            SampleRate = 24000,
            MelBins = 80,
            HiddenDim = 512,
            Layers = 12,
            Heads = 8,
            SpeakerEmbedDim = 192,
            VocabSize = CleanRoomG2p.Inventory.Length,
            LoraRank = 16,
            LoraAlpha = 16f,
            LearningRate = 2e-4f
        }
    };

    public static BlueprintEstimate Estimate(VocalBlueprintConfig cfg)
    {
        long d = cfg.HiddenDim;
        long layers = cfg.Layers;
        long perLayerParams = 12L * d * d + 6L * d; // Self/cross-attn projections + SwiGLU FFN
        long ioParams = (long)cfg.VocabSize * d + (long)cfg.MelBins * d * 2L + (long)cfg.SpeakerEmbedDim * d;
        long vocoderParams = cfg.Architecture == VocalModelArchitecture.TinyFlow ? 1_200_000L : 8_500_000L;
        long totalParams = ioParams + layers * perLayerParams + vocoderParams;

        long trainableParams = cfg.Architecture == VocalModelArchitecture.SingingTimbreLora
            ? layers * 4L * 2L * d * cfg.LoraRank + (long)cfg.SpeakerEmbedDim * d
            : totalParams;

        double f32Mb = totalParams * 4.0 / (1024.0 * 1024.0);
        double bf16Mb = totalParams * 2.0 / (1024.0 * 1024.0);
        double q8Mb = totalParams * 1.0625 / (1024.0 * 1024.0);
        double trainVramGb = (trainableParams * 16.0 + totalParams * 2.0) / (1024.0 * 1024.0 * 1024.0) + 0.6;

        double framesPerSec = (double)cfg.SampleRate / cfg.HopLength;
        double gflopsPerSec = (2.0 * totalParams * framesPerSec) / 1e9;

        string targetHw = cfg.Architecture == VocalModelArchitecture.TinyFlow
            ? "Pure CPU AVX2/SIMD (<= 2 GB RAM)"
            : (trainVramGb <= 8.0 ? "CUDA 8+ GB GPU or Pure CPU Baseline" : "CUDA 12+ GB GPU / Cloud TPU v5e/v6e");

        return new BlueprintEstimate(
            cfg.Architecture.ToString(),
            totalParams,
            trainableParams,
            f32Mb,
            bf16Mb,
            q8Mb,
            trainVramGb,
            gflopsPerSec,
            targetHw);
    }

    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    public static void SaveProject(string path, VocalBlueprintConfig cfg)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        string json = JsonSerializer.Serialize(cfg, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(path, json, Utf8NoBom);
    }

    public static VocalBlueprintConfig LoadProject(string path)
    {
        string json = File.ReadAllText(path, Encoding.UTF8);
        return JsonSerializer.Deserialize<VocalBlueprintConfig>(json)
            ?? throw new InvalidDataException("Invalid .vfproj.json project file.");
    }

    /// <summary>
    /// Initializes a clean-room Vocal Forge model creation workspace matching Diffusion Forge's
    /// 5-step project layout (raw_audio/, dataset_24k/, out/, vocal_project.vfproj.json, train_vocal_kernel.py).
    /// </summary>
    public static VoiceProjectInitResult InitProject(
        string projectDir,
        string? projectName = null,
        VocalModelArchitecture arch = VocalModelArchitecture.HavenVoice)
    {
        string fullDir = Path.GetFullPath(projectDir);
        string rawDir = Path.Combine(fullDir, "raw_audio");
        string curatedDir = Path.Combine(fullDir, "dataset_24k");
        string outDir = Path.Combine(fullDir, "out");

        Directory.CreateDirectory(fullDir);
        Directory.CreateDirectory(rawDir);
        Directory.CreateDirectory(curatedDir);
        Directory.CreateDirectory(outDir);

        var cfg = CreatePreset(arch);
        if (!string.IsNullOrWhiteSpace(projectName))
            cfg.ProjectName = projectName.Trim();
        else
            cfg.ProjectName = Path.GetFileName(fullDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));

        string projFile = Path.Combine(fullDir, "vocal_project.vfproj.json");
        SaveProject(projFile, cfg);
        string kernelPath = EmitTrainingKernel(cfg, curatedDir, outDir);

        return new VoiceProjectInitResult(fullDir, projFile, cfg, rawDir, curatedDir, outDir, kernelPath);
    }

    /// <summary>
    /// Generates a self-contained single-file Python CUDA / Cloud TPU (torch_xla) Flow-Matching DiT training kernel
    /// with cross-attention phoneme conditioning, speaker/F0 AdaLN modulation, optional LoRA adapters, BF16 autocast,
    /// EMA weights, and SafeTensors checkpoint export matching Vocal Forge's manifest.jsonl dataset format.
    /// Zero Python is needed for dataset prep, G2P, CPU training, or preview synthesis.
    /// </summary>
    public static string EmitTrainingKernel(VocalBlueprintConfig cfg, string datasetDir, string outDir)
    {
        var ci = CultureInfo.InvariantCulture;
        string path = Path.Combine(outDir, "train_vocal_kernel.py");
        Directory.CreateDirectory(outDir);
        string escapedDataDir = EscapePyString(datasetDir);
        string escapedOutDir = EscapePyString(outDir);
        string useLora = cfg.Architecture == VocalModelArchitecture.SingingTimbreLora ? "True" : "False";

        string script = $$"""
#!/usr/bin/env python3
# Generated by Vocal Forge (Copyright (C) 2026 Daniel Elliott / Barrer Software)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial
# Target Architecture: {{cfg.Architecture}} | SampleRate={{cfg.SampleRate}}Hz | MelBins={{cfg.MelBins}}

import argparse
import contextlib
import copy
import json
import math
import os
import struct
import time
import wave
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CFG = {
    "architecture": "{{cfg.Architecture}}",
    "sample_rate": {{cfg.SampleRate}},
    "fft_size": {{cfg.FftSize}},
    "hop_length": {{cfg.HopLength}},
    "mel_bins": {{cfg.MelBins}},
    "hidden_dim": {{cfg.HiddenDim}},
    "layers": {{cfg.Layers}},
    "heads": {{cfg.Heads}},
    "vocab_size": {{cfg.VocabSize}},
    "speaker_dim": {{cfg.SpeakerEmbedDim}},
    "use_lora": {{useLora}},
    "lora_rank": {{cfg.LoraRank}},
    "lora_alpha": {{cfg.LoraAlpha.ToString("G", ci)}},
    "lr": {{cfg.LearningRate.ToString("G", ci)}},
    "dataset_dir": "{{escapedDataDir}}",
    "out_dir": "{{escapedOutDir}}",
}


def build_mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 20.0, fmax: float = 8000.0) -> torch.Tensor:
    fmax = min(fmax, sr * 0.5)
    hz_to_mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mel_pts = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = torch.tensor([mel_to_hz(float(m)) for m in mel_pts], dtype=torch.float32)
    fft_freqs = torch.linspace(0.0, sr * 0.5, n_fft // 2 + 1)
    bank = torch.zeros(n_mels, n_fft // 2 + 1, dtype=torch.float32)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        enorm = 2.0 / max(1e-6, float(right - left))
        up = (fft_freqs - left) / max(1e-6, float(center - left))
        down = (right - fft_freqs) / max(1e-6, float(right - center))
        bank[m] = torch.clamp(torch.minimum(up, down), min=0.0) * enorm
    return bank


def read_wav_mono(path: Path) -> torch.Tensor:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw == 2:
        vals = struct.unpack(f"<{len(frames)//2}h", frames)
        t = torch.tensor(vals, dtype=torch.float32) / 32768.0
    else:
        raise ValueError(f"Expected 16-bit PCM WAV from Vocal Forge curate output, got {sw*8}-bit: {path}")
    if ch > 1:
        t = t.view(-1, ch).mean(dim=1)
    return t


class VocalManifestDataset(Dataset):
    def __init__(self, dataset_dir: str, max_frames: int = 512):
        self.root = Path(dataset_dir)
        self.max_frames = max_frames
        self.entries = []
        self.speakers = {"default": 0}
        manifest = self.root / "manifest.jsonl"
        if not manifest.exists():
            raise FileNotFoundError(f"manifest.jsonl not found in {dataset_dir}; run 'vocal-forge curate' first.")
        with open(manifest, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                spk = rec.get("SpeakerId", "default") or "default"
                if spk not in self.speakers:
                    self.speakers[spk] = len(self.speakers)
                self.entries.append(rec)
        self.needs_review_count = sum(1 for r in self.entries if r.get("TranscriptSource") == "needs_review")
        if self.entries and self.needs_review_count > 0:
            print(f"[VocalForge Warning] {self.needs_review_count}/{len(self.entries)} clip(s) are marked 'needs_review' without verified transcripts. Add .txt sidecars or Whisper ASR before production training.")
        self.mel_bank = build_mel_filterbank(CFG["sample_rate"], CFG["fft_size"], CFG["mel_bins"])
        self.hann = torch.hann_window(CFG["fft_size"])

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        rec = self.entries[idx]
        wav_path = self.root / rec["AudioRelativePath"]
        wav = read_wav_mono(wav_path)
        stft = torch.stft(wav, n_fft=CFG["fft_size"], hop_length=CFG["hop_length"], window=self.hann, return_complex=True)
        mag = stft.abs()
        mel = torch.log(torch.clamp(self.mel_bank @ mag, min=1e-5)).transpose(0, 1)  # [T, MelBins]
        if mel.size(0) > self.max_frames:
            mel = mel[: self.max_frames]
        raw_toks = rec.get("TokenIds") or [1, 3, 2]
        vocab_max = max(1, CFG["vocab_size"] - 1)
        tokens = torch.tensor([min(max(0, int(t)), vocab_max) for t in raw_toks], dtype=torch.long)
        spk_id = self.speakers.get(rec.get("SpeakerId", "default") or "default", 0)
        f0 = float(rec.get("MedianF0Hz", 180.0) or 180.0)
        return mel, tokens, spk_id, f0


def make_collate_fn(static_frames: int = 0, static_tokens: int = 0):
    def collate_vocal_batch(batch):
        max_t = static_frames if static_frames > 0 else max(x[0].size(0) for x in batch)
        max_tok = static_tokens if static_tokens > 0 else max(x[1].size(0) for x in batch)
        b = len(batch)
        mels = torch.zeros(b, max_t, CFG["mel_bins"], dtype=torch.float32)
        mel_mask = torch.zeros(b, max_t, dtype=torch.float32)
        toks = torch.zeros(b, max_tok, dtype=torch.long)
        spks = torch.zeros(b, dtype=torch.long)
        f0s = torch.zeros(b, dtype=torch.float32)
        for i, (mel, tok, spk, f0) in enumerate(batch):
            t_len = min(mel.size(0), max_t)
            k_len = min(tok.size(0), max_tok)
            mels[i, :t_len] = mel[:t_len]
            mel_mask[i, :t_len] = 1.0
            toks[i, :k_len] = tok[:k_len]
            spks[i] = spk
            f0s[i] = math.log2(max(50.0, f0) / 180.0)
        return mels, mel_mask, toks, spks, f0s
    return collate_vocal_batch


class LoRALinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, rank: int, alpha: float):
        super().__init__()
        self.base = nn.Linear(in_f, out_f)
        self.lora_a = nn.Parameter(torch.randn(rank, in_f) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank))
        self.scale = alpha / max(1, rank)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


class FlowBlock(nn.Module):
    def __init__(self, dim: int, heads: int, use_lora: bool = False, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_cross = nn.RMSNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.RMSNorm(dim)
        lin = (lambda a, b: LoRALinear(a, b, rank, alpha)) if use_lora else nn.Linear
        self.ffn_gate = lin(dim, dim * 4)
        self.ffn_up = lin(dim, dim * 4)
        self.ffn_down = lin(dim * 4, dim)
        self.ada_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))

    def forward(self, x, text_ctx, cond_vec, mel_key_pad_mask=None, text_key_pad_mask=None):
        shift, scale = self.ada_mod(cond_vec).unsqueeze(1).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + scale) + shift
        x = x + self.self_attn(h, h, h, key_padding_mask=mel_key_pad_mask, need_weights=False)[0]
        hc = self.norm_cross(x)
        x = x + self.cross_attn(hc, text_ctx, text_ctx, key_padding_mask=text_key_pad_mask, need_weights=False)[0]
        hf = self.norm2(x)
        x = x + self.ffn_down(F.silu(self.ffn_gate(hf)) * self.ffn_up(hf))
        return x


class HavenVocalFlow(nn.Module):
    def __init__(self, num_speakers: int = 64):
        super().__init__()
        d = CFG["hidden_dim"]
        self.mel_in = nn.Linear(CFG["mel_bins"], d)
        self.txt_emb = nn.Embedding(CFG["vocab_size"], d)
        self.txt_enc = nn.TransformerEncoderLayer(d_model=d, nhead=CFG["heads"], dim_feedforward=d * 2, activation="gelu", batch_first=True)
        self.spk_emb = nn.Embedding(max(1, num_speakers), CFG["speaker_dim"])
        self.spk_proj = nn.Linear(CFG["speaker_dim"] + 1, d)
        self.t_proj = nn.Sequential(nn.Linear(16, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([
            FlowBlock(d, CFG["heads"], CFG["use_lora"], CFG["lora_rank"], CFG["lora_alpha"])
            for _ in range(CFG["layers"])
        ])
        self.final_norm = nn.RMSNorm(d)
        self.vel_out = nn.Linear(d, CFG["mel_bins"])

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        freqs = (2.0 ** torch.arange(8, device=t.device, dtype=t.dtype)) * math.pi
        args = t.view(-1, 1) * freqs.view(1, -1)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def _pos_embed(self, seq_len: int, dim: int, device, dtype) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim))
        pe = torch.zeros(seq_len, dim, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].size(1)])
        return pe.unsqueeze(0)

    def forward(self, xt, t, tokens, speaker_ids=None, f0_norm=None, mel_mask=None):
        b, seq_len, _ = xt.shape
        if speaker_ids is None:
            speaker_ids = torch.zeros(b, dtype=torch.long, device=xt.device)
        if f0_norm is None:
            f0_norm = torch.zeros(b, dtype=xt.dtype, device=xt.device)

        tok_pad_mask = (tokens == 0)
        mel_pad_mask = (mel_mask < 0.5) if mel_mask is not None else None

        txt_pos = self._pos_embed(tokens.size(1), CFG["hidden_dim"], xt.device, xt.dtype)
        text_ctx = self.txt_enc(self.txt_emb(tokens) + txt_pos, src_key_padding_mask=tok_pad_mask)

        spk_feat = torch.cat([self.spk_emb(speaker_ids), f0_norm.view(-1, 1)], dim=-1)
        cond_vec = self.t_proj(self._time_embed(t)) + self.spk_proj(spk_feat)

        h = self.mel_in(xt) + self._pos_embed(seq_len, CFG["hidden_dim"], xt.device, xt.dtype)
        for blk in self.blocks:
            h = blk(h, text_ctx, cond_vec, mel_key_pad_mask=mel_pad_mask, text_key_pad_mask=tok_pad_mask)
        return self.vel_out(self.final_norm(h))


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        pad = (kernel_size * dilation - dilation) // 2
        self.c1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.c2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        h = F.leaky_relu(x, 0.1)
        h = F.leaky_relu(self.c1(h), 0.1)
        return x + self.c2(h)


class HavenNeuralVocoder(nn.Module):
    # Clean-room HiFi-style neural mel-to-24kHz waveform generator (hop=256 = 8x8x4 upsampling).
    def __init__(self, mel_bins: int = 80, base_ch: int = 256):
        super().__init__()
        self.conv_pre = nn.Conv1d(mel_bins, base_ch, kernel_size=7, padding=3)
        self.up1 = nn.ConvTranspose1d(base_ch, base_ch // 2, kernel_size=16, stride=8, padding=4)
        self.res1 = nn.Sequential(ResBlock1D(base_ch // 2, 3, 1), ResBlock1D(base_ch // 2, 3, 3))
        self.up2 = nn.ConvTranspose1d(base_ch // 2, base_ch // 4, kernel_size=16, stride=8, padding=4)
        self.res2 = nn.Sequential(ResBlock1D(base_ch // 4, 3, 1), ResBlock1D(base_ch // 4, 3, 3))
        self.up3 = nn.ConvTranspose1d(base_ch // 4, base_ch // 8, kernel_size=8, stride=4, padding=2)
        self.res3 = nn.Sequential(ResBlock1D(base_ch // 8, 3, 1), ResBlock1D(base_ch // 8, 3, 3))
        self.conv_post = nn.Conv1d(base_ch // 8, 1, kernel_size=7, padding=3)

    def forward(self, mel_bt):
        # mel_bt: [B, T, MelBins] -> [B, MelBins, T] -> [B, T*256]
        x = self.conv_pre(mel_bt.transpose(1, 2))
        x = self.res1(self.up1(F.leaky_relu(x, 0.1)))
        x = self.res2(self.up2(F.leaky_relu(x, 0.1)))
        x = self.res3(self.up3(F.leaky_relu(x, 0.1)))
        return torch.tanh(self.conv_post(F.leaky_relu(x, 0.1))).squeeze(1)


class RealStftMag(nn.Module):
    # Pure real-valued Conv1d DFT magnitude (zero complex64 ops -> 100% compatible with Google Cloud TPU torch_xla autograd)
    def __init__(self, n_fft: int, hop_length: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        bins = n_fft // 2 + 1
        win = torch.hann_window(n_fft, dtype=torch.float32)
        n = torch.arange(n_fft, dtype=torch.float32).unsqueeze(0)
        k = torch.arange(bins, dtype=torch.float32).unsqueeze(1)
        angles = 2.0 * math.pi * k * n / n_fft
        self.register_buffer("cos_basis", (torch.cos(angles) * win.unsqueeze(0)).unsqueeze(1))
        self.register_buffer("sin_basis", (-torch.sin(angles) * win.unsqueeze(0)).unsqueeze(1))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: [B, L] -> mag: [B, bins, T]
        x = F.pad(wav.float().unsqueeze(1), (self.n_fft // 2, self.n_fft // 2))
        re = F.conv1d(x, self.cos_basis, stride=self.hop_length)
        im = F.conv1d(x, self.sin_basis, stride=self.hop_length)
        return torch.sqrt(re * re + im * im + 1e-10)


class MultiResRealStftLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.stfts = nn.ModuleList([RealStftMag(512, 128), RealStftMag(1024, 256)])

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = F.l1_loss(pred.float(), target.float())
        for stft in self.stfts:
            sp = stft(pred)
            st = stft(target)
            loss = loss + F.l1_loss(torch.log(sp.clamp(min=1e-5)), torch.log(st.clamp(min=1e-5)))
        return loss


def save_safetensors_compat(model: nn.Module, path: Path, metadata: dict) -> Path:
    try:
        from safetensors.torch import save_file
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(path), metadata=metadata)
        return path
    except ImportError:
        pt_path = path.with_suffix(".pt")
        print("[VocalForge Warning] Python package 'safetensors' is not installed; falling back to PyTorch .pt (install 'safetensors' for Vocal Forge packaging).")
        torch.save({"state_dict": model.state_dict(), "metadata": metadata}, str(pt_path))
        return pt_path


def main():
    ap = argparse.ArgumentParser(description="Vocal Forge CUDA/TPU From-Scratch Voice Model Trainer (Acoustic DiT + Neural Vocoder)")
    ap.add_argument("--data", default=CFG["dataset_dir"])
    ap.add_argument("--out", default=CFG["out_dir"])
    ap.add_argument("--phase", choices=["acoustic", "vocoder", "all"], default="all")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--vocoder-steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=512, help="Static frame ceiling (fixed shape on TPU prevents XLA recompilation)")
    ap.add_argument("--max-tokens", type=int, default=256, help="Static token ceiling (fixed shape on TPU prevents XLA recompilation)")
    ap.add_argument("--lr", type=float, default=CFG["lr"])
    ap.add_argument("--base-checkpoint", default="", help="Optional pretrained .safetensors/.pt base weights (recommended for SingingTimbreLora)")
    ap.add_argument("--tpu", action="store_true", help="Enable Google Cloud TPU via torch_xla")
    ap.add_argument("--dry-run", action="store_true", help="Instantiate models and report parameters without training")
    args = ap.parse_args()

    xm = None
    if args.tpu:
        import torch_xla.core.xla_model as xm  # type: ignore
        device = xm.xla_device()
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if args.dry_run:
        model = HavenVocalFlow().to(device)
        voc = HavenNeuralVocoder(CFG["mel_bins"]).to(device)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        voc_p = sum(p.numel() for p in voc.parameters())
        print(f"[VocalForge Kernel] device={device} arch={CFG['architecture']} dit={total:,} (trainable={trainable:,}) vocoder={voc_p:,}")
        return

    ds = VocalManifestDataset(args.data, max_frames=args.max_frames)
    if len(ds) == 0:
        raise ValueError(f"Dataset manifest in '{args.data}' contains 0 utterances.")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "engine": "VocalForge",
        "architecture": CFG["architecture"],
        "sample_rate": str(CFG["sample_rate"]),
        "mel_bins": str(CFG["mel_bins"]),
        "hop_length": str(CFG["hop_length"]),
        "speakers": ",".join(ds.speakers.keys()),
    }

    if args.phase in ("acoustic", "all"):
        eff_batch = min(args.batch_size, len(ds))
        # On Cloud TPU, pad every batch to fixed (max_frames, max_tokens) and drop partial tail batches so XLA compiles once
        collate_fn = make_collate_fn(args.max_frames if args.tpu else 0, args.max_tokens if args.tpu else 0)
        drop_last = bool(args.tpu and len(ds) >= eff_batch)
        loader = DataLoader(ds, batch_size=eff_batch, shuffle=True, drop_last=drop_last, collate_fn=collate_fn)
        model = HavenVocalFlow(num_speakers=max(64, len(ds.speakers))).to(device)
        if args.base_checkpoint:
            bc = Path(args.base_checkpoint)
            if bc.suffix.lower() == ".safetensors":
                from safetensors.torch import load_file
                sd = load_file(str(bc))
            else:
                sd = torch.load(str(bc), map_location="cpu", weights_only=True)
                if isinstance(sd, dict) and "state_dict" in sd:
                    sd = sd["state_dict"]
            missing, unexpected = model.load_state_dict(sd, strict=False)
            print(f"[VocalForge Acoustic DiT] Loaded base checkpoint {bc} (missing={len(missing)}, unexpected={len(unexpected)})")
        elif CFG["use_lora"]:
            print("[VocalForge Warning] SingingTimbreLora initialized without --base-checkpoint; base weights are random.")
        ema_model = copy.deepcopy(model).eval()

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

        print(f"[VocalForge Acoustic DiT] device={device} utterances={len(ds)} speakers={len(ds.speakers)} steps={args.steps} static_tpu={args.tpu}")
        step = 0
        t0 = time.time()
        while step < args.steps:
            for mels, mel_mask, toks, spks, f0s in loader:
                step += 1
                mels, mel_mask, toks, spks, f0s = mels.to(device), mel_mask.to(device), toks.to(device), spks.to(device), f0s.to(device)
                x0 = torch.randn_like(mels)
                t = torch.rand(mels.size(0), device=device) * 0.96 + 0.02
                t_b = t.view(-1, 1, 1)
                xt = ((1.0 - t_b) * x0 + t_b * mels) * mel_mask.unsqueeze(-1)
                target_v = mels - x0

                opt.zero_grad(set_to_none=True)
                if xm is not None:
                    amp_ctx = torch.autocast(device_type="xla", dtype=torch.bfloat16)
                elif device.type == "cuda" and torch.cuda.is_bf16_supported():
                    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                else:
                    amp_ctx = contextlib.nullcontext()
                with amp_ctx:
                    pred_v = model(xt, t, toks, spks, f0s, mel_mask=mel_mask)
                    sq_err = ((pred_v - target_v) ** 2).mean(dim=-1) * mel_mask
                    loss = sq_err.sum() / mel_mask.sum().clamp(min=1.0)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                if xm is not None:
                    xm.optimizer_step(opt)
                    xm.mark_step()
                else:
                    opt.step()

                decay = min(0.995, (step + 1) / (step + 10))
                with torch.no_grad():
                    for ep, p in zip(ema_model.parameters(), model.parameters()):
                        ep.mul_(decay).add_(p, alpha=1.0 - decay)

                if step == 1 or step % 50 == 0 or step >= args.steps:
                    print(f"Acoustic Step {step}/{args.steps} | FlowLoss={loss.item():.4f} | elapsed={time.time()-t0:.1f}s")
                if step >= args.steps:
                    break

        out_path = save_safetensors_compat(ema_model, out_dir / "haven_vocal_dit.safetensors", meta)
        print(f"[VocalForge Kernel] Saved Acoustic Flow DiT EMA -> {out_path}")

    if args.phase in ("vocoder", "all"):
        voc = HavenNeuralVocoder(CFG["mel_bins"]).to(device)
        vopt = torch.optim.AdamW(voc.parameters(), lr=2e-4, betas=(0.8, 0.99))
        stft_loss_fn = MultiResRealStftLoss().to(device)
        mel_stft = RealStftMag(CFG["fft_size"], CFG["hop_length"]).to(device)
        mel_bank = ds.mel_bank.to(device)
        seg_frames = 32
        seg_samples = seg_frames * CFG["hop_length"]
        print(f"[VocalForge Neural Vocoder] device={device} steps={args.vocoder_steps} seg_samples={seg_samples}")
        t0 = time.time()
        for vstep in range(1, args.vocoder_steps + 1):
            wavs = []
            for _ in range(min(args.batch_size, len(ds))):
                rec = ds.entries[(vstep + len(wavs)) % len(ds.entries)]
                w = read_wav_mono(ds.root / rec["AudioRelativePath"])
                if w.numel() < seg_samples:
                    w = F.pad(w, (0, seg_samples - w.numel()))
                else:
                    off = torch.randint(0, w.numel() - seg_samples + 1, (1,)).item()
                    w = w[off : off + seg_samples]
                wavs.append(w)
            batch_wav = torch.stack(wavs, dim=0).to(device)
            with torch.no_grad():
                mag = mel_stft(batch_wav)
                mel = torch.log(torch.clamp(torch.einsum("mf,bft->bmt", mel_bank, mag), min=1e-5))[:, :, :seg_frames].transpose(1, 2)
            vopt.zero_grad(set_to_none=True)
            pred_wav = voc(mel)
            min_len = min(pred_wav.size(1), batch_wav.size(1))
            vloss = stft_loss_fn(pred_wav[:, :min_len], batch_wav[:, :min_len])
            vloss.backward()
            torch.nn.utils.clip_grad_norm_(voc.parameters(), 1.0)
            if xm is not None:
                xm.optimizer_step(vopt)
                xm.mark_step()
            else:
                vopt.step()
            if vstep == 1 or vstep % 50 == 0 or vstep >= args.vocoder_steps:
                print(f"Vocoder Step {vstep}/{args.vocoder_steps} | StftLoss={vloss.item():.4f} | elapsed={time.time()-t0:.1f}s")

        voc_path = save_safetensors_compat(voc, out_dir / "haven_vocal_vocoder.safetensors", meta)
        print(f"[VocalForge Kernel] Saved Neural Vocoder -> {voc_path}")


if __name__ == "__main__":
    main()
""";
        // Write clean BOM-less UTF-8 with LF endings so Linux shebang (#!/usr/bin/env python3) & ast.parse work cleanly.
        File.WriteAllText(path, script.Replace("\r\n", "\n"), Utf8NoBom);
        return path;
    }

    private static string EscapePyString(string raw) =>
        (raw ?? "")
            .Replace("\\", "\\\\")
            .Replace("\"", "\\\"")
            .Replace("\r", "\\r")
            .Replace("\n", "\\n")
            .Replace("\t", "\\t");
}
