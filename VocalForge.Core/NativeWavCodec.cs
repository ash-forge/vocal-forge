// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace VocalForge.Core;

/// <summary>
/// Zero-dependency binary RIFF/WAVE reader/writer, Blackman-windowed sinc anti-aliasing resampler,
/// Catmull-Rom cubic resampler, DC blocker, and soft-limited RMS normalizer.
/// </summary>
public static class NativeWavCodec
{
    public const int MaxSupportedSampleRate = 768_000;

    private static readonly HashSet<string> SupportedExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".wav", ".m4a", ".mp3", ".flac", ".ogg", ".opus", ".aac", ".webm", ".wma"
    };

    private static readonly object FfmpegLock = new();
    private static string? _cachedFfmpegPath;
    private static volatile bool _ffmpegSearched;

    public static bool IsSupportedAudioExtension(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return false;
        string ext = Path.GetExtension(path);
        return !string.IsNullOrEmpty(ext) && SupportedExtensions.Contains(ext);
    }

    public static string? FindFfmpegPath()
    {
        if (_ffmpegSearched) return _cachedFfmpegPath;
        lock (FfmpegLock)
        {
            if (_ffmpegSearched) return _cachedFfmpegPath;

            bool isWin = RuntimeInformation.IsOSPlatform(OSPlatform.Windows);
            string exeName = isWin ? "ffmpeg.exe" : "ffmpeg";
            string? found = null;

            string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (string dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                try
                {
                    string candidate = Path.Combine(dir, exeName);
                    if (File.Exists(candidate))
                    {
                        found = Path.GetFullPath(candidate);
                        break;
                    }
                }
                catch { }
            }

            if (found == null && isWin)
            {
                string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
                string[] extra =
                [
                    Path.Combine(localApp, "Microsoft", "WinGet", "Links", "ffmpeg.exe"),
                    @"C:\ffmpeg\bin\ffmpeg.exe",
                    @"C:\Program Files\ffmpeg\bin\ffmpeg.exe"
                ];
                foreach (string c in extra)
                {
                    if (File.Exists(c))
                    {
                        found = Path.GetFullPath(c);
                        break;
                    }
                }
            }

            _cachedFfmpegPath = found;
            _ffmpegSearched = true;
            return _cachedFfmpegPath;
        }
    }

    /// <summary>
    /// Reads any supported audio file (.wav natively; .m4a, .mp3, .flac, .ogg, .opus, .aac, .webm, .wma
    /// via automatic local ffmpeg transcode to 24 kHz mono PCM16 WAV).
    /// </summary>
    public static WavAudioData ReadAudioFile(string path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            throw new FileNotFoundException("Audio file not found.", path);

        if (path.EndsWith(".wav", StringComparison.OrdinalIgnoreCase))
            return ReadWav(path);

        return TranscodeWithFfmpeg(path);
    }

    /// <summary>
    /// Decodes raw audio bytes (.wav natively via RIFF/WAVE header, or .m4a/.mp3/.flac/.ogg via ffmpeg).
    /// </summary>
    public static WavAudioData DecodeAudioBytes(byte[] bytes, string? fileNameHint = null)
    {
        if (bytes.Length >= 12 && bytes.AsSpan(0, 4).SequenceEqual("RIFF"u8) && bytes.AsSpan(8, 4).SequenceEqual("WAVE"u8))
            return DecodeWav(bytes);

        string ext = !string.IsNullOrWhiteSpace(fileNameHint) ? Path.GetExtension(fileNameHint) : "";
        if (string.IsNullOrWhiteSpace(ext) || !SupportedExtensions.Contains(ext))
            ext = ".m4a";

        string tempDir = Path.Combine(Path.GetTempPath(), $"vf_dec_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string inPath = Path.Combine(tempDir, "input" + ext);
            File.WriteAllBytes(inPath, bytes);
            return TranscodeWithFfmpeg(inPath);
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    private static WavAudioData TranscodeWithFfmpeg(string inputPath)
    {
        string? ffmpeg = FindFfmpegPath();
        if (string.IsNullOrWhiteSpace(ffmpeg))
            throw new NotSupportedException($"Non-WAV format '{Path.GetExtension(inputPath)}' requires ffmpeg on PATH (or convert to .wav).");

        string tempDir = Path.Combine(Path.GetTempPath(), $"vf_ff_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string outWav = Path.Combine(tempDir, "decoded_24k.wav");
            var psi = new ProcessStartInfo
            {
                FileName = ffmpeg,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            psi.ArgumentList.Add("-hide_banner");
            psi.ArgumentList.Add("-loglevel");
            psi.ArgumentList.Add("error");
            psi.ArgumentList.Add("-y");
            psi.ArgumentList.Add("-i");
            psi.ArgumentList.Add(inputPath);
            psi.ArgumentList.Add("-ac");
            psi.ArgumentList.Add("1");
            psi.ArgumentList.Add("-ar");
            psi.ArgumentList.Add("24000");
            psi.ArgumentList.Add("-c:a");
            psi.ArgumentList.Add("pcm_s16le");
            psi.ArgumentList.Add(outWav);

            using var proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to launch ffmpeg.");
            var stdoutTask = proc.StandardOutput.ReadToEndAsync();
            var stderrTask = proc.StandardError.ReadToEndAsync();
            if (!proc.WaitForExit(45_000))
            {
                try { proc.Kill(entireProcessTree: true); } catch { }
                throw new TimeoutException("ffmpeg audio decode timed out after 45 seconds.");
            }
            string stderr = stderrTask.GetAwaiter().GetResult();
            _ = stdoutTask.GetAwaiter().GetResult();
            if (proc.ExitCode != 0 || !File.Exists(outWav))
                throw new InvalidDataException($"ffmpeg failed to decode '{Path.GetFileName(inputPath)}': {stderr.Trim()}");

            return ReadWav(outWav);
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    public static WavAudioData ReadWav(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        return DecodeWav(bytes);
    }

    public static WavAudioData DecodeWav(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < 44)
            throw new InvalidDataException("Audio buffer is smaller than the minimum 44-byte RIFF/WAVE header.");

        if (!bytes[0..4].SequenceEqual("RIFF"u8) || !bytes[8..12].SequenceEqual("WAVE"u8))
            throw new InvalidDataException("Invalid RIFF/WAVE header signature.");

        int audioFormat = 0;
        int channels = 0;
        int sampleRate = 0;
        int bitsPerSample = 0;
        ReadOnlySpan<byte> dataSpan = default;
        bool hasFmt = false;
        bool hasData = false;

        long pos = 12;
        while (pos + 8 <= bytes.Length)
        {
            int iPos = (int)pos;
            var chunkId = bytes.Slice(iPos, 4);
            uint rawChunkSize = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(iPos + 4, 4));
            long payloadStart = pos + 8;
            int chunkSize;
            if (rawChunkSize == 0xFFFFFFFFu && chunkId.SequenceEqual("data"u8))
            {
                // Streaming/piped WAV uses 0xFFFFFFFF placeholder for data length -> consume remaining bytes
                chunkSize = (int)Math.Max(0L, bytes.Length - payloadStart);
            }
            else if (rawChunkSize > int.MaxValue)
            {
                throw new InvalidDataException("Corrupt WAV chunk length exceeds 2 GB.");
            }
            else
            {
                chunkSize = (int)rawChunkSize;
            }

            int available = (int)Math.Max(0L, Math.Min(chunkSize, bytes.Length - payloadStart));
            var payload = bytes.Slice((int)payloadStart, available);

            if (chunkId.SequenceEqual("fmt "u8) && payload.Length >= 16)
            {
                audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(payload[0..2]);
                channels = BinaryPrimitives.ReadUInt16LittleEndian(payload[2..4]);
                sampleRate = BinaryPrimitives.ReadInt32LittleEndian(payload[4..8]);
                bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(payload[14..16]);

                // WAVE_FORMAT_EXTENSIBLE: subformat GUID first 2 bytes at offset 24
                if (audioFormat == 0xFFFE && payload.Length >= 26)
                {
                    audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(payload[24..26]);
                }
                hasFmt = true;
            }
            else if (chunkId.SequenceEqual("data"u8))
            {
                dataSpan = payload;
                hasData = true;
            }

            // Chunks are word-aligned (padded to even byte boundaries); 0-byte chunks (JUNK/PAD ) are valid
            long padded = (long)chunkSize + (chunkSize & 1);
            long nextPos = payloadStart + padded;
            if (nextPos < payloadStart || nextPos > bytes.Length) break;
            pos = nextPos;
        }

        if (!hasFmt || !hasData)
            throw new InvalidDataException("Missing required 'fmt ' or 'data' chunk in WAV file.");
        if (channels <= 0 || channels > 64 || sampleRate <= 0 || sampleRate > MaxSupportedSampleRate)
            throw new InvalidDataException($"Invalid WAV format: channels={channels}, rate={sampleRate}.");

        int bytesPerSample = bitsPerSample / 8;
        if (bytesPerSample <= 0)
            throw new InvalidDataException($"Unsupported bits per sample: {bitsPerSample}.");

        int frameSize = channels * bytesPerSample;
        int frameCount = dataSpan.Length / frameSize;
        float[] mono = new float[frameCount];
        float invChannels = 1f / channels;

        for (int f = 0; f < frameCount; f++)
        {
            double sum = 0.0;
            int frameOffset = f * frameSize;
            for (int c = 0; c < channels; c++)
            {
                int off = frameOffset + c * bytesPerSample;
                float sample = DecodeSample(dataSpan.Slice(off, bytesPerSample), audioFormat, bitsPerSample);
                sum += sample;
            }
            mono[f] = (float)(sum * invChannels);
        }

        return new WavAudioData(sampleRate, channels, bitsPerSample, audioFormat, mono);
    }

    private static float DecodeSample(ReadOnlySpan<byte> s, int format, int bits)
    {
        if (format == 3 && bits == 32)
        {
            float v = BinaryPrimitives.ReadSingleLittleEndian(s);
            return float.IsFinite(v) ? Math.Clamp(v, -1.5f, 1.5f) : 0f;
        }
        if (format == 1)
        {
            return bits switch
            {
                8 => (s[0] - 128) / 128f,
                16 => BinaryPrimitives.ReadInt16LittleEndian(s) / 32768f,
                24 => DecodeInt24(s) / 8388608f,
                32 => BinaryPrimitives.ReadInt32LittleEndian(s) / 2147483648f,
                _ => throw new NotSupportedException($"Unsupported PCM bit depth: {bits}.")
            };
        }
        throw new NotSupportedException($"Unsupported WAV audio format={format}, bits={bits}.");
    }

    private static int DecodeInt24(ReadOnlySpan<byte> s)
    {
        int v = s[0] | (s[1] << 8) | (s[2] << 16);
        if ((v & 0x800000) != 0) v |= unchecked((int)0xFF000000);
        return v;
    }

    public static void WriteWavPcm16(string path, ReadOnlySpan<float> monoSamples, int sampleRate)
    {
        byte[] bytes = EncodeWavPcm16(monoSamples, sampleRate);
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllBytes(path, bytes);
    }

    public static byte[] EncodeWavPcm16(ReadOnlySpan<float> monoSamples, int sampleRate)
    {
        if (sampleRate <= 0 || sampleRate > MaxSupportedSampleRate)
            throw new ArgumentOutOfRangeException(nameof(sampleRate), "Sample rate out of valid range.");

        int dataBytes = monoSamples.Length * 2;
        byte[] buf = new byte[44 + dataBytes];
        Span<byte> s = buf;

        Encoding.ASCII.GetBytes("RIFF", s[0..4]);
        BinaryPrimitives.WriteInt32LittleEndian(s[4..8], 36 + dataBytes);
        Encoding.ASCII.GetBytes("WAVE", s[8..12]);
        Encoding.ASCII.GetBytes("fmt ", s[12..16]);
        BinaryPrimitives.WriteInt32LittleEndian(s[16..20], 16);
        BinaryPrimitives.WriteUInt16LittleEndian(s[20..22], 1); // PCM
        BinaryPrimitives.WriteUInt16LittleEndian(s[22..24], 1); // Mono
        BinaryPrimitives.WriteInt32LittleEndian(s[24..28], sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(s[28..32], sampleRate * 2);
        BinaryPrimitives.WriteUInt16LittleEndian(s[32..34], 2);
        BinaryPrimitives.WriteUInt16LittleEndian(s[34..36], 16);
        Encoding.ASCII.GetBytes("data", s[36..40]);
        BinaryPrimitives.WriteInt32LittleEndian(s[40..44], dataBytes);

        for (int i = 0; i < monoSamples.Length; i++)
        {
            float raw = float.IsFinite(monoSamples[i]) ? monoSamples[i] : 0f;
            float clamped = Math.Clamp(raw, -1.0f, 1.0f);
            int q = (int)MathF.Round(clamped * 32767f);
            short pcm = (short)Math.Clamp(q, short.MinValue, short.MaxValue);
            BinaryPrimitives.WriteInt16LittleEndian(s.Slice(44 + i * 2, 2), pcm);
        }

        return buf;
    }

    /// <summary>
    /// Bandlimited Blackman-windowed sinc resampler with automatic anti-aliasing low-pass cutoff
    /// when downsampling (e.g. 48 kHz -> 24 kHz) to prevent Nyquist foldback aliasing.
    /// </summary>
    public static float[] ResampleSinc(ReadOnlySpan<float> src, int srcRate, int dstRate, int halfLobes = 12)
    {
        if (src.IsEmpty || srcRate == dstRate) return src.ToArray();
        if (srcRate <= 0 || dstRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(dstRate), "Sample rates must be positive.");

        halfLobes = Math.Clamp(halfLobes, 1, 64);
        double ratio = (double)srcRate / dstRate;
        int outLen = Math.Max(1, (int)Math.Round(src.Length / ratio));
        float[] dst = new float[outLen];

        // When downsampling (ratio > 1), scale sinc cutoff by 0.92 / ratio to suppress aliases above new Nyquist
        double cutoff = ratio > 1.0 ? 0.92 / ratio : 0.96;
        double support = ratio > 1.0 ? halfLobes * ratio : halfLobes;
        int radius = Math.Clamp((int)Math.Ceiling(support), 4, 96);

        for (int i = 0; i < outLen; i++)
        {
            double center = i * ratio;
            int start = Math.Max(0, (int)Math.Floor(center) - radius);
            int end = Math.Min(src.Length - 1, (int)Math.Ceiling(center) + radius);

            double acc = 0.0;
            double wSum = 0.0;
            for (int k = start; k <= end; k++)
            {
                double x = k - center;
                double u = x / support;
                if (Math.Abs(u) >= 1.0) continue;

                // Blackman window over [-support, +support]
                double winArg = Math.PI * (u + 1.0);
                double win = 0.42 - 0.5 * Math.Cos(winArg) + 0.08 * Math.Cos(2.0 * winArg);

                double sx = Math.PI * cutoff * x;
                double sinc = Math.Abs(sx) < 1e-8 ? 1.0 : Math.Sin(sx) / sx;

                double w = sinc * win;
                acc += src[k] * w;
                wSum += w;
            }

            dst[i] = wSum > 1e-9 ? (float)(acc / wSum) : 0f;
        }

        return dst;
    }

    /// <summary>
    /// Resamples mono float audio. Uses anti-aliased windowed-sinc when downsampling and
    /// 4-tap Catmull-Rom cubic interpolation when upsampling.
    /// </summary>
    public static float[] ResampleCubic(ReadOnlySpan<float> src, int srcRate, int dstRate)
    {
        if (src.IsEmpty || srcRate == dstRate) return src.ToArray();
        if (srcRate <= 0 || dstRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(dstRate), "Sample rates must be positive.");

        if (srcRate > dstRate)
            return ResampleSinc(src, srcRate, dstRate);

        double ratio = (double)srcRate / dstRate;
        int outLen = Math.Max(1, (int)Math.Round(src.Length / ratio));
        float[] dst = new float[outLen];
        int lastIdx = src.Length - 1;

        for (int i = 0; i < outLen; i++)
        {
            double pos = i * ratio;
            int idx = (int)Math.Floor(pos);
            double t = pos - idx;

            float y0 = src[Math.Clamp(idx - 1, 0, lastIdx)];
            float y1 = src[Math.Clamp(idx, 0, lastIdx)];
            float y2 = src[Math.Clamp(idx + 1, 0, lastIdx)];
            float y3 = src[Math.Clamp(idx + 2, 0, lastIdx)];

            double a = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
            double b = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
            double c = -0.5 * y0 + 0.5 * y2;
            double d = y1;

            dst[i] = (float)(((a * t + b) * t + c) * t + d);
        }

        return dst;
    }

    /// <summary>
    /// Removes DC offset and normalizes RMS loudness to targetRmsDbfs with a soft peak ceiling.
    /// </summary>
    public static float[] NormalizeAudio(ReadOnlySpan<float> src, float targetRmsDbfs = -20.0f, float peakCeiling = 0.96f)
    {
        float[] outBuf = src.ToArray();
        if (outBuf.Length == 0) return outBuf;

        // Sanitize NaN/Inf samples before DC removal so one corrupt sample cannot poison the entire clip
        double mean = 0.0;
        for (int i = 0; i < outBuf.Length; i++)
        {
            if (!float.IsFinite(outBuf[i])) outBuf[i] = 0f;
            mean += outBuf[i];
        }
        mean /= outBuf.Length;
        for (int i = 0; i < outBuf.Length; i++) outBuf[i] -= (float)mean;

        float rms = ScalarMath.Rms(outBuf);
        if (rms > 1e-6f)
        {
            float targetRms = ScalarMath.DbfsToLinear(targetRmsDbfs);
            float gain = Math.Min(targetRms / rms, 32f);
            float knee = peakCeiling * 0.85f;
            float headroom = Math.Max(1e-4f, peakCeiling - knee);
            for (int i = 0; i < outBuf.Length; i++)
            {
                float v = outBuf[i] * gain;
                float av = MathF.Abs(v);
                if (av > knee)
                {
                    // C1-continuous soft-knee tanh limiting above 85% of ceiling (no step discontinuity at peakCeiling)
                    float sign = MathF.Sign(v);
                    float excess = (av - knee) / headroom;
                    v = sign * (knee + headroom * MathF.Tanh(excess));
                }
                outBuf[i] = v;
            }
        }

        return outBuf;
    }

    public static string ComputePcmSha256(ReadOnlySpan<float> samples, int sampleRate)
    {
        byte[] encoded = EncodeWavPcm16(samples, sampleRate);
        return Convert.ToHexString(SHA256.HashData(encoded)).ToLowerInvariant();
    }
}
