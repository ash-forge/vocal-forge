// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace VocalForge.Core;

/// <summary>
/// Voice Activity Detection (VAD) silence slicer, NAS-safe multi-speaker dataset scanner,
/// anti-aliased 24 kHz resampler, loudness normalizer, optional Whisper/Haven ASR transcription hook,
/// and streaming POSIX ustar .tar + JSONL manifest builder.
/// </summary>
public static class VoiceDatasetFoundry
{
    private static readonly HashSet<string> SkipDirectories = new(StringComparer.OrdinalIgnoreCase)
    {
        "#recycle", "@eaDir", "$RECYCLE.BIN", "System Volume Information", ".git", "node_modules", "staging", "output"
    };

    private static readonly HttpClient SharedHttp = new(new HttpClientHandler { AllowAutoRedirect = false }) { Timeout = TimeSpan.FromSeconds(45) };
    private static readonly ConcurrentDictionary<string, object> ManifestLocks = new(StringComparer.OrdinalIgnoreCase);

    private static object GetManifestLock(string datasetDir) =>
        ManifestLocks.GetOrAdd(Path.GetFullPath(datasetDir), _ => new object());

    public static List<SpeechSegment> SliceOnSilence(
        ReadOnlySpan<float> mono,
        int sampleRate,
        float silenceThresholdDbfs = -38.0f,
        double minClipSec = 1.2,
        double maxClipSec = 12.0,
        double mergeGapSec = 0.35,
        double padSec = 0.12)
    {
        List<SpeechSegment> segments = new();
        if (mono.Length == 0 || sampleRate <= 0) return segments;

        int frameSize = Math.Max(1, (int)(sampleRate * 0.02)); // 20ms frame
        int frameCount = mono.Length / frameSize;
        if (frameCount == 0) return segments;

        float[] frameDbfs = new float[frameCount];
        float[] sorted = new float[frameCount];
        for (int f = 0; f < frameCount; f++)
        {
            float rms = ScalarMath.Rms(mono.Slice(f * frameSize, frameSize));
            float db = ScalarMath.LinearToDbfs(rms);
            frameDbfs[f] = db;
            sorted[f] = db;
        }
        Array.Sort(sorted);
        float noiseFloorDb = sorted[(int)(frameCount * 0.10)];
        float peakDb = sorted[frameCount - 1];
        // Pure digital silence / room tone below floor must NOT be promoted into active speech
        if (peakDb < silenceThresholdDbfs + 2.0f)
            return segments;
        float dynamicThresh = MathF.Max(silenceThresholdDbfs, noiseFloorDb + 8.0f);
        if (dynamicThresh > peakDb - 4.0f)
            dynamicThresh = MathF.Max(silenceThresholdDbfs, peakDb - 6.0f);

        bool[] active = new bool[frameCount];
        for (int f = 0; f < frameCount; f++) active[f] = frameDbfs[f] >= dynamicThresh;

        // Bridge short pauses inside natural speech phrases
        int mergeFrames = Math.Max(1, (int)(mergeGapSec / 0.02));
        int fIdx = 0;
        while (fIdx < frameCount)
        {
            if (active[fIdx])
            {
                int nextActive = fIdx + 1;
                while (nextActive < frameCount && !active[nextActive] && (nextActive - fIdx) <= mergeFrames)
                    nextActive++;
                if (nextActive < frameCount && active[nextActive])
                {
                    for (int k = fIdx + 1; k < nextActive; k++) active[k] = true;
                }
            }
            fIdx++;
        }

        int padFrames = Math.Max(0, (int)(padSec / 0.02));
        int minSamples = Math.Max(1, (int)(minClipSec * sampleRate));
        int maxSamples = Math.Max(minSamples + frameSize, (int)(maxClipSec * sampleRate));
        int fadeSamples = Math.Min(sampleRate / 65, minSamples / 4); // ~15ms smooth edge ramp

        int pos = 0;
        int segIndex = 0;
        while (pos < frameCount)
        {
            while (pos < frameCount && !active[pos]) pos++;
            if (pos >= frameCount) break;

            int runStart = Math.Max(0, pos - padFrames);
            while (pos < frameCount && active[pos]) pos++;
            int runEnd = Math.Min(frameCount, pos + padFrames);

            int sampleStart = runStart * frameSize;
            int sampleEnd = Math.Min(mono.Length, runEnd * frameSize);

            // Split long monologues cleanly near local energy minima
            int cur = sampleStart;
            while (cur < sampleEnd)
            {
                int len = sampleEnd - cur;
                int cutEnd = sampleEnd;
                if (len > maxSamples)
                {
                    int searchStart = cur + minSamples;
                    int searchLimit = Math.Min(sampleEnd, cur + maxSamples);
                    int bestCut = searchLimit;
                    float lowestRms = float.MaxValue;
                    for (int probe = searchStart; probe + frameSize <= searchLimit; probe += frameSize)
                    {
                        float r = ScalarMath.Rms(mono.Slice(probe, frameSize));
                        if (r < lowestRms)
                        {
                            lowestRms = r;
                            bestCut = probe + frameSize / 2;
                        }
                    }
                    cutEnd = bestCut;
                }

                int segLen = cutEnd - cur;
                if (segLen >= minSamples)
                {
                    float[] clip = mono.Slice(cur, segLen).ToArray();
                    ApplyCosineTaper(clip, fadeSamples);
                    float rms = ScalarMath.Rms(clip);
                    float peak = 0f;
                    for (int i = 0; i < clip.Length; i++)
                    {
                        float a = MathF.Abs(clip[i]);
                        if (a > peak) peak = a;
                    }
                    segments.Add(new SpeechSegment(
                        segIndex++,
                        (double)cur / sampleRate,
                        (double)cutEnd / sampleRate,
                        (double)segLen / sampleRate,
                        ScalarMath.LinearToDbfs(rms),
                        peak,
                        clip));
                }

                cur = cutEnd;
            }
        }

        return segments;
    }

    private static void ApplyCosineTaper(float[] clip, int fadeSamples)
    {
        int n = Math.Min(fadeSamples, clip.Length / 2);
        for (int i = 0; i < n; i++)
        {
            float gain = 0.5f * (1f - MathF.Cos(MathF.PI * i / n));
            clip[i] *= gain;
            clip[clip.Length - 1 - i] *= gain;
        }
    }

    public static DatasetBuildReport BuildDataset(
        string sourceDir,
        string outputDir,
        VocalBlueprintConfig config,
        bool packTarShard = true,
        DatasetCurateOptions? options = null,
        Action<string>? log = null,
        CancellationToken ct = default)
    {
        options ??= new DatasetCurateOptions { PackTarShard = packTarShard };
        bool shouldPackTar = packTarShard && options.PackTarShard;

        if (!Directory.Exists(sourceDir))
            throw new DirectoryNotFoundException($"Source audio directory not found: {sourceDir}");

        string wavOutDir = Path.Combine(outputDir, "wavs");
        Directory.CreateDirectory(wavOutDir);

        string fullSourceRoot = Path.GetFullPath(sourceDir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        List<string> wavFiles = EnumerateWavSafe(sourceDir);
        HashSet<string> seenHashes = new(StringComparer.Ordinal);
        HashSet<string> usedUttIds = new(StringComparer.OrdinalIgnoreCase);
        HashSet<string> speakersFound = new(StringComparer.OrdinalIgnoreCase);
        List<DatasetManifestEntry> entries = new();
        List<RejectedAudioRecord> rejections = new();

        int duplicateSkipped = 0;
        double totalDuration = 0.0;

        log?.Invoke($"Scanning '{sourceDir}': found {wavFiles.Count} audio file(s).");

        foreach (string file in wavFiles)
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                WavAudioData raw = NativeWavCodec.ReadAudioFile(file);
                if (raw.DurationSeconds < config.MinClipSec || raw.MonoSamples.Length == 0)
                {
                    rejections.Add(new RejectedAudioRecord(file, $"Clip shorter than MinClipSec ({raw.DurationSeconds:F2}s < {config.MinClipSec:F2}s)"));
                    continue;
                }

                float[] resampled = raw.SampleRate == config.SampleRate
                    ? raw.MonoSamples
                    : NativeWavCodec.ResampleSinc(raw.MonoSamples, raw.SampleRate, config.SampleRate);

                string speakerId = InferSpeakerId(file, fullSourceRoot, options.DefaultSpeaker);
                var (baseTranscript, baseSource) = LoadTranscriptOrFilename(file);

                bool wasSliced = raw.DurationSeconds > config.MaxClipSec;
                List<SpeechSegment> segments = wasSliced
                    ? SliceOnSilence(
                        resampled,
                        config.SampleRate,
                        silenceThresholdDbfs: options.SilenceThresholdDbfs,
                        minClipSec: config.MinClipSec,
                        maxClipSec: config.MaxClipSec,
                        mergeGapSec: options.MergeGapSec)
                    : [new SpeechSegment(0, 0.0, (double)resampled.Length / config.SampleRate, (double)resampled.Length / config.SampleRate, ScalarMath.LinearToDbfs(ScalarMath.Rms(resampled)), 0f, resampled)];

                if (segments.Count == 0)
                {
                    rejections.Add(new RejectedAudioRecord(file, "No active speech segments detected above silence threshold."));
                    continue;
                }

                string stem = SanitizeStem(Path.GetFileNameWithoutExtension(file));
                string spkPrefix = speakerId.Equals("default", StringComparison.OrdinalIgnoreCase) ? "" : SanitizeStem(speakerId) + "_";

                foreach (SpeechSegment seg in segments)
                {
                    ct.ThrowIfCancellationRequested();
                    float[] norm = NativeWavCodec.NormalizeAudio(seg.Samples, config.TargetRmsDbfs);

                    // Optional SNR hygiene filter
                    float snrDb = EstimateClipSnrDb(norm, config.SampleRate);
                    if (options.EnforceMinSnr && snrDb < options.MinSnrDb)
                    {
                        rejections.Add(new RejectedAudioRecord(file, $"Segment {seg.Index} below SNR floor ({snrDb:F1} dB < {options.MinSnrDb:F1} dB)"));
                        continue;
                    }

                    string sha = NativeWavCodec.ComputePcmSha256(norm, config.SampleRate);
                    if (!seenHashes.Add(sha))
                    {
                        duplicateSkipped++;
                        continue;
                    }

                    string baseUttId = segments.Count == 1 ? $"{spkPrefix}{stem}" : $"{spkPrefix}{stem}_{seg.Index:D4}";
                    if (baseUttId.Length > 78) baseUttId = baseUttId[..78];
                    string uttId = baseUttId;
                    int collision = 2;
                    while (!usedUttIds.Add(uttId))
                    {
                        string suffix = $"_{collision++}";
                        uttId = (baseUttId.Length + suffix.Length > 84 ? baseUttId[..(84 - suffix.Length)] : baseUttId) + suffix;
                    }
                    string relPath = $"wavs/{uttId}.wav";
                    string fullOutPath = Path.Combine(outputDir, "wavs", $"{uttId}.wav");
                    NativeWavCodec.WriteWavPcm16(fullOutPath, norm, config.SampleRate);

                    string segTranscript = baseTranscript;
                    string transcriptSource = baseSource;

                    // When slicing a long recording into multiple clips, try optional Whisper/Haven ASR first,
                    // otherwise clear transcript and flag 'needs_review' rather than mislabeling every slice with the whole file's transcript.
                    if (wasSliced && segments.Count > 1)
                    {
                        string? asrText = TryAutoTranscribe(fullOutPath, options, ct);
                        if (!string.IsNullOrWhiteSpace(asrText))
                        {
                            segTranscript = asrText.Trim();
                            transcriptSource = "whisper";
                        }
                        else
                        {
                            segTranscript = "";
                            transcriptSource = "needs_review";
                        }
                    }
                    else if (baseSource is "filename" or "needs_review" && (!string.IsNullOrWhiteSpace(options.TranscribeEndpointUrl) || !string.IsNullOrWhiteSpace(options.WhisperCliPath)))
                    {
                        string? asrText = TryAutoTranscribe(fullOutPath, options, ct);
                        if (!string.IsNullOrWhiteSpace(asrText))
                        {
                            segTranscript = asrText.Trim();
                            transcriptSource = "whisper";
                        }
                    }

                    var (f0, voicedRatio) = VocalDspProfiler.EstimatePitchAutocorr(norm, config.SampleRate);
                    var (phonemes, tokenIds) = string.IsNullOrWhiteSpace(segTranscript)
                        ? ("<bos> <unk> <eos>", new[] { 1, 3, 2 })
                        : CleanRoomG2p.Encode(segTranscript);

                    speakersFound.Add(speakerId);
                    entries.Add(new DatasetManifestEntry(
                        uttId,
                        relPath,
                        segTranscript,
                        phonemes,
                        tokenIds,
                        seg.DurationSeconds,
                        config.SampleRate,
                        ScalarMath.LinearToDbfs(ScalarMath.Rms(norm)),
                        f0,
                        sha,
                        speakerId,
                        transcriptSource,
                        voicedRatio,
                        snrDb));
                    totalDuration += seg.DurationSeconds;
                }
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex)
            {
                rejections.Add(new RejectedAudioRecord(file, ex.Message));
                log?.Invoke($"Skipped '{Path.GetFileName(file)}': {ex.Message}");
            }
        }

        string manifestPath = Path.Combine(outputDir, "manifest.jsonl");
        using (var sw = new StreamWriter(manifestPath, append: false, Encoding.UTF8))
        {
            foreach (var e in entries)
                sw.WriteLine(JsonSerializer.Serialize(e));
        }

        File.WriteAllText(Path.Combine(outputDir, "vocab.json"), CleanRoomG2p.ExportVocabJson(), Encoding.UTF8);

        string? shardPath = null;
        if (shouldPackTar && entries.Count > 0)
        {
            shardPath = Path.Combine(outputDir, "dataset-000000.tar");
            WriteUstarTarShard(outputDir, entries, shardPath);
        }

        var speakerList = speakersFound.OrderBy(s => s, StringComparer.OrdinalIgnoreCase).ToList();
        int needsReviewCount = entries.Count(e => string.Equals(e.TranscriptSource, "needs_review", StringComparison.OrdinalIgnoreCase));
        log?.Invoke($"Curated {entries.Count} clip(s) across {Math.Max(1, speakerList.Count)} speaker(s) ({totalDuration / 60.0:F2} min), {duplicateSkipped} duplicate(s), {rejections.Count} rejected.");
        if (needsReviewCount > 0)
            log?.Invoke($"Note: {needsReviewCount}/{entries.Count} clip(s) need real transcripts ('needs_review'). Add .txt sidecars, record via Mic Capture prompts, or pass --transcribe-url / --whisper-cli before neural training.");

        return new DatasetBuildReport(
            sourceDir,
            outputDir,
            wavFiles.Count,
            entries.Count,
            duplicateSkipped,
            rejections.Count,
            totalDuration / 3600.0,
            manifestPath,
            shardPath,
            speakerList,
            rejections,
            needsReviewCount);
    }

    private static string InferSpeakerId(string filePath, string fullSourceRoot, string? explicitDefault)
    {
        if (!string.IsNullOrWhiteSpace(explicitDefault))
            return explicitDefault.Trim();

        string? parent = Path.GetDirectoryName(Path.GetFullPath(filePath));
        if (string.IsNullOrEmpty(parent)) return "default";

        string relDir = Path.GetRelativePath(fullSourceRoot, parent);
        if (string.IsNullOrWhiteSpace(relDir) || relDir == ".") return "default";

        string firstFolder = relDir.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)[0];
        if (string.IsNullOrWhiteSpace(firstFolder) || firstFolder.Equals("wavs", StringComparison.OrdinalIgnoreCase))
            return "default";

        return SanitizeStem(firstFolder);
    }

    private static float EstimateClipSnrDb(ReadOnlySpan<float> mono, int sampleRate)
    {
        int frameLen = Math.Max(64, (int)(sampleRate * 0.02));
        List<float> rms = new();
        for (int i = 0; i + frameLen <= mono.Length; i += frameLen)
            rms.Add(ScalarMath.Rms(mono.Slice(i, frameLen)));
        if (rms.Count < 4) return 30f;
        rms.Sort();
        float noise = MathF.Max(rms[(int)(rms.Count * 0.10)], 1e-6f);
        float speech = MathF.Max(rms[(int)(rms.Count * 0.90)], noise);
        return 20f * MathF.Log10(speech / noise);
    }

    private static string? TryAutoTranscribe(string wavPath, DatasetCurateOptions opts, CancellationToken ct)
    {
        // Option A: Local Haven Server CS / Whisper HTTP endpoint
        if (!string.IsNullOrWhiteSpace(opts.TranscribeEndpointUrl))
        {
            try
            {
                using var form = new MultipartFormDataContent();
                byte[] wavBytes = File.ReadAllBytes(wavPath);
                var fileContent = new ByteArrayContent(wavBytes);
                fileContent.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
                form.Add(fileContent, "file", Path.GetFileName(wavPath));

                using var req = new HttpRequestMessage(HttpMethod.Post, opts.TranscribeEndpointUrl) { Content = form };
                if (!string.IsNullOrWhiteSpace(opts.TranscribeApiKey))
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", opts.TranscribeApiKey);

                using var resp = SharedHttp.Send(req, ct);
                if (resp.IsSuccessStatusCode)
                {
                    using var s = resp.Content.ReadAsStream(ct);
                    using var doc = JsonDocument.Parse(s);
                    if (doc.RootElement.TryGetProperty("text", out var tEl) && tEl.ValueKind == JsonValueKind.String)
                        return tEl.GetString();
                }
            }
            catch { /* graceful fallback */ }
        }

        // Option B: Local whisper-cli binary via safe ArgumentList
        if (!string.IsNullOrWhiteSpace(opts.WhisperCliPath) && File.Exists(opts.WhisperCliPath) &&
            !string.IsNullOrWhiteSpace(opts.WhisperModelPath) && File.Exists(opts.WhisperModelPath))
        {
            try
            {
                var psi = new ProcessStartInfo(opts.WhisperCliPath)
                {
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                psi.ArgumentList.Add("-m");
                psi.ArgumentList.Add(opts.WhisperModelPath);
                psi.ArgumentList.Add("-f");
                psi.ArgumentList.Add(wavPath);
                psi.ArgumentList.Add("--no-timestamps");

                using var proc = Process.Start(psi);
                if (proc != null)
                {
                    var stdoutTask = proc.StandardOutput.ReadToEndAsync(ct);
                    var stderrTask = proc.StandardError.ReadToEndAsync(ct);
                    if (!proc.WaitForExit(30_000))
                    {
                        try { proc.Kill(entireProcessTree: true); } catch { }
                        return null;
                    }
                    string text = stdoutTask.GetAwaiter().GetResult().Trim();
                    _ = stderrTask.GetAwaiter().GetResult();
                    if (proc.ExitCode == 0 && !string.IsNullOrWhiteSpace(text)) return text;
                }
            }
            catch (OperationCanceledException) { throw; }
            catch { /* graceful fallback */ }
        }

        return null;
    }

    private static List<string> EnumerateWavSafe(string root)
    {
        List<string> results = new();
        Stack<string> stack = new();
        stack.Push(root);
        while (stack.Count > 0)
        {
            string dir = stack.Pop();
            try
            {
                bool hasFfmpeg = !string.IsNullOrWhiteSpace(NativeWavCodec.FindFfmpegPath());
                foreach (string file in Directory.EnumerateFiles(dir))
                {
                    if (file.EndsWith(".wav", StringComparison.OrdinalIgnoreCase) ||
                        (hasFfmpeg && NativeWavCodec.IsSupportedAudioExtension(file)))
                        results.Add(file);
                }

                foreach (string sub in Directory.EnumerateDirectories(dir))
                {
                    string name = Path.GetFileName(sub);
                    if (name.StartsWith(".Trash-", StringComparison.OrdinalIgnoreCase) || SkipDirectories.Contains(name))
                        continue;
                    stack.Push(sub);
                }
            }
            catch
            {
                // Skip unreadable / permission-restricted network folders cleanly
            }
        }
        results.Sort(StringComparer.OrdinalIgnoreCase);
        return results;
    }

    private static readonly Regex GenericRecorderStemRegex = new(
        @"^(?:rec|recording|clip|audio|voice|memo|take|track|sample|utt|seg|file|img|vid|m4a|wav)[_\-\s]*\d+(?:[_\-\s]*\d+)*$",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private static bool IsNonLinguisticFilename(string stem)
    {
        if (string.IsNullOrWhiteSpace(stem)) return true;
        bool hasLetter = false;
        foreach (char c in stem)
        {
            if (char.IsLetter(c)) { hasLetter = true; break; }
        }
        // Pure timestamps / dates / numeric IDs (e.g. 2026_12_13_20_36_53) are never real spoken transcripts
        if (!hasLetter) return true;
        return GenericRecorderStemRegex.IsMatch(stem.Trim());
    }

    private static (string Transcript, string Source) LoadTranscriptOrFilename(string wavPath)
    {
        string dir = Path.GetDirectoryName(wavPath) ?? ".";
        string stem = Path.GetFileNameWithoutExtension(wavPath);
        foreach (string ext in new[] { ".txt", ".lab", ".normalized.txt" })
        {
            string candidate = Path.Combine(dir, stem + ext);
            if (File.Exists(candidate))
            {
                string txt = File.ReadAllText(candidate).Trim();
                if (!string.IsNullOrWhiteSpace(txt)) return (txt, "sidecar");
            }
        }
        if (IsNonLinguisticFilename(stem))
            return ("", "needs_review");
        return (stem.Replace('_', ' ').Replace('-', ' ').Trim(), "filename");
    }

    private static string SanitizeStem(string s)
    {
        Span<char> buf = stackalloc char[Math.Min(s.Length, 80)];
        int w = 0;
        foreach (char c in s)
        {
            if (w >= buf.Length) break;
            buf[w++] = char.IsLetterOrDigit(c) || c is '_' or '-' ? c : '_';
        }
        return w == 0 ? "utt" : new string(buf[..w]);
    }

    private static void WriteUstarTarShard(string baseDir, IReadOnlyList<DatasetManifestEntry> entries, string tarPath)
    {
        using var fs = new FileStream(tarPath, FileMode.Create, FileAccess.Write, FileShare.None);
        byte[] zeroBlock = new byte[512];

        foreach (var entry in entries)
        {
            string fullWav = Path.Combine(baseDir, entry.AudioRelativePath.Replace('/', Path.DirectorySeparatorChar));
            byte[] wavBytes = File.ReadAllBytes(fullWav);
            WriteTarEntry(fs, entry.AudioRelativePath, wavBytes);

            byte[] metaBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(entry) + "\n");
            WriteTarEntry(fs, $"wavs/{entry.UtteranceId}.json", metaBytes);
        }

        // Standard POSIX ustar double EOF zero blocks
        fs.Write(zeroBlock);
        fs.Write(zeroBlock);
    }

    public static List<DatasetManifestEntry> LoadManifestEntries(string datasetDir)
    {
        if (string.IsNullOrWhiteSpace(datasetDir))
            throw new ArgumentException("Dataset directory is required.", nameof(datasetDir));

        string fullDir = Path.GetFullPath(datasetDir);
        string manifestPath = Path.Combine(fullDir, "manifest.jsonl");
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException("manifest.jsonl not found in dataset directory.", manifestPath);

        var list = new List<DatasetManifestEntry>();
        foreach (string line in File.ReadLines(manifestPath))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            var entry = JsonSerializer.Deserialize<DatasetManifestEntry>(line);
            if (entry != null) list.Add(entry);
        }
        return list;
    }

    public static string? ResolveSafeClipPath(string datasetDir, string utteranceId)
    {
        if (string.IsNullOrWhiteSpace(datasetDir) || string.IsNullOrWhiteSpace(utteranceId))
            return null;

        string fullDir = Path.GetFullPath(datasetDir);
        string dirPrefix = fullDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
        var entries = LoadManifestEntries(fullDir);
        var match = entries.FirstOrDefault(e => string.Equals(e.UtteranceId, utteranceId, StringComparison.Ordinal));
        if (match == null || string.IsNullOrWhiteSpace(match.AudioRelativePath))
            return null;

        string candidate = Path.GetFullPath(Path.Combine(fullDir, match.AudioRelativePath.Replace('/', Path.DirectorySeparatorChar)));
        if (!candidate.StartsWith(dirPrefix, StringComparison.OrdinalIgnoreCase) || !candidate.EndsWith(".wav", StringComparison.OrdinalIgnoreCase))
            return null;
        return File.Exists(candidate) ? candidate : null;
    }

    public static DatasetManifestEntry UpdateManifestEntry(
        string datasetDir,
        string utteranceId,
        string newTranscript,
        string? newSpeakerId = null)
    {
        string fullDir = Path.GetFullPath(datasetDir);
        lock (GetManifestLock(fullDir))
        {
            var entries = LoadManifestEntries(fullDir);
            int idx = entries.FindIndex(e => string.Equals(e.UtteranceId, utteranceId, StringComparison.Ordinal));
            if (idx < 0)
                throw new KeyNotFoundException($"Utterance '{utteranceId}' not found in manifest.jsonl.");

            var cur = entries[idx];
            string cleanTranscript = (newTranscript ?? "").Trim();
            string cleanSpeaker = !string.IsNullOrWhiteSpace(newSpeakerId)
                ? SanitizeStem(newSpeakerId.Trim())
                : cur.SpeakerId;

            var (phonemes, tokenIds) = string.IsNullOrWhiteSpace(cleanTranscript)
                ? ("<bos> <unk> <eos>", new[] { 1, 3, 2 })
                : CleanRoomG2p.Encode(cleanTranscript);

            string source = string.IsNullOrWhiteSpace(cleanTranscript) ? "needs_review" : "verified";
            var updated = cur with
            {
                Transcript = cleanTranscript,
                Phonemes = phonemes,
                TokenIds = tokenIds,
                SpeakerId = cleanSpeaker,
                TranscriptSource = source
            };

            entries[idx] = updated;
            WriteManifestAtomic(fullDir, entries);
            return updated;
        }
    }

    public static bool DeleteManifestEntry(string datasetDir, string utteranceId, bool deleteAudioFile = true)
    {
        string fullDir = Path.GetFullPath(datasetDir);
        string dirPrefix = fullDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
        lock (GetManifestLock(fullDir))
        {
            var entries = LoadManifestEntries(fullDir);
            int idx = entries.FindIndex(e => string.Equals(e.UtteranceId, utteranceId, StringComparison.Ordinal));
            if (idx < 0) return false;

            var removed = entries[idx];
            entries.RemoveAt(idx);
            WriteManifestAtomic(fullDir, entries);

            if (deleteAudioFile && !string.IsNullOrWhiteSpace(removed.AudioRelativePath))
            {
                try
                {
                    string wavPath = Path.GetFullPath(Path.Combine(fullDir, removed.AudioRelativePath.Replace('/', Path.DirectorySeparatorChar)));
                    if (wavPath.StartsWith(dirPrefix, StringComparison.OrdinalIgnoreCase) && wavPath.EndsWith(".wav", StringComparison.OrdinalIgnoreCase) && File.Exists(wavPath))
                        File.Delete(wavPath);
                }
                catch { }
            }
            return true;
        }
    }

    public static DatasetRepackReport RepackDatasetTar(string datasetDir, Action<string>? log = null)
    {
        string fullDir = Path.GetFullPath(datasetDir);
        lock (GetManifestLock(fullDir))
        {
            var entries = LoadManifestEntries(fullDir);
            var valid = new List<DatasetManifestEntry>(entries.Count);
            foreach (var e in entries)
            {
                string fullWav = Path.Combine(fullDir, e.AudioRelativePath.Replace('/', Path.DirectorySeparatorChar));
                if (File.Exists(fullWav))
                    valid.Add(e);
            }

            if (valid.Count != entries.Count)
                WriteManifestAtomic(fullDir, valid);

            File.WriteAllText(Path.Combine(fullDir, "vocab.json"), CleanRoomG2p.ExportVocabJson(), Encoding.UTF8);

            string tarPath = Path.Combine(fullDir, "dataset-000000.tar");
            string tmpTar = $"{tarPath}.tmp.{Guid.NewGuid():N}";
            try
            {
                WriteUstarTarShard(fullDir, valid, tmpTar);
                File.Move(tmpTar, tarPath, overwrite: true);
            }
            catch
            {
                try { if (File.Exists(tmpTar)) File.Delete(tmpTar); } catch { }
                throw;
            }

            int needsReview = valid.Count(e => string.Equals(e.TranscriptSource, "needs_review", StringComparison.OrdinalIgnoreCase));
            int verified = valid.Count - needsReview;
            double totalMin = valid.Sum(e => e.DurationSeconds) / 60.0;
            long tarBytes = new FileInfo(tarPath).Length;
            log?.Invoke($"Repacked {valid.Count} clip(s) ({verified} transcribed, {needsReview} needs_review, {totalMin:F2} min) -> {tarPath} ({tarBytes / 1024.0:F1} KB)");

            return new DatasetRepackReport(fullDir, valid.Count, verified, needsReview, totalMin, tarPath, tarBytes);
        }
    }

    private static void WriteManifestAtomic(string datasetDir, IReadOnlyList<DatasetManifestEntry> entries)
    {
        string manifestPath = Path.Combine(datasetDir, "manifest.jsonl");
        string tmpPath = $"{manifestPath}.tmp.{Guid.NewGuid():N}";
        try
        {
            using (var sw = new StreamWriter(tmpPath, false, Encoding.UTF8))
            {
                foreach (var e in entries)
                    sw.WriteLine(JsonSerializer.Serialize(e));
            }
            File.Move(tmpPath, manifestPath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
            throw;
        }
    }

    private static void WriteTarEntry(Stream dst, string name, byte[] payload)
    {
        byte[] header = new byte[512];
        byte[] nameBytes = Encoding.UTF8.GetBytes(name);
        Array.Copy(nameBytes, 0, header, 0, Math.Min(nameBytes.Length, 100));

        Encoding.ASCII.GetBytes("0000644\0").CopyTo(header, 100);
        Encoding.ASCII.GetBytes("0000000\0").CopyTo(header, 108);
        Encoding.ASCII.GetBytes("0000000\0").CopyTo(header, 116);
        Encoding.ASCII.GetBytes(Convert.ToString(payload.Length, 8).PadLeft(11, '0') + "\0").CopyTo(header, 124);
        Encoding.ASCII.GetBytes("00000000000\0").CopyTo(header, 136);
        for (int i = 148; i < 156; i++) header[i] = (byte)' ';
        header[156] = (byte)'0';
        Encoding.ASCII.GetBytes("ustar\0").CopyTo(header, 257);
        Encoding.ASCII.GetBytes("00").CopyTo(header, 263);

        uint sum = 0;
        for (int i = 0; i < 512; i++) sum += header[i];
        Encoding.ASCII.GetBytes(Convert.ToString(sum, 8).PadLeft(6, '0') + "\0 ").CopyTo(header, 148);

        dst.Write(header);
        dst.Write(payload);
        int rem = payload.Length % 512;
        if (rem != 0)
        {
            Span<byte> pad = stackalloc byte[512 - rem];
            pad.Clear();
            dst.Write(pad);
        }
    }
}
