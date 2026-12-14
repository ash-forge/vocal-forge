// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace VocalForge.Core;

public sealed record NeuralVoicePackStatus(
    bool Installed,
    bool Loaded,
    string NeuralDir,
    string ModelPath,
    string VoicesPath,
    string RuntimeLibPath,
    string RuntimeVersion,
    IReadOnlyList<string> Voices);

/// <summary>
/// Zero-NuGet, zero-Python Studio-Quality Neural TTS Engine powered by Apache-2.0 Kokoro-82M (ONNX)
/// running natively on CPU via NativeOnnxRuntime. Supports 54 studio human voices, real-time convex
/// voice blending ("0.6*af_heart+0.4*af_bella"), custom saved voice blends, and pure C# ARPAbet->IPA
/// phonemization (zero espeak-ng dependency).
/// </summary>
public static class NeuralKokoroEngine
{
    public const string DefaultModelUrl = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx";
    public const string DefaultVoicesUrl = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin";
    public const string OrtWinX64Url = "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-win-x64-1.20.1.zip";
    public const string OrtLinuxX64Url = "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-1.20.1.tgz";

    private static readonly object Sync = new();
    private static readonly object PresetSync = new();
    private static readonly HttpClient DownloadHttp = new() { Timeout = TimeSpan.FromMinutes(10) };
    private static readonly JsonSerializerOptions PresetJsonOpts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping
    };
    private static NativeOnnxRuntime? _runtime;
    private static Dictionary<string, float[][]>? _voices; // voiceName -> [rows][256]
    private static Dictionary<string, CustomVoicePreset>? _customPresets;
    private static DateTime _customPresetsMtimeUtc = DateTime.MinValue;

    private static readonly CustomVoicePreset[] SeededCompanionPresets =
    [
        new("ash", "0.65*af_heart+0.35*af_bella", 1.0f, 0f, 0f, "Warm expressive Haven companion"),
        new("daniel", "0.50*am_fenrir+0.35*am_eric+0.15*am_michael", 1.0f, 0f, 0f, "Warm American baritenor (matched from A2-A4 vocals)"),
        new("ava", "0.55*af_nova+0.45*af_sky", 1.02f, 0f, 0f, "Bright crisp assistant companion"),
        new("haven", "0.50*af_bella+0.50*af_aoede", 0.98f, 0f, 0f, "Calm velvety narrator voice")
    ];

    // Friendly Haven/Forge & OpenAI-compatible voice aliases -> Kokoro voice names / blends
    private static readonly Dictionary<string, string> VoiceAliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["default"] = "af_heart",
        ["ash"] = "0.65*af_heart+0.35*af_bella",
        ["daniel"] = "0.50*am_fenrir+0.35*am_eric+0.15*am_michael",
        ["ava"] = "0.55*af_nova+0.45*af_sky",
        ["haven"] = "0.50*af_bella+0.50*af_aoede",
        ["alloy"] = "af_alloy",
        ["echo"] = "am_echo",
        ["fable"] = "bf_emma",
        ["onyx"] = "am_onyx",
        ["nova"] = "af_nova",
        ["shimmer"] = "af_sky"
    };

    // Exact Kokoro-82M v1.0 vocabulary token IDs from hexgrad/Kokoro-82M/config.json
    private static readonly Dictionary<char, long> KokoroVocab = new()
    {
        [';'] = 1, [':'] = 2, [','] = 3, ['.'] = 4, ['!'] = 5, ['?'] = 6,
        ['—'] = 9, ['…'] = 10, ['"'] = 11, ['('] = 12, [')'] = 13, ['“'] = 14, ['”'] = 15,
        [' '] = 16, ['\u0303'] = 17, ['ʣ'] = 18, ['ʥ'] = 19, ['ʦ'] = 20, ['ʨ'] = 21,
        ['ᵝ'] = 22, ['\uAB67'] = 23,
        ['A'] = 24, ['I'] = 25, ['O'] = 31, ['Q'] = 33, ['S'] = 35, ['T'] = 36, ['W'] = 39, ['Y'] = 41, ['ᵊ'] = 42,
        ['a'] = 43, ['b'] = 44, ['c'] = 45, ['d'] = 46, ['e'] = 47, ['f'] = 48, ['h'] = 50,
        ['i'] = 51, ['j'] = 52, ['k'] = 53, ['l'] = 54, ['m'] = 55, ['n'] = 56, ['o'] = 57,
        ['p'] = 58, ['q'] = 59, ['r'] = 60, ['s'] = 61, ['t'] = 62, ['u'] = 63, ['v'] = 64,
        ['w'] = 65, ['x'] = 66, ['y'] = 67, ['z'] = 68,
        ['ɑ'] = 69, ['ɐ'] = 70, ['ɒ'] = 71, ['æ'] = 72, ['β'] = 75, ['ɔ'] = 76,
        ['ɕ'] = 77, ['ç'] = 78, ['ɖ'] = 80, ['ð'] = 81, ['ʤ'] = 82, ['ə'] = 83,
        ['ɚ'] = 85, ['ɛ'] = 86, ['ɜ'] = 87, ['ɟ'] = 90, ['ɡ'] = 92, ['ɥ'] = 99,
        ['ɨ'] = 101, ['ɪ'] = 102, ['ʝ'] = 103, ['ɯ'] = 110, ['ɰ'] = 111, ['ŋ'] = 112,
        ['ɳ'] = 113, ['ɲ'] = 114, ['ɴ'] = 115, ['ø'] = 116, ['ɸ'] = 118, ['θ'] = 119,
        ['œ'] = 120, ['ɹ'] = 123, ['ɾ'] = 125, ['ɻ'] = 126, ['ʁ'] = 128, ['ɽ'] = 129,
        ['ʂ'] = 130, ['ʃ'] = 131, ['ʈ'] = 132, ['ʧ'] = 133, ['ʊ'] = 135, ['ʋ'] = 136,
        ['ʌ'] = 138, ['ɣ'] = 139, ['ɤ'] = 140, ['χ'] = 142, ['ʎ'] = 143, ['ʒ'] = 147,
        ['ʔ'] = 148, ['ˈ'] = 156, ['ˌ'] = 157, ['ː'] = 158, ['ʰ'] = 162, ['ʲ'] = 164,
        ['↓'] = 169, ['→'] = 171, ['↗'] = 172, ['↘'] = 173, ['ᵻ'] = 177
    };

    // High-accuracy American English ARPAbet -> Kokoro Misaki IPA mapping
    // Note: Kokoro v1.0 uses single-char Misaki diphthongs: A=/eɪ/, I=/aɪ/, O=/oʊ/, W=/aʊ/, Y=/ɔɪ/
    private static readonly Dictionary<string, string> ArpaToKokoroIpa = new(StringComparer.OrdinalIgnoreCase)
    {
        ["AA"] = "ɑ",  ["AE"] = "æ",  ["AH"] = "ə",  ["AO"] = "ɔ",
        ["AW"] = "W",  ["AY"] = "I",  ["EH"] = "ɛ",  ["ER"] = "ɚ",
        ["EY"] = "A",  ["IH"] = "ɪ",  ["IY"] = "i",  ["OW"] = "O",
        ["OY"] = "Y",  ["UH"] = "ʊ",  ["UW"] = "u",
        ["B"]  = "b",  ["CH"] = "ʧ",  ["D"]  = "d",  ["DH"] = "ð",
        ["F"]  = "f",  ["G"]  = "ɡ",  ["HH"] = "h",  ["JH"] = "ʤ",
        ["K"]  = "k",  ["L"]  = "l",  ["M"]  = "m",  ["N"]  = "n",
        ["NG"] = "ŋ",  ["P"]  = "p",  ["R"]  = "ɹ",  ["S"]  = "s",
        ["SH"] = "ʃ",  ["T"]  = "t",  ["TH"] = "θ",  ["V"]  = "v",
        ["W"]  = "w",  ["Y"]  = "j",  ["Z"]  = "z",  ["ZH"] = "ʒ",
        [","]  = ",",  ["."]  = ".",  ["!"]  = "!",  ["?"]  = "?"
    };

    private static readonly HashSet<string> VowelPhones = new(StringComparer.OrdinalIgnoreCase)
    {
        "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"
    };

    private static readonly HashSet<string> UnstressedFunctionWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "by", "for", "with", "is", "are", "was", "were", "be", "it", "as", "from", "that"
    };

    public static string GetNeuralDirectory()
    {
        string baseDir = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (string.IsNullOrWhiteSpace(baseDir))
            baseDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local", "share");
        return Path.Combine(baseDir, "VocalForge", "neural");
    }

    public static string GetRuntimeLibPath() =>
        Path.Combine(GetNeuralDirectory(), RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "onnxruntime.dll" : "libonnxruntime.so");

    public static string GetModelPath()
    {
        string dir = GetNeuralDirectory();
        string int8 = Path.Combine(dir, "kokoro-v1.0.int8.onnx");
        if (File.Exists(int8)) return int8;
        string fp32 = Path.Combine(dir, "kokoro-v1.0.onnx");
        return File.Exists(fp32) ? fp32 : int8;
    }

    public static string GetVoicesPath() => Path.Combine(GetNeuralDirectory(), "voices-v1.0.bin");

    public static string GetCustomPresetsPath() => Path.Combine(GetNeuralDirectory(), "custom_voices.json");

    public static string GetVoiceFingerprintsPath() => Path.Combine(GetNeuralDirectory(), "voice_fingerprints.json");

    private sealed record VoiceAcousticFingerprint(
        string Voice,
        float MedianF0Hz,
        float CentroidHz,
        float[] NormMel80);

    private static readonly object FingerprintSync = new();
    private static List<VoiceAcousticFingerprint>? _fingerprints;

    /// <summary>
    /// Acoustically matches any reference audio clip (.wav, .m4a, .mp3, etc.) against Kokoro-82M's
    /// English studio voices using formant-preserving 80-bin normalized log-mel envelope cosine similarity,
    /// spectral centroid, and pitch-register alignment (singing-aware so high belts don't confuse register).
    /// Returns ranked matches + a recommended convex multi-voice blend recipe.
    /// </summary>
    public static VoiceMatchResult MatchReferenceVoice(
        WavAudioData referenceAudio,
        string? referenceName = null,
        string genderFilter = "auto")
    {
        EnsureLoaded();
        var fingerprints = EnsureVoiceFingerprintsLoaded();

        float[] mono24 = referenceAudio.SampleRate == 24000
            ? referenceAudio.MonoSamples
            : NativeWavCodec.ResampleSinc(referenceAudio.MonoSamples, referenceAudio.SampleRate, 24000);

        VocalRangeProfile? range = VocalDspProfiler.AnalyzeVocalRange(new WavAudioData(24000, 1, 16, 1, mono24));
        float[] activeSlice = ExtractActiveVocalWindow(mono24, 24000, maxSeconds: 22.0);
        var (refF0Raw, refCentroid, refNormMel) = ExtractAcousticFingerprint(activeSlice, 24000);

        // If the reference is singing across a wide span (>0.85 octaves), anchor speaking-register pitch near
        // the lower tessitura (P5 * 1.12) rather than high belt peaks so baritenors match male voices cleanly.
        float refRegisterF0 = refF0Raw;
        if (range != null && range.SustainedFrames >= 12)
        {
            refRegisterF0 = range.SpanOctaves > 0.85f
                ? MathF.Min(range.MedianHz, range.TessituraLowHz * 1.15f)
                : range.MedianHz;
        }
        if (refRegisterF0 <= 50f) refRegisterF0 = 150f;

        string gf = (genderFilter ?? "auto").Trim().ToLowerInvariant();
        var pool = fingerprints.Where(fp =>
        {
            // Exclude novelty character voices (e.g. am_santa) from acoustic speaker matching
            if (fp.Voice.Equals("am_santa", StringComparison.OrdinalIgnoreCase)) return false;
            if (gf == "male_us") return fp.Voice.StartsWith("am_", StringComparison.OrdinalIgnoreCase);
            if (gf == "female_us") return fp.Voice.StartsWith("af_", StringComparison.OrdinalIgnoreCase);
            if (gf == "male") return fp.Voice.StartsWith("am_", StringComparison.OrdinalIgnoreCase) || fp.Voice.StartsWith("bm_", StringComparison.OrdinalIgnoreCase);
            if (gf == "female") return fp.Voice.StartsWith("af_", StringComparison.OrdinalIgnoreCase) || fp.Voice.StartsWith("bf_", StringComparison.OrdinalIgnoreCase);
            return true;
        }).ToList();
        if (pool.Count == 0) pool = fingerprints;

        var scored = new List<(VoiceAcousticFingerprint Fp, float Score)>(pool.Count);
        foreach (var fp in pool)
        {
            float melCos = CosineSim(refNormMel, fp.NormMel80); // [-1..1], typically [0.4..0.99]
            float melScore = Math.Clamp((melCos + 1f) * 0.5f, 0f, 1f);

            float semiDiff = fp.MedianF0Hz > 40f
                ? MathF.Abs(12f * MathF.Log2(fp.MedianF0Hz / refRegisterF0))
                : 12f;
            float pitchScore = MathF.Exp(-(semiDiff * semiDiff) / (2f * 5.5f * 5.5f));

            float centRatio = fp.CentroidHz > 100f && refCentroid > 100f
                ? MathF.Abs(MathF.Log2(fp.CentroidHz / refCentroid))
                : 0.5f;
            float centScore = MathF.Exp(-(centRatio * centRatio) / (2f * 0.45f * 0.45f));

            float total = 0.52f * melScore + 0.34f * pitchScore + 0.14f * centScore;
            scored.Add((fp, total));
        }

        scored.Sort((a, b) => b.Score.CompareTo(a.Score));
        var top = scored.Take(6).ToList();

        // Build clean 3-voice convex blend from top 3 matches using sharpened temperature weights
        var blendSet = top.Take(3).ToList();
        float maxS = blendSet[0].Score;
        float[] rawW = blendSet.Select(x => MathF.Exp((x.Score - maxS) * 14f)).ToArray();
        float sumW = MathF.Max(1e-5f, rawW.Sum());
        // Quantize weights cleanly to 0.05 increments summing to 1.00
        int[] pcts = rawW.Select(w => Math.Max(5, (int)Math.Round(w / sumW * 20.0) * 5)).ToArray();
        int diff = 100 - pcts.Sum();
        pcts[0] = Math.Clamp(pcts[0] + diff, 5, 100);

        string recipe = string.Join("+", blendSet.Select((x, idx) =>
            $"{(pcts[idx] / 100.0).ToString("F2", System.Globalization.CultureInfo.InvariantCulture)}*{x.Fp.Voice}"));

        // Compute blended baseline F0 & gentle optional pitch suggestion (keep 0 when already close!)
        float blendF0 = 0f;
        for (int i = 0; i < blendSet.Count; i++) blendF0 += blendSet[i].Fp.MedianF0Hz * (pcts[i] / 100f);
        float pitchDelta = blendF0 > 40f ? 12f * MathF.Log2(refRegisterF0 / blendF0) : 0f;
        float recPitch = MathF.Abs(pitchDelta) <= 2.2f ? 0f : MathF.Round(Math.Clamp(pitchDelta * 0.4f, -3f, 3f));

        return new VoiceMatchResult(
            ReferenceName: string.IsNullOrWhiteSpace(referenceName) ? "reference" : Path.GetFileName(referenceName),
            ReferenceF0Hz: MathF.Round(refRegisterF0, 1),
            ReferenceCentroidHz: MathF.Round(refCentroid, 0),
            VocalRange: range,
            RecommendedRecipe: recipe,
            RecommendedPitchSemitones: recPitch,
            RecommendedFormantSemitones: 0f,
            TopMatches: top.Select(x => new VoiceMatchCandidate(
                x.Fp.Voice,
                MathF.Round(x.Score * 100f, 1),
                MathF.Round(x.Fp.MedianF0Hz, 1),
                MathF.Round(x.Fp.CentroidHz, 0))).ToArray());
    }

    private static List<VoiceAcousticFingerprint> EnsureVoiceFingerprintsLoaded()
    {
        lock (FingerprintSync)
        {
            if (_fingerprints is { Count: > 0 }) return _fingerprints;

            string path = GetVoiceFingerprintsPath();
            if (File.Exists(path))
            {
                try
                {
                    var loaded = JsonSerializer.Deserialize<List<VoiceAcousticFingerprint>>(File.ReadAllText(path, Encoding.UTF8), PresetJsonOpts);
                    if (loaded is { Count: >= 10 })
                    {
                        _fingerprints = loaded;
                        return loaded;
                    }
                }
                catch { }
            }

            // One-time calibration over English Kokoro studio voices (~28 voices, ~12s once, cached permanently on disk)
            var (_, tokens) = EncodeTextToKokoroTokens("Warm clear golden voice.");
            int styleRow = Math.Clamp(tokens.Length - 2, 0, 509);
            var englishVoices = _voices!.Keys
                .Where(v => v.StartsWith("af_", StringComparison.OrdinalIgnoreCase) ||
                            v.StartsWith("am_", StringComparison.OrdinalIgnoreCase) ||
                            v.StartsWith("bf_", StringComparison.OrdinalIgnoreCase) ||
                            v.StartsWith("bm_", StringComparison.OrdinalIgnoreCase))
                .OrderBy(v => v, StringComparer.OrdinalIgnoreCase)
                .ToList();

            var list = new List<VoiceAcousticFingerprint>(englishVoices.Count);
            foreach (string v in englishVoices)
            {
                float[][] mat = _voices![v];
                float[] styleVec = mat[Math.Clamp(styleRow, 0, mat.Length - 1)];
                float[] audio = _runtime!.RunKokoro(tokens, styleVec, speed: 1.0f);
                var (f0, cent, normMel) = ExtractAcousticFingerprint(audio, 24000);
                list.Add(new VoiceAcousticFingerprint(v, f0, cent, normMel));
            }

            _fingerprints = list;
            try
            {
                string tmp = path + ".tmp";
                File.WriteAllText(tmp, JsonSerializer.Serialize(list, PresetJsonOpts), Encoding.UTF8);
                File.Move(tmp, path, overwrite: true);
            }
            catch { }

            return list;
        }
    }

    private static float[] ExtractActiveVocalWindow(float[] mono24, int sr, double maxSeconds)
    {
        int maxSamples = (int)(sr * maxSeconds);
        if (mono24.Length <= maxSamples) return mono24;

        int frameSize = sr / 20; // 50ms chunks
        int nChunks = mono24.Length / frameSize;
        var ranked = new List<(int Idx, float Rms)>(nChunks);
        for (int i = 0; i < nChunks; i++)
            ranked.Add((i, ScalarMath.Rms(mono24.AsSpan(i * frameSize, frameSize))));

        // Take the top-energy active chunks (preserving chronological order) up to maxSeconds
        int keepChunks = Math.Min(nChunks, maxSamples / frameSize);
        var chosen = ranked.OrderByDescending(c => c.Rms).Take(keepChunks).Select(c => c.Idx).OrderBy(i => i).ToArray();
        float[] outBuf = new float[chosen.Length * frameSize];
        for (int i = 0; i < chosen.Length; i++)
            Array.Copy(mono24, chosen[i] * frameSize, outBuf, i * frameSize, frameSize);
        return outBuf;
    }

    private static (float MedianF0Hz, float CentroidHz, float[] NormMel80) ExtractAcousticFingerprint(float[] mono24, int sr)
    {
        float[] normAudio = NativeWavCodec.NormalizeAudio(mono24, targetRmsDbfs: -20f);
        float[][] mel = VocalDspProfiler.ComputeLogMelSpectrogram(normAudio, sr, 1024, 256, 80);
        // Sub-sample pitch stride (hop 512 = 21ms) for 2x faster single-pass acoustic fingerprinting
        var (f0, voiced, energy) = VocalDspProfiler.ExtractFramePitchAndEnergy(normAudio, sr, 512);

        var voicedF0 = new List<float>(f0.Length / 2);
        for (int i = 0; i < f0.Length; i++)
        {
            if (energy[i] > -42f && voiced[i] > 0.25f && f0[i] > 55f)
                voicedF0.Add(f0[i]);
        }

        float[] melSum = new float[80];
        int activeFrames = 0;
        for (int i = 0; i < mel.Length; i++)
        {
            int pIdx = Math.Clamp(i / 2, 0, Math.Max(0, energy.Length - 1));
            if (energy.Length > 0 && energy[pIdx] > -42f && voiced[pIdx] > 0.20f)
            {
                for (int b = 0; b < 80; b++) melSum[b] += mel[i][b];
                activeFrames++;
            }
        }
        if (activeFrames == 0)
        {
            for (int i = 0; i < mel.Length; i++)
                for (int b = 0; b < 80; b++) melSum[b] += mel[i][b];
            activeFrames = Math.Max(1, mel.Length);
        }

        // Compute spectral centroid directly from linear mel-band energies (zero extra FFT pass)
        static double MelToHz(double m) => 700.0 * (Math.Pow(10.0, m / 2595.0) - 1.0);
        double mMin = 2595.0 * Math.Log10(1.0 + 20.0 / 700.0);
        double mMax = 2595.0 * Math.Log10(1.0 + 8000.0 / 700.0);

        float[] melMean = new float[80];
        float meanVal = 0f;
        double centNum = 0, centDen = 0;
        for (int b = 0; b < 80; b++)
        {
            float lm = melSum[b] / activeFrames;
            melMean[b] = lm;
            meanVal += lm;
            double lin = Math.Exp(lm);
            double binHz = MelToHz(mMin + (mMax - mMin) * (b + 1) / 81.0);
            centNum += binHz * lin;
            centDen += lin;
        }
        float centroidHz = centDen > 1e-9 ? (float)(centNum / centDen) : 1600f;
        meanVal /= 80f;

        float normSq = 0f;
        for (int b = 0; b < 80; b++) { melMean[b] -= meanVal; normSq += melMean[b] * melMean[b]; }
        float inv = normSq > 1e-8f ? 1f / MathF.Sqrt(normSq) : 1f;
        for (int b = 0; b < 80; b++) melMean[b] *= inv;

        float medF0 = 150f;
        if (voicedF0.Count > 0)
        {
            voicedF0.Sort();
            medF0 = voicedF0[voicedF0.Count / 2];
        }
        return (medF0, centroidHz, melMean);
    }

    private static float CosineSim(float[] a, float[] b)
    {
        if (a.Length != b.Length || a.Length == 0) return 0f;
        float dot = 0f;
        for (int i = 0; i < a.Length; i++) dot += a[i] * b[i];
        return Math.Clamp(dot, -1f, 1f);
    }

    public static bool IsInstalled =>
        File.Exists(GetRuntimeLibPath()) && File.Exists(GetModelPath()) && File.Exists(GetVoicesPath());

    public static string SanitizePresetName(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return "";
        var sb = new StringBuilder(Math.Min(raw.Length, 48));
        foreach (char c in raw.Trim().ToLowerInvariant())
        {
            if (char.IsLetterOrDigit(c) || c == '_' || c == '-')
                sb.Append(c);
            else if (char.IsWhiteSpace(c) && sb.Length > 0 && sb[^1] != '_')
                sb.Append('_');
            if (sb.Length >= 48) break;
        }
        return sb.ToString().Trim('_', '-');
    }

    public static IReadOnlyList<CustomVoicePreset> ListCustomVoicePresets()
    {
        lock (PresetSync)
        {
            var dict = LoadPresetsLocked();
            return dict.Values.OrderBy(p => p.Name, StringComparer.OrdinalIgnoreCase).ToArray();
        }
    }

    public static CustomVoicePreset? TryGetCustomVoicePreset(string? name)
    {
        if (string.IsNullOrWhiteSpace(name)) return null;
        string key = name.Trim();
        lock (PresetSync)
        {
            var dict = LoadPresetsLocked();
            return dict.TryGetValue(key, out var preset) ? preset : null;
        }
    }

    public static CustomVoicePreset SaveCustomVoicePreset(CustomVoicePreset preset)
    {
        string cleanName = SanitizePresetName(preset.Name);
        if (string.IsNullOrWhiteSpace(cleanName))
            throw new ArgumentException("Preset name must contain at least one letter or digit.");
        string cleanRecipe = (preset.Recipe ?? "").Trim();
        if (string.IsNullOrWhiteSpace(cleanRecipe))
            throw new ArgumentException("Voice recipe cannot be empty (e.g. '0.65*af_heart+0.35*af_bella').");

        var saved = new CustomVoicePreset(
            Name: cleanName,
            Recipe: cleanRecipe,
            Speed: Math.Clamp(float.IsFinite(preset.Speed) ? preset.Speed : 1.0f, 0.5f, 2.0f),
            PitchSemitones: Math.Clamp(float.IsFinite(preset.PitchSemitones) ? preset.PitchSemitones : 0f, -12f, 12f),
            FormantSemitones: Math.Clamp(float.IsFinite(preset.FormantSemitones) ? preset.FormantSemitones : 0f, -6f, 6f),
            Notes: (preset.Notes ?? "").Trim(),
            UpdatedUtc: DateTime.UtcNow);

        lock (PresetSync)
        {
            var dict = LoadPresetsLocked();
            dict[cleanName] = saved;
            SavePresetsLocked(dict);
            return saved;
        }
    }

    public static bool DeleteCustomVoicePreset(string name)
    {
        string cleanName = SanitizePresetName(name);
        if (string.IsNullOrWhiteSpace(cleanName)) return false;
        lock (PresetSync)
        {
            var dict = LoadPresetsLocked();
            if (!dict.Remove(cleanName)) return false;
            SavePresetsLocked(dict);
            return true;
        }
    }

    private static Dictionary<string, CustomVoicePreset> LoadPresetsLocked()
    {
        string path = GetCustomPresetsPath();
        if (File.Exists(path))
        {
            DateTime mtime = File.GetLastWriteTimeUtc(path);
            if (_customPresets != null && _customPresetsMtimeUtc == mtime)
                return _customPresets;

            try
            {
                string json = File.ReadAllText(path, Encoding.UTF8);
                var list = JsonSerializer.Deserialize<List<CustomVoicePreset>>(json, PresetJsonOpts);
                var dict = new Dictionary<string, CustomVoicePreset>(StringComparer.OrdinalIgnoreCase);
                if (list != null)
                {
                    foreach (var p in list)
                    {
                        string k = SanitizePresetName(p.Name);
                        if (!string.IsNullOrWhiteSpace(k) && !string.IsNullOrWhiteSpace(p.Recipe))
                            dict[k] = p with { Name = k };
                    }
                }
                _customPresets = dict;
                _customPresetsMtimeUtc = mtime;
                return dict;
            }
            catch
            {
                // Fall back to seeded presets if JSON is unreadable
            }
        }

        var seeded = new Dictionary<string, CustomVoicePreset>(StringComparer.OrdinalIgnoreCase);
        foreach (var p in SeededCompanionPresets)
            seeded[p.Name] = p with { UpdatedUtc = DateTime.UtcNow };
        _customPresets = seeded;
        try { SavePresetsLocked(seeded); } catch { }
        return seeded;
    }

    private static void SavePresetsLocked(Dictionary<string, CustomVoicePreset> dict)
    {
        string dir = GetNeuralDirectory();
        Directory.CreateDirectory(dir);
        string path = GetCustomPresetsPath();
        string tmp = path + ".tmp";
        var ordered = dict.Values.OrderBy(p => p.Name, StringComparer.OrdinalIgnoreCase).ToList();
        File.WriteAllText(tmp, JsonSerializer.Serialize(ordered, PresetJsonOpts), Encoding.UTF8);
        File.Move(tmp, path, overwrite: true);
        _customPresetsMtimeUtc = File.GetLastWriteTimeUtc(path);
    }

    public static NeuralVoicePackStatus GetStatus()
    {
        lock (Sync)
        {
            string dir = GetNeuralDirectory();
            string model = GetModelPath();
            string voices = GetVoicesPath();
            string lib = GetRuntimeLibPath();
            bool installed = File.Exists(lib) && File.Exists(model) && File.Exists(voices);
            IReadOnlyList<string> voiceList = _voices != null
                ? _voices.Keys.OrderBy(k => k).ToArray()
                : (installed ? PeekVoiceNames(voices) : Array.Empty<string>());

            return new NeuralVoicePackStatus(
                installed,
                _runtime != null,
                dir,
                model,
                voices,
                lib,
                _runtime?.RuntimeVersion ?? (installed ? "ready (lazy)" : "not installed"),
                voiceList);
        }
    }

    /// <summary>
    /// Downloads &amp; caches the official ONNX Runtime native shared library + Apache-2.0 Kokoro-82M int8
    /// neural TTS model + 54 voice style vectors under LocalAppData\VocalForge\neural (zero NuGet, zero Python).
    /// </summary>
    public static async Task<NeuralVoicePackStatus> EnsureInstalledAsync(
        Action<string>? onProgress = null,
        CancellationToken ct = default)
    {
        string dir = GetNeuralDirectory();
        Directory.CreateDirectory(dir);

        string libPath = GetRuntimeLibPath();
        if (!File.Exists(libPath))
        {
            if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
                throw new PlatformNotSupportedException("Place libonnxruntime.so into " + dir + " on Linux/macOS.");

            onProgress?.Invoke("Downloading official ONNX Runtime v1.20.1 native library (win-x64)...");
            string tmpZip = Path.Combine(dir, "ort.zip.tmp");
            await DownloadFileAsync(OrtWinX64Url, tmpZip, ct).ConfigureAwait(false);
            try
            {
                using var zip = ZipFile.OpenRead(tmpZip);
                var dllEntry = zip.Entries.FirstOrDefault(e => e.FullName.EndsWith("/lib/onnxruntime.dll", StringComparison.OrdinalIgnoreCase))
                    ?? throw new InvalidDataException("onnxruntime.dll not found inside official release zip.");
                dllEntry.ExtractToFile(libPath, overwrite: true);
            }
            finally
            {
                try { File.Delete(tmpZip); } catch { }
            }
            onProgress?.Invoke($"Extracted onnxruntime.dll ({new FileInfo(libPath).Length / (1024 * 1024.0):F1} MB).");
        }

        string modelPath = GetModelPath();
        if (!File.Exists(modelPath))
        {
            onProgress?.Invoke("Downloading Kokoro-82M v1.0 INT8 neural model (~88 MB, Apache-2.0)...");
            await DownloadFileAsync(DefaultModelUrl, modelPath, ct).ConfigureAwait(false);
            onProgress?.Invoke($"Downloaded {Path.GetFileName(modelPath)} ({new FileInfo(modelPath).Length / (1024 * 1024.0):F1} MB).");
        }

        string voicesPath = GetVoicesPath();
        if (!File.Exists(voicesPath))
        {
            onProgress?.Invoke("Downloading Kokoro-82M 54-speaker voice style pack (~27 MB)...");
            await DownloadFileAsync(DefaultVoicesUrl, voicesPath, ct).ConfigureAwait(false);
            onProgress?.Invoke($"Downloaded {Path.GetFileName(voicesPath)} ({new FileInfo(voicesPath).Length / (1024 * 1024.0):F1} MB).");
        }

        EnsureLoaded();
        onProgress?.Invoke("Studio Neural TTS engine (Kokoro-82M ONNX) ready!");
        return GetStatus();
    }

    private static async Task DownloadFileAsync(string url, string dstPath, CancellationToken ct)
    {
        string tmp = dstPath + ".dl";
        using var resp = await DownloadHttp.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();
        await using (var src = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false))
        await using (var dst = File.Create(tmp))
        {
            await src.CopyToAsync(dst, ct).ConfigureAwait(false);
        }
        File.Move(tmp, dstPath, overwrite: true);
    }

    private static void EnsureLoaded()
    {
        lock (Sync)
        {
            if (_runtime != null && _voices != null) return;
            if (!IsInstalled)
                throw new InvalidOperationException("Studio Neural Voice Pack (Kokoro-82M) is not installed yet. Click 'Install Neural Voice Pack' or run 'vocal-forge install-neural'.");

            _voices ??= LoadVoicesNpz(GetVoicesPath());
            _runtime ??= new NativeOnnxRuntime(GetRuntimeLibPath(), GetModelPath());
        }
    }

    /// <summary>
    /// Converts English text to Kokoro-82M v1.0 Misaki IPA string &amp; token IDs cleanly in pure C#
    /// (zero espeak-ng dependency) with lexical stress marks on content words.
    /// </summary>
    public static (string Ipa, long[] TokenIds) EncodeTextToKokoroTokens(string text)
    {
        string normalized = CleanRoomG2p.NormalizeText(text);
        var ipaBuilder = new StringBuilder(normalized.Length * 2);
        int i = 0;

        while (i < normalized.Length)
        {
            char c = normalized[i];
            if (char.IsWhiteSpace(c))
            {
                if (ipaBuilder.Length > 0 && ipaBuilder[^1] != ' ')
                    ipaBuilder.Append(' ');
                i++;
                continue;
            }
            if (c is ',' or '.' or '!' or '?' or ';' or ':')
            {
                if (ipaBuilder.Length > 0 && ipaBuilder[^1] == ' ')
                    ipaBuilder.Length--;
                ipaBuilder.Append(c);
                ipaBuilder.Append(' ');
                i++;
                continue;
            }
            if (char.IsLetter(c) || c == '\'')
            {
                int start = i;
                while (i < normalized.Length && (char.IsLetter(normalized[i]) || normalized[i] == '\''))
                    i++;
                string word = normalized[start..i].Trim('\'');
                if (word.Length == 0) continue;

                var (_, ids) = CleanRoomG2p.Encode(word);
                var phones = new List<string>(ids.Length);
                foreach (int id in ids)
                {
                    string sym = id >= 0 && id < CleanRoomG2p.Inventory.Length ? CleanRoomG2p.Inventory[id] : "";
                    if (sym is "<pad>" or "<bos>" or "<eos>" or "<sp>" or "") continue;
                    phones.Add(sym);
                }

                bool stressWord = !UnstressedFunctionWords.Contains(word) && phones.Count > 1;
                bool placedStress = false;

                for (int p = 0; p < phones.Count; p++)
                {
                    string ph = phones[p];
                    if (!ArpaToKokoroIpa.TryGetValue(ph, out string? ipa))
                        continue;

                    // In American English, stressed AH is /ʌ/ while unstressed is schwa /ə/
                    if (ph == "AH" && stressWord && !placedStress)
                        ipa = "ʌ";

                    if (stressWord && !placedStress && VowelPhones.Contains(ph))
                    {
                        ipaBuilder.Append('ˈ');
                        placedStress = true;
                    }
                    ipaBuilder.Append(ipa);
                }
                ipaBuilder.Append(' ');
                continue;
            }
            i++;
        }

        string ipaStr = ipaBuilder.ToString().Trim();
        var tokens = new List<long>(ipaStr.Length + 2) { 0 }; // BOS = 0
        foreach (char ch in ipaStr)
        {
            if (KokoroVocab.TryGetValue(ch, out long tid))
                tokens.Add(tid);
        }
        if (tokens.Count > 509)
            tokens.RemoveRange(509, tokens.Count - 509);
        tokens.Add(0); // EOS = 0
        return (ipaStr, tokens.ToArray());
    }

    /// <summary>
    /// Synthesizes studio-quality human 24 kHz speech using Kokoro-82M ONNX natively on CPU.
    /// Supports aliases ("ash", "daniel", "default"), all 54 Kokoro voices ("af_heart", "am_michael", ...),
    /// and convex blends ("0.6*af_heart+0.4*af_bella"). Long passages are chunked cleanly on sentences.
    /// </summary>
    public static (float[] Audio, float[][] LogMel, float[] F0Hz, string Ipa) Synthesize(
        string text,
        VocalSynthOptions? opts = null)
    {
        EnsureLoaded();
        opts ??= new VocalSynthOptions();

        string voiceSpec = string.IsNullOrWhiteSpace(opts.SpeakerId) ? "default" : opts.SpeakerId.Trim();
        float effectiveSpeed = opts.Speed;
        float effectivePitch = opts.PitchShiftSemitones;
        float effectiveFormant = opts.FormantShiftSemitones;

        var customPreset = TryGetCustomVoicePreset(voiceSpec);
        if (customPreset != null)
        {
            voiceSpec = customPreset.Recipe;
            if (MathF.Abs(effectiveSpeed - 1.0f) < 0.005f && MathF.Abs(customPreset.Speed - 1.0f) >= 0.005f)
                effectiveSpeed = customPreset.Speed;
            if (MathF.Abs(effectivePitch) < 0.01f && MathF.Abs(customPreset.PitchSemitones) >= 0.01f)
                effectivePitch = customPreset.PitchSemitones;
            if (MathF.Abs(effectiveFormant) < 0.01f && MathF.Abs(customPreset.FormantSemitones) >= 0.01f)
                effectiveFormant = customPreset.FormantSemitones;
        }
        else if (VoiceAliases.TryGetValue(voiceSpec, out string? mapped))
        {
            voiceSpec = mapped;
        }

        // Split long texts cleanly on sentence boundaries while keeping short utterances single-pass
        var sentences = SplitSentences(text, maxChars: 240);
        var chunks = new List<float[]>(sentences.Count);
        var allIpa = new List<string>(sentences.Count);
        int silenceGap = (int)(24000 * 0.14);

        foreach (string sent in sentences)
        {
            var (ipa, tokens) = EncodeTextToKokoroTokens(sent);
            if (tokens.Length <= 2) continue;
            allIpa.Add(ipa);

            int styleRow = Math.Clamp(tokens.Length - 2, 0, 509);
            float[] styleVec = ResolveStyleVector(voiceSpec, styleRow);
            float[] raw = _runtime!.RunKokoro(tokens, styleVec, effectiveSpeed);
            chunks.Add(raw);
        }

        if (chunks.Count == 0)
            return (new float[2400], Array.Empty<float[]>(), Array.Empty<float>(), "");

        int totalLen = chunks.Sum(c => c.Length) + Math.Max(0, chunks.Count - 1) * silenceGap;
        float[] audio = new float[totalLen];
        int off = 0;
        for (int c = 0; c < chunks.Count; c++)
        {
            Array.Copy(chunks[c], 0, audio, off, chunks[c].Length);
            off += chunks[c].Length + silenceGap;
        }

        // Optional post-processing: pitch shift, vocal-tract formant shift, vibrato, or reference timbre transfer
        bool needsVoiceTransform =
            MathF.Abs(effectivePitch) > 0.05f ||
            MathF.Abs(effectiveFormant) > 0.05f ||
            !string.IsNullOrWhiteSpace(opts.ReferenceWavPath) ||
            !string.IsNullOrWhiteSpace(opts.MelodyScore);

        if (needsVoiceTransform)
        {
            WavAudioData? refWav = !string.IsNullOrWhiteSpace(opts.ReferenceWavPath) && File.Exists(opts.ReferenceWavPath)
                ? NativeWavCodec.ReadAudioFile(opts.ReferenceWavPath)
                : null;

            if (!string.IsNullOrWhiteSpace(opts.MelodyScore))
            {
                // Apply melody score pitch contour onto Kokoro's natural human mel spectrogram!
                float[][] mel = VocalDspProfiler.ComputeLogMelSpectrogram(audio, 24000);
                var (_, voiced, _) = VocalDspProfiler.ExtractFramePitchAndEnergy(audio, 24000, 256, mel.Length);
                float[]? melodyF0 = VocalDspProfiler.ParseMelodyContour(opts.MelodyScore, mel.Length);
                if (refWav != null)
                    mel = VocalDspProfiler.ApplyReferenceTimbreAdaptation(mel, VocalDspProfiler.ExtractSpeakerReference(refWav), opts.ReferenceTimbreBlend);
                audio = VocalDspProfiler.SynthesizeHarmonicPlusNoise(
                    mel, melodyF0, voiced, 24000, 1024, 256,
                    effectivePitch, 18, effectiveFormant, opts.VibratoDepthSemitones, opts.VibratoRateHz, opts.ApplyMastering);
            }
            else
            {
                var conv = VocalDspProfiler.ConvertVoice(
                    new WavAudioData(24000, 1, 16, 1, audio),
                    new VoiceConversionOptions
                    {
                        PitchShiftSemitones = effectivePitch,
                        FormantShiftSemitones = effectiveFormant,
                        VibratoDepthSemitones = MathF.Abs(effectivePitch) > 0.05f ? opts.VibratoDepthSemitones : 0f,
                        VibratoRateHz = opts.VibratoRateHz,
                        TimbreBlend = opts.ReferenceTimbreBlend,
                        ApplyMastering = opts.ApplyMastering
                    },
                    refWav);
                audio = conv.Audio;
            }
        }
        else if (opts.ApplyMastering)
        {
            audio = VocalDspProfiler.ApplyBroadcastMastering(audio, 24000, 55f, -18.0f);
        }

        float[][] outMel = VocalDspProfiler.ComputeLogMelSpectrogram(audio, 24000, 1024, 256, 80);
        var (outF0, _, _) = VocalDspProfiler.ExtractFramePitchAndEnergy(audio, 24000, 256, outMel.Length);
        return (audio, outMel, outF0, string.Join(" ", allIpa));
    }

    private static float[] ResolveStyleVector(string spec, int rowIndex)
    {
        var voices = _voices!;
        float[] blended = new float[256];
        float totalWeight = 0f;

        // Supports blends like "0.65*af_heart+0.35*af_bella" or "af_heart+af_sky"
        foreach (string part in spec.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            float weight = 1.0f;
            string name = part;
            int star = part.IndexOf('*');
            if (star > 0 && float.TryParse(part[..star].Trim(), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float w) && w > 0f)
            {
                weight = w;
                name = part[(star + 1)..].Trim();
            }

            if (VoiceAliases.TryGetValue(name, out string? alias) && !alias.Contains('+'))
                name = alias;

            if (!voices.TryGetValue(name, out float[][]? mat))
                mat = voices.Values.First();

            int r = Math.Clamp(rowIndex, 0, mat.Length - 1);
            ScalarMath.Axpy(blended, mat[r], weight);
            totalWeight += weight;
        }

        if (totalWeight > 1e-5f)
        {
            float inv = 1f / totalWeight;
            for (int i = 0; i < 256; i++) blended[i] *= inv;
        }
        return blended;
    }

    private static List<string> SplitSentences(string text, int maxChars)
    {
        var list = new List<string>();
        if (string.IsNullOrWhiteSpace(text)) return list;
        string trimmed = text.Trim();
        if (trimmed.Length <= maxChars) { list.Add(trimmed); return list; }

        var sb = new StringBuilder();
        for (int i = 0; i < trimmed.Length; i++)
        {
            char c = trimmed[i];
            sb.Append(c);
            if ((c is '.' or '!' or '?' or '\n') && sb.Length >= 20)
            {
                list.Add(sb.ToString().Trim());
                sb.Clear();
            }
            else if (sb.Length >= maxChars && c == ' ')
            {
                list.Add(sb.ToString().Trim());
                sb.Clear();
            }
        }
        if (sb.Length > 0) list.Add(sb.ToString().Trim());
        return list;
    }

    private static string[] PeekVoiceNames(string npzPath)
    {
        try
        {
            using var zip = ZipFile.OpenRead(npzPath);
            return zip.Entries
                .Where(e => e.FullName.EndsWith(".npy", StringComparison.OrdinalIgnoreCase))
                .Select(e => Path.GetFileNameWithoutExtension(e.FullName))
                .OrderBy(n => n)
                .ToArray();
        }
        catch { return Array.Empty<string>(); }
    }

    private static Dictionary<string, float[][]> LoadVoicesNpz(string npzPath)
    {
        var dict = new Dictionary<string, float[][]>(StringComparer.OrdinalIgnoreCase);
        using var zip = ZipFile.OpenRead(npzPath);
        foreach (var entry in zip.Entries)
        {
            if (!entry.FullName.EndsWith(".npy", StringComparison.OrdinalIgnoreCase)) continue;
            string name = Path.GetFileNameWithoutExtension(entry.FullName);

            using var s = entry.Open();
            using var ms = new MemoryStream();
            s.CopyTo(ms);
            byte[] raw = ms.ToArray();
            if (raw.Length < 16 || raw[0] != 0x93 || raw[1] != 'N') continue;

            byte major = raw[6];
            int hdrLen = major >= 2
                ? (int)BinaryPrimitives.ReadUInt32LittleEndian(raw.AsSpan(8, 4))
                : BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(8, 2));
            int dataOffset = (major >= 2 ? 12 : 10) + hdrLen;
            int floatCount = (raw.Length - dataOffset) / sizeof(float);
            int rows = Math.Max(1, floatCount / 256);

            float[][] mat = new float[rows][];
            for (int r = 0; r < rows; r++)
            {
                float[] vec = new float[256];
                Buffer.BlockCopy(raw, dataOffset + r * 256 * sizeof(float), vec, 0, 256 * sizeof(float));
                mat[r] = vec;
            }
            dict[name] = mat;
        }
        if (dict.Count == 0)
            throw new InvalidDataException("No voice embeddings found in voices-v1.0.bin.");
        return dict;
    }
}
