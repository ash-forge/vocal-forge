// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Buffers.Binary;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using VocalForge.Core;

namespace VocalForge.Tests;

public static class TestRunner
{
    private static int _passed;
    private static int _failed;

    public static int Main()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"vocal_forge_tests_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);

        try
        {
            RunTest("ScalarMathFp16Bf16Q8AndSimdOps", TestScalarMathAndSimd);
            RunTest("WavCodecChunksAntiAliasedResampleAndNormalize", () => TestWavCodecAndResample(tempRoot));
            RunTest("SpectralDspFftLogMelF0ContourAndBothVocoders", TestDspProfilerAndVocoders);
            RunTest("CleanRoomG2pNumbersContractionsAndFrameAlignment", TestG2pAndAlignment);
            RunTest("VadSlicerMultiSpeakerFoundryAndTarShard", () => TestVadAndDatasetFoundry(tempRoot));
            RunTest("NativeFlowTrainerV3ResidualCfgHeunAndSynth", () => TestNativeFlowTrainerV2AndSynth(tempRoot));
            RunTest("NativeFlowTrainerLegacyV1AndV2BackwardCompatibility", () => TestLegacyV1Compatibility(tempRoot));
            RunTest("CheckpointInspectorVfCkptAndSafeTensors", () => TestCheckpointInspector(tempRoot));
            RunTest("BroadcastMasteringMelodyParserAndVoiceConversion", () => TestMasteringMelodyAndVoiceConversion(tempRoot));
            RunTest("CleanRoomFormantArticulationAndPhonemeDistinction", TestCleanRoomFormantArticulation);
            RunTest("NeuralKokoroIpaTokenizationAndOnnxInference", TestNeuralKokoroEngine);
            RunTest("SyntheticDemoCorpusAndReferenceTimbreSynth", () => TestSyntheticDemoCorpusAndReferenceSynth(tempRoot));
            RunTest("VocalBlueprintPresetsProjectAndKernelEmit", () => TestBlueprintAndKernel(tempRoot));
            RunTest("EmbeddedApiServerStudioEndpointsAndUploadAudit", () => TestApiServerStudioAsync(tempRoot).GetAwaiter().GetResult());
            RunTest("EmbeddedApiServerOpenAiSpeechAndModels", () => TestApiServerOpenAiTtsAsync(tempRoot).GetAwaiter().GetResult());
            RunTest("EmbeddedApiServerAsyncJobsAndApiKeyAuth", () => TestApiServerJobsAndAuthAsync(tempRoot).GetAwaiter().GetResult());
            RunTest("EmbeddedApiServerV3ConvertMicSaveVoicesAndHavenProbe", () => TestApiServerV3RoutesAsync(tempRoot).GetAwaiter().GetResult());
            RunTest("CustomVoicePresetsApiAndBlendSynthesis", () => TestCustomVoicePresetsAsync(tempRoot).GetAwaiter().GetResult());
            RunTest("MusicalVocalRangeProfilerSweepDetection", TestVocalRangeProfiler);
            RunTest("AcousticReferenceVoiceMatcherAndApi", () => TestReferenceVoiceMatcherAsync(tempRoot).GetAwaiter().GetResult());
            RunTest("ProjectInitAndNeuralVocoderKernelEmit", () => TestProjectInitAndNeuralVocoder(tempRoot));
            RunTest("VoiceModelPackagerSafeTensorsGgufAndApi", () => TestVoiceModelPackagerAndApiAsync(tempRoot).GetAwaiter().GetResult());
            RunTest("TimestampFilenameHygieneAndTpuKernelSafety", () => TestTimestampFilenameHygieneAndKernelSafety(tempRoot));
            RunTest("DatasetReviewEditDeleteRepackAndApi", () => TestDatasetReviewAndRepackApiAsync(tempRoot).GetAwaiter().GetResult());
            RunTest("DeepModelBundleVerifierValidAndNanDetection", () => TestDeepModelVerifierAsync(tempRoot).GetAwaiter().GetResult());
            RunTest("GgufQ8RowAlignmentFileTypeAndNanPreservation", () => TestGgufQ8SpecAndNanPreservation(tempRoot));
            RunTest("DspSoftKneeContinuityZeroChunkWavAndSilenceRejection", TestDspCodecAndSilenceHygiene);
            RunTest("SecurityCorsLockdownSsrfAndChunkedHttp11", () => TestSecurityCorsSsrfAndChunkedAsync(tempRoot).GetAwaiter().GetResult());
        }
        finally
        {
            try { Directory.Delete(tempRoot, recursive: true); } catch { }
        }

        Console.WriteLine();
        Console.WriteLine($"VocalForge.Tests Summary: {_passed} passed, {_failed} failed.");
        return _failed == 0 ? 0 : 1;
    }

    private static void RunTest(string name, Action body)
    {
        try
        {
            body();
            _passed++;
            Console.WriteLine($"  [PASS] {name}");
        }
        catch (Exception ex)
        {
            _failed++;
            Console.Error.WriteLine($"  [FAIL] {name}: {ex.Message}\n{ex.StackTrace}");
        }
    }

    private static void Assert(bool cond, string msg)
    {
        if (!cond) throw new InvalidOperationException($"Assertion failed: {msg}");
    }

    private static float[] SynthesizeHarmonicTone(int sampleRate, double seconds, float f0Hz, float amp = 0.5f, float dcOffset = 0f)
    {
        int n = (int)(sampleRate * seconds);
        float[] samples = new float[n];
        for (int i = 0; i < n; i++)
        {
            double t = (double)i / sampleRate;
            double sig = Math.Sin(2.0 * Math.PI * f0Hz * t)
                       + 0.45 * Math.Sin(2.0 * Math.PI * f0Hz * 2.0 * t)
                       + 0.25 * Math.Sin(2.0 * Math.PI * f0Hz * 3.0 * t);
            samples[i] = dcOffset + (float)(amp * (sig / 1.7));
        }
        return samples;
    }

    private static void TestScalarMathAndSimd()
    {
        ushort h = ScalarMath.FloatToHalf(1.5f);
        Assert(MathF.Abs(ScalarMath.HalfToFloat(h) - 1.5f) < 1e-3f, "FP16 roundtrip mismatch");

        ushort bf = ScalarMath.FloatToBFloat16(-3.25f);
        Assert(MathF.Abs(ScalarMath.BFloat16ToFloat(bf) + 3.25f) < 1e-2f, "BF16 roundtrip mismatch");

        float[] a = Enumerable.Range(0, 73).Select(i => (i - 36) * 0.1f).ToArray();
        float[] b = Enumerable.Range(0, 73).Select(i => (i % 7 - 3) * 0.25f).ToArray();
        float expectedDot = 0f;
        for (int i = 0; i < a.Length; i++) expectedDot += a[i] * b[i];
        float simdDot = ScalarMath.Dot(a, b);
        Assert(MathF.Abs(simdDot - expectedDot) < 1e-3f, $"SIMD Dot mismatch: {simdDot} vs {expectedDot}");

        float[] dst = (float[])a.Clone();
        ScalarMath.Axpy(dst, b, 2.5f);
        for (int i = 0; i < a.Length; i++)
            Assert(MathF.Abs(dst[i] - (a[i] + 2.5f * b[i])) < 1e-4f, $"SIMD Axpy mismatch at {i}");

        byte[] q = ScalarMath.QuantizeQ8_0(a);
        float[] dq = ScalarMath.DequantizeQ8_0(q, a.Length);
        for (int i = 0; i < a.Length; i++)
            Assert(MathF.Abs(a[i] - dq[i]) < 0.04f, $"Q8_0 error too large at {i}: {a[i]} vs {dq[i]}");
    }

    private static void TestWavCodecAndResample(string tempRoot)
    {
        float[] src48k = SynthesizeHarmonicTone(48000, 1.0, 220f, 0.25f, dcOffset: 0.08f);
        string wavPath = Path.Combine(tempRoot, "tone48k.wav");

        byte[] stereoBytes;
        using (var ms = new MemoryStream())
        using (var bw = new BinaryWriter(ms, Encoding.ASCII))
        {
            int dataBytes = src48k.Length * 2 * 2;
            bw.Write("RIFF"u8);
            bw.Write(36 + 12 + dataBytes);
            bw.Write("WAVE"u8);
            bw.Write("fmt "u8);
            bw.Write(16);
            bw.Write((ushort)1);
            bw.Write((ushort)2);
            bw.Write(48000);
            bw.Write(48000 * 4);
            bw.Write((ushort)4);
            bw.Write((ushort)16);
            bw.Write("JUNK"u8);
            bw.Write(4);
            bw.Write(new byte[] { 1, 2, 3, 4 });
            bw.Write("data"u8);
            bw.Write(dataBytes);
            for (int i = 0; i < src48k.Length; i++)
            {
                short s = (short)Math.Clamp((int)(src48k[i] * 32767f), short.MinValue, short.MaxValue);
                bw.Write(s);
                bw.Write(s);
            }
            stereoBytes = ms.ToArray();
        }
        File.WriteAllBytes(wavPath, stereoBytes);

        WavAudioData decoded = NativeWavCodec.ReadWav(wavPath);
        Assert(decoded.SampleRate == 48000 && decoded.Channels == 2, "WAV header decode mismatch");
        Assert(Math.Abs(decoded.DurationSeconds - 1.0) < 0.01, "WAV duration mismatch");

        float[] resampled = NativeWavCodec.ResampleCubic(decoded.MonoSamples, 48000, 24000);
        Assert(Math.Abs(resampled.Length - 24000) <= 2, $"Expected ~24000 samples, got {resampled.Length}");

        // Anti-aliasing check: 18 kHz pure sine at 48 kHz must be strongly attenuated when downsampling to 24 kHz (Nyquist=12 kHz)
        float[] highFreq48k = new float[24000];
        for (int i = 0; i < highFreq48k.Length; i++)
            highFreq48k[i] = MathF.Sin(2f * MathF.PI * 18000f * i / 48000f);
        float[] downHigh = NativeWavCodec.ResampleSinc(highFreq48k, 48000, 24000);
        float aliasedRms = ScalarMath.Rms(downHigh);
        Assert(aliasedRms < 0.05f, $"Anti-aliasing filter failed to suppress 18 kHz above 12 kHz Nyquist: RMS={aliasedRms:F4}");

        float[] norm = NativeWavCodec.NormalizeAudio(resampled, -20.0f);
        float rmsDb = ScalarMath.LinearToDbfs(ScalarMath.Rms(norm));
        Assert(MathF.Abs(rmsDb - (-20.0f)) < 1.5f, $"Expected normalized ~-20 dBFS, got {rmsDb:F2}");

        string outWav = Path.Combine(tempRoot, "out24k.wav");
        NativeWavCodec.WriteWavPcm16(outWav, norm, 24000);
        WavAudioData round = NativeWavCodec.ReadWav(outWav);
        Assert(round.SampleRate == 24000 && round.Channels == 1, "PCM16 roundtrip failed");
    }

    private static void TestDspProfilerAndVocoders()
    {
        float[] tone = SynthesizeHarmonicTone(24000, 1.2, 220f, 0.5f);
        var wav = new WavAudioData(24000, 1, 16, 1, tone);

        VocalAuditVisualization viz = VocalDspProfiler.AnalyzeWithVisualization(wav);
        VocalAudioProfile prof = viz.Profile;
        Assert(prof.MelBins == 80 && prof.MelFrames > 90, $"Unexpected mel shape: {prof.MelFrames}x{prof.MelBins}");
        Assert(MathF.Abs(prof.MedianF0Hz - 220f) < 6f, $"Expected sub-sample F0 ~220Hz, got {prof.MedianF0Hz}");
        Assert(prof.VoicedRatio > 0.7f, $"Expected high voiced ratio, got {prof.VoicedRatio}");
        Assert(prof.ClippedSamples == 0, "Should not clip clean tone");
        Assert(viz.WaveformMin.Length == 200 && viz.MelHeatmapBytes.Length == viz.MelHeatmapRows * viz.MelHeatmapCols, "Visualization buffers invalid");

        float[][] mel = VocalDspProfiler.ComputeLogMelSpectrogram(tone, 24000, 1024, 256, 80);
        var (f0, voiced, _) = VocalDspProfiler.ExtractFramePitchAndEnergy(tone, 24000, 256, mel.Length);

        float[] glAudio = VocalDspProfiler.SynthesizeFromLogMelGriffinLim(mel, 24000, 1024, 256, iterations: 12);
        Assert(glAudio.Length > 20000 && ScalarMath.Rms(glAudio) > 0.01f, "Fast Griffin-Lim reconstruction failed");

        // HNM vocoder with +5 semitones pitch shift should shift median F0 cleanly upward (~220 * 2^(5/12) ≈ 293 Hz)
        float[] hnmShifted = VocalDspProfiler.SynthesizeHarmonicPlusNoise(mel, f0, voiced, 24000, 1024, 256, pitchShiftSemitones: 5f, griffinLimIterations: 10);
        var (shiftedF0, _) = VocalDspProfiler.EstimatePitchAutocorr(hnmShifted, 24000);
        Assert(shiftedF0 > 260f && shiftedF0 < 330f, $"Expected HNM +5st pitch shift ~293Hz, got {shiftedF0:F1}Hz");
    }

    private static void TestG2pAndAlignment()
    {
        string norm = CleanRoomG2p.NormalizeText("Don't stop, Haven AI 2026 at 24kHz is 100% online!");
        Assert(norm.Contains("twenty twenty six", StringComparison.OrdinalIgnoreCase), $"Year normalization failed: '{norm}'");
        Assert(norm.Contains("twenty four kilohertz", StringComparison.OrdinalIgnoreCase), $"Unit normalization failed: '{norm}'");
        Assert(norm.Contains("one hundred percent", StringComparison.OrdinalIgnoreCase), $"Percent normalization failed: '{norm}'");

        var (phones, ids) = CleanRoomG2p.Encode("Hello Ash, system online!");
        Assert(phones.StartsWith("<bos>") && phones.EndsWith("<eos>"), "Missing BOS/EOS markers");
        Assert(phones.Contains("AE SH", StringComparison.Ordinal), $"Lexicon hit missing in '{phones}'");
        Assert(ids.Length >= 8, "Expected non-trivial phoneme sequence");

        int estNormal = CleanRoomG2p.EstimateNaturalFrameCount(ids, 1.0f);
        int estFast = CleanRoomG2p.EstimateNaturalFrameCount(ids, 2.0f);
        Assert(estNormal > estFast && estFast >= 24, $"Expected faster speed to yield fewer frames ({estNormal} vs {estFast})");

        var (prev, cur, next, prog, voiced) = CleanRoomG2p.BuildFrameAlignment(ids, estNormal);
        Assert(cur.Length == estNormal && prev.Length == estNormal && next.Length == estNormal, "Alignment array length mismatch");
        Assert(cur[0] == ids[0] && cur[^1] == ids[^1], "Monotonic alignment should span BOS to EOS");
        Assert(prog.All(p => p >= 0f && p <= 1f) && voiced.Any(v => v > 0.8f), "Invalid alignment progress/voicing");

        string vocabJson = CleanRoomG2p.ExportVocabJson();
        Assert(vocabJson.Contains("vocab_size", StringComparison.Ordinal), "Missing vocab JSON");
    }

    private static void TestVadAndDatasetFoundry(string tempRoot)
    {
        string rawDir = Path.Combine(tempRoot, "raw_audio");
        string ashDir = Path.Combine(rawDir, "ash");
        string danDir = Path.Combine(rawDir, "daniel");
        string dsDir = Path.Combine(tempRoot, "curated_ds");
        Directory.CreateDirectory(ashDir);
        Directory.CreateDirectory(danDir);

        int sr = 24000;
        float[] burstA = SynthesizeHarmonicTone(sr, 1.8, 230f, 0.45f);
        float[] burstB = SynthesizeHarmonicTone(sr, 1.8, 130f, 0.45f);
        float[] silence = new float[(int)(sr * 0.9)];
        float[] multi = [.. silence, .. burstA, .. silence, .. burstA, .. silence];
        List<SpeechSegment> sliced = VoiceDatasetFoundry.SliceOnSilence(multi, sr, minClipSec: 1.0, maxClipSec: 5.0);
        Assert(sliced.Count == 2, $"Expected 2 VAD speech slices, got {sliced.Count}");

        NativeWavCodec.WriteWavPcm16(Path.Combine(ashDir, "hello_haven.wav"), burstA, sr);
        File.WriteAllText(Path.Combine(ashDir, "hello_haven.txt"), "Hello Haven vocal forge.");
        NativeWavCodec.WriteWavPcm16(Path.Combine(ashDir, "duplicate_clip.wav"), burstA, sr); // exact duplicate
        NativeWavCodec.WriteWavPcm16(Path.Combine(danDir, "daniel_check.wav"), burstB, sr);
        File.WriteAllText(Path.Combine(danDir, "daniel_check.txt"), "Daniel sovereign voice check.");

        var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.TinyFlow);
        DatasetBuildReport rep = VoiceDatasetFoundry.BuildDataset(rawDir, dsDir, cfg, packTarShard: true);
        Assert(rep.SegmentsExported == 2 && rep.DuplicateSkipped == 1, $"Expected 2 kept + 1 deduped, got {rep.SegmentsExported}/{rep.DuplicateSkipped}");
        Assert(rep.SpeakersDiscovered is { Count: 2 }, $"Expected 2 auto-discovered speakers (ash, daniel), got {rep.SpeakersDiscovered?.Count}");
        Assert(File.Exists(rep.ManifestJsonlPath), "manifest.jsonl missing");
        Assert(rep.TarShardPath != null && File.Exists(rep.TarShardPath) && new FileInfo(rep.TarShardPath).Length >= 2048, "POSIX tar shard invalid");
    }

    private static void TestNativeFlowTrainerV2AndSynth(string tempRoot)
    {
        string trainOut = Path.Combine(tempRoot, "train_v2_out");
        float[] toneAsh = SynthesizeHarmonicTone(24000, 1.0, 235f, 0.45f);
        float[] toneDan = SynthesizeHarmonicTone(24000, 1.0, 130f, 0.45f);

        float[][] melAsh = VocalDspProfiler.ComputeLogMelSpectrogram(toneAsh, 24000);
        var (f0Ash, _, enAsh) = VocalDspProfiler.ExtractFramePitchAndEnergy(toneAsh, 24000, 256, melAsh.Length);
        float[][] melDan = VocalDspProfiler.ComputeLogMelSpectrogram(toneDan, 24000);
        var (f0Dan, _, enDan) = VocalDspProfiler.ExtractFramePitchAndEnergy(toneDan, 24000, 256, melDan.Length);

        var (_, tokAsh) = CleanRoomG2p.Encode("Hello Ash vocal check.");
        var (_, tokDan) = CleanRoomG2p.Encode("Daniel system online.");

        var samples = new List<VocalTrainSample>
        {
            new(tokAsh, melAsh, "ash", f0Ash, enAsh),
            new(tokDan, melDan, "daniel", f0Dan, enDan)
        };

        var trainer = new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 16, hiddenDim: 64, melBins: 80, seed: 2026);
        VocalTrainSummary sum = trainer.TrainOnSamples(samples, trainOut, steps: 60, learningRate: 4e-3f);

        Assert(sum.StepsCompleted == 60 && sum.FormatVersion == 3, "Expected 60 steps on V3 residual trainer");
        Assert(sum.BestLoss < sum.InitialLoss, $"Flow loss should improve: init={sum.InitialLoss:F4}, best={sum.BestLoss:F4}");
        Assert(sum.Speakers is { Count: >= 2 } && sum.Speakers.Contains("ash") && sum.Speakers.Contains("daniel"), "Multi-speaker roster missing");
        Assert(File.Exists(sum.CheckpointPath) && File.Exists(sum.SafeTensorsPath) && File.Exists(sum.PreviewWavPath!), "Outputs missing");

        // Reload checkpoint, verify speaker F0 persistence, resume 20 more steps, and run high-level SynthesizeAudio
        var loaded = NativeVocalTrainer.LoadCheckpoint(sum.CheckpointPath);
        Assert(loaded.GetSpeakerMedianF0("ash") > 200f && loaded.GetSpeakerMedianF0("daniel") < 160f, "Speaker median F0 not persisted");

        var resumed = loaded.TrainOnSamples(samples, trainOut, steps: 20, learningRate: 2e-3f);
        Assert(resumed.StepsCompleted == 20, "Resumed training failed");

        var (audioHnm, melOut, _, phones) = loaded.SynthesizeAudio("Haven voice test 2026!", new VocalSynthOptions { SpeakerId = "ash", Vocoder = VocoderMode.HarmonicPlusNoise, PitchShiftSemitones = 2f });
        Assert(audioHnm.Length > 10000 && melOut.Length >= 24 && phones.Contains("HH EY V AH N"), "High-level SynthesizeAudio failed");
    }

    private static void TestLegacyV1Compatibility(string tempRoot)
    {
        string v1Path = Path.Combine(tempRoot, "legacy_v1.vfckpt");
        var v1 = new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 16, hiddenDim: 32, melBins: 80, seed: 7, formatVersion: 1);
        v1.SaveCheckpoint(v1Path);

        var reloaded = NativeVocalTrainer.LoadCheckpoint(v1Path);
        Assert(reloaded.FormatVersion == 1, "Legacy V1 format version mismatch");
        var (_, toks) = CleanRoomG2p.Encode("Legacy check.");
        float[][] mel = reloaded.SampleMel(toks, numFrames: 24, odeSteps: 6);
        Assert(mel.Length == 24 && mel[0].Length == 80, "Legacy V1 sampling failed");

        string v2Path = Path.Combine(tempRoot, "legacy_v2.vfckpt");
        var v2 = new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 16, hiddenDim: 32, melBins: 80, seed: 9, formatVersion: 2);
        v2.ResolveOrRegisterSpeaker("ash", 232f);
        v2.SaveCheckpoint(v2Path);

        var reloadedV2 = NativeVocalTrainer.LoadCheckpoint(v2Path);
        Assert(reloadedV2.FormatVersion == 2 && reloadedV2.Speakers.Contains("ash"), "Legacy V2 reload mismatch");
        float[][] melV2 = reloadedV2.SampleMel(toks, numFrames: 24, odeSteps: 6, speakerId: "ash");
        Assert(melV2.Length == 24 && melV2[0].Length == 80, "Legacy V2 sampling failed");
    }

    private static void TestCheckpointInspector(string tempRoot)
    {
        string ckpt = Path.Combine(tempRoot, "inspect_me.vfckpt");
        string st = Path.Combine(tempRoot, "inspect_me.safetensors");
        var model = new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 16, hiddenDim: 48, melBins: 80);
        model.ResolveOrRegisterSpeaker("ash", 230f);
        model.SaveCheckpoint(ckpt);
        model.SaveSafeTensors(st);

        VocalCheckpointInfo ckptInfo = VocalCheckpointInspector.Inspect(ckpt);
        Assert(ckptInfo.Format == NativeVocalTrainer.MagicHeaderV3 && ckptInfo.Speakers.Contains("ash") && ckptInfo.TotalParameters > 1000, "VFCKPT V3 inspection failed");

        VocalCheckpointInfo stInfo = VocalCheckpointInspector.Inspect(st);
        Assert(stInfo.Format == "SafeTensors" && stInfo.Tensors.Count == 8 && stInfo.Metadata["engine"] == "VocalForge", "SafeTensors V3 inspection failed");

        var discovered = VocalCheckpointInspector.DiscoverCheckpoints(tempRoot);
        Assert(discovered.Count >= 2, $"Expected >=2 discovered checkpoints, got {discovered.Count}");
    }

    private static void TestBlueprintAndKernel(string tempRoot)
    {
        var hv = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
        var est = VocalBlueprint.Estimate(hv);
        Assert(est.TotalParameters > 30_000_000, $"Expected >30M params for HavenVoice, got {est.TotalParameters}");

        var lora = VocalBlueprint.CreatePreset(VocalModelArchitecture.SingingTimbreLora);
        var loraEst = VocalBlueprint.Estimate(lora);
        Assert(loraEst.TrainableParameters < loraEst.TotalParameters, "LoRA trainable params should be subset of total");

        string projFile = Path.Combine(tempRoot, "project.vfproj.json");
        VocalBlueprint.SaveProject(projFile, hv);
        VocalBlueprintConfig reloaded = VocalBlueprint.LoadProject(projFile);
        Assert(reloaded.HiddenDim == hv.HiddenDim && reloaded.Architecture == hv.Architecture, "Project reload mismatch");

        string kernelPath = VocalBlueprint.EmitTrainingKernel(lora, tempRoot, tempRoot);
        string script = File.ReadAllText(kernelPath);
        Assert(script.Contains("class HavenVocalFlow", StringComparison.Ordinal) &&
               script.Contains("class LoRALinear", StringComparison.Ordinal) &&
               script.Contains("torch_xla", StringComparison.Ordinal),
               "Emitted kernel missing DiT / LoRA / TPU classes");
    }

    private static async Task TestApiServerStudioAsync(string tempRoot)
    {
        string testWav = Path.Combine(tempRoot, "api_probe.wav");
        byte[] wavBytes = NativeWavCodec.EncodeWavPcm16(SynthesizeHarmonicTone(24000, 0.9, 240f, 0.4f), 24000);
        File.WriteAllBytes(testWav, wavBytes);

        await using var server = new VocalForgeApiServer("127.0.0.1", 0, tempRoot);
        server.Start();

        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}") };
        string html = await http.GetStringAsync("/");
        Assert(html.Contains("Vocal Forge", StringComparison.Ordinal) && html.Contains("/api/package", StringComparison.Ordinal), "Embedded Studio HTML missing expected UI");

        string health = await http.GetStringAsync("/api/health");
        Assert(health.Contains("\"ok\":true", StringComparison.Ordinal), "Health endpoint failed");

        string doctor = await http.GetStringAsync("/api/doctor");
        Assert(doctor.Contains("simd_lanes", StringComparison.Ordinal), "Doctor endpoint missing SIMD telemetry");

        using var g2pResp = await http.PostAsync("/api/g2p", new StringContent("{\"text\":\"Hello Daniel 24kHz\"}", Encoding.UTF8, "application/json"));
        g2pResp.EnsureSuccessStatusCode();
        string g2pJson = await g2pResp.Content.ReadAsStringAsync();
        Assert(g2pJson.Contains("estimated_seconds", StringComparison.Ordinal), "G2P endpoint invalid");

        // Binary WAV upload -> visualization + playable /api/audio/{token}
        using var upReq = new HttpRequestMessage(HttpMethod.Post, "/api/audit/upload")
        {
            Content = new ByteArrayContent(wavBytes)
        };
        upReq.Headers.Add("X-File-Name", "probe.wav");
        using var upResp = await http.SendAsync(upReq);
        upResp.EnsureSuccessStatusCode();
        using var upDoc = JsonDocument.Parse(await upResp.Content.ReadAsStringAsync());
        string audioUrl = upDoc.RootElement.GetProperty("audio_url").GetString()!;
        Assert(upDoc.RootElement.GetProperty("mel_rows").GetInt32() > 0, "Upload audit missing mel heatmap");

        byte[] fetchedAudio = await http.GetByteArrayAsync(audioUrl);
        Assert(fetchedAudio.Length == wavBytes.Length && fetchedAudio.AsSpan(0, 4).SequenceEqual("RIFF"u8), "Cached audio fetch failed");

        // Malformed JSON must cleanly return 400 Bad Request (never crash/hang connection)
        using var badResp = await http.PostAsync("/api/g2p", new StringContent("{bad json", Encoding.UTF8, "application/json"));
        Assert(badResp.StatusCode == HttpStatusCode.BadRequest, $"Expected 400 on bad JSON, got {badResp.StatusCode}");
    }

    private static async Task TestApiServerOpenAiTtsAsync(string tempRoot)
    {
        await using var server = new VocalForgeApiServer("127.0.0.1", 0, tempRoot);
        server.Start();

        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}") };

        string modelsJson = await http.GetStringAsync("/v1/models");
        Assert(modelsJson.Contains("vocal-forge-default", StringComparison.Ordinal), "/v1/models missing default model");

        var payload = JsonSerializer.Serialize(new
        {
            model = "vocal-forge-default",
            voice = "default",
            input = "Hello from Haven Vocal Forge!",
            speed = 1.1,
            pitch_semitones = 2
        });
        using var ttsResp = await http.PostAsync("/v1/audio/speech", new StringContent(payload, Encoding.UTF8, "application/json"));
        ttsResp.EnsureSuccessStatusCode();
        Assert(ttsResp.Content.Headers.ContentType?.MediaType == "audio/wav", "Expected audio/wav Content-Type from /v1/audio/speech");

        byte[] wavBytes = await ttsResp.Content.ReadAsByteArrayAsync();
        WavAudioData decoded = NativeWavCodec.DecodeWav(wavBytes);
        Assert(decoded.SampleRate == 24000 && decoded.DurationSeconds > 0.3, $"Invalid OpenAI TTS WAV: {decoded.SampleRate}Hz {decoded.DurationSeconds:F2}s");
    }

    private static async Task TestApiServerJobsAndAuthAsync(string tempRoot)
    {
        string rawDir = Path.Combine(tempRoot, "job_raw");
        string curatedDir = Path.Combine(tempRoot, "job_curated");
        string modelDir = Path.Combine(tempRoot, "job_model");
        Directory.CreateDirectory(rawDir);

        NativeWavCodec.WriteWavPcm16(Path.Combine(rawDir, "clip1.wav"), SynthesizeHarmonicTone(24000, 1.5, 195f, 0.45f), 24000);
        File.WriteAllText(Path.Combine(rawDir, "clip1.txt"), "Haven voice training clip.");

        const string secret = "vf-test-secret-2026";
        await using var server = new VocalForgeApiServer("127.0.0.1", 0, tempRoot, apiKey: secret);
        server.Start();

        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}") };

        // Unauthenticated API request must fail closed with 401
        using var unauth = await http.GetAsync("/api/doctor");
        Assert(unauth.StatusCode == HttpStatusCode.Unauthorized, $"Expected 401 without API key, got {unauth.StatusCode}");

        // Health stays accessible
        using var health = await http.GetAsync("/api/health");
        Assert(health.IsSuccessStatusCode, "/api/health should remain reachable");

        http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", secret);

        // Kick off async curate job & await completion
        using var curResp = await http.PostAsync("/api/curate", new StringContent(
            JsonSerializer.Serialize(new { source_dir = rawDir, output_dir = curatedDir }), Encoding.UTF8, "application/json"));
        curResp.EnsureSuccessStatusCode();
        string curateJobId = JsonDocument.Parse(await curResp.Content.ReadAsStringAsync()).RootElement.GetProperty("job_id").GetString()!;

        string curateStatus = await WaitForJobAsync(http, curateJobId);
        Assert(curateStatus == "completed", $"Curate job failed with status={curateStatus}");

        // Kick off async train job & verify preview_audio_url
        using var trResp = await http.PostAsync("/api/train", new StringContent(
            JsonSerializer.Serialize(new { dataset_dir = curatedDir, output_dir = modelDir, steps = 25, hidden_dim = 48 }), Encoding.UTF8, "application/json"));
        trResp.EnsureSuccessStatusCode();
        string trainJobId = JsonDocument.Parse(await trResp.Content.ReadAsStringAsync()).RootElement.GetProperty("job_id").GetString()!;

        string trainStatus = await WaitForJobAsync(http, trainJobId);
        Assert(trainStatus == "completed", $"Train job failed with status={trainStatus}");

        using var jobDoc = JsonDocument.Parse(await http.GetStringAsync($"/api/jobs/{trainJobId}"));
        string? previewUrl = jobDoc.RootElement.GetProperty("preview_audio_url").GetString();
        Assert(!string.IsNullOrWhiteSpace(previewUrl), "Trained job missing preview_audio_url");
    }

    private static void TestMasteringMelodyAndVoiceConversion(string tempRoot)
    {
        // 1. Broadcast mastering removes DC offset & 25 Hz rumble and soft-limits peaks below 1.0
        int sr = 24000;
        float[] dirty = new float[sr];
        for (int i = 0; i < sr; i++)
            dirty[i] = 0.25f + 0.6f * MathF.Sin(2f * MathF.PI * 25f * i / sr) + 0.5f * MathF.Sin(2f * MathF.PI * 300f * i / sr);
        float[] clean = VocalDspProfiler.ApplyBroadcastMastering(dirty, sr, 70f, -18.5f);
        float meanDc = MathF.Abs(clean.Average());
        float maxPeak = clean.Max(MathF.Abs);
        Assert(meanDc < 0.01f && maxPeak <= 0.98f, $"Broadcast mastering failed: dc={meanDc:F4} peak={maxPeak:F3}");

        // 2. Musical melody parser maps C4 -> C5 with smooth portamento
        float[]? contour = VocalDspProfiler.ParseMelodyContour("C4:0.4 E4:0.4 G4:0.4 C5:0.6", 120);
        Assert(contour != null && contour.Length == 120, "Melody parser returned empty contour");
        Assert(contour![5] is > 250f and < 275f, $"Expected start near C4 (261.6Hz), got {contour[5]:F1}Hz");
        Assert(contour[^5] is > 500f and < 540f, $"Expected end near C5 (523.3Hz), got {contour[^5]:F1}Hz");

        // 3. Voice conversion with pitch shift (+5 st), formant shift (-2 st), vibrato & reference timbre transfer
        float[] src = SynthesizeHarmonicTone(sr, 1.0, 200f, 0.45f);
        float[] refSpk = SynthesizeHarmonicTone(sr, 1.0, 260f, 0.45f);
        var srcWav = new WavAudioData(sr, 1, 16, 1, src);
        var refWav = new WavAudioData(sr, 1, 16, 1, refSpk);

        VoiceConversionResult conv = VocalDspProfiler.ConvertVoice(
            srcWav,
            new VoiceConversionOptions { PitchShiftSemitones = 5f, FormantShiftSemitones = -2f, VibratoDepthSemitones = 0.2f, TimbreBlend = 0.5f },
            refWav);
        Assert(conv.Audio.Length > sr * 0.7 && conv.OutputMedianF0Hz > conv.SourceMedianF0Hz * 1.20f,
            $"Voice conversion pitch shift too small: {conv.SourceMedianF0Hz:F1} -> {conv.OutputMedianF0Hz:F1}");
    }

    private static void TestCleanRoomFormantArticulation()
    {
        // Verify /S/ fricative has dramatically higher spectral centroid than /UW/ vowel ("ss" vs "oo")
        var (_, sToks) = CleanRoomG2p.Encode("sss");
        var (_, uToks) = CleanRoomG2p.Encode("too");
        var (sAudio, _, _) = CleanRoomFormantSynth.Synthesize(sToks, baseF0Hz: 165f);
        var (uAudio, _, _) = CleanRoomFormantSynth.Synthesize(uToks, baseF0Hz: 165f);
        var sProf = VocalDspProfiler.Analyze(new WavAudioData(24000, 1, 16, 1, sAudio));
        var uProf = VocalDspProfiler.Analyze(new WavAudioData(24000, 1, 16, 1, uAudio));
        Assert(sProf.SpectralCentroidHz > uProf.SpectralCentroidHz + 900f,
            $"Expected /S/ centroid ({sProf.SpectralCentroidHz:F0}Hz) >> /UW/ centroid ({uProf.SpectralCentroidHz:F0}Hz)");

        // Verify full sentence articulation has realistic F0, voiced/unvoiced contrast & zero clipping
        var (_, sentToks) = CleanRoomG2p.Encode("Hello Daniel, Haven Vocal Forge is online at 24kHz!");
        var (sentAudio, sentMel, sentF0) = CleanRoomFormantSynth.Synthesize(sentToks, baseF0Hz: 165f);
        var sentProf = VocalDspProfiler.Analyze(new WavAudioData(24000, 1, 16, 1, sentAudio));
        Assert(sentAudio.Length > 24000 && sentMel.Length > 80 && sentProf.ClippedSamples == 0, "Sentence articulatory synth invalid");
        Assert(sentProf.MedianF0Hz is > 125f and < 210f && sentProf.VoicedRatio is > 0.25f and < 0.95f,
            $"Unexpected sentence prosody: F0={sentProf.MedianF0Hz:F1}Hz voiced={sentProf.VoicedRatio:P0}");
    }

    private static void TestNeuralKokoroEngine()
    {
        var (ipa, tokens) = NeuralKokoroEngine.EncodeTextToKokoroTokens("Hello Daniel, Haven Vocal Forge is online at 24kHz!");
        Assert(!string.IsNullOrWhiteSpace(ipa) && tokens.Length > 20 && tokens[0] == 0 && tokens[^1] == 0,
            $"Kokoro IPA encoding invalid: '{ipa}' ({tokens.Length} tokens)");
        Assert(tokens.All(t => t >= 0 && t < 178), "Kokoro token ID out of vocab range [0..177]");

        if (NeuralKokoroEngine.IsInstalled)
        {
            var (audioAsh, melAsh, _, _) = NeuralKokoroEngine.Synthesize("Hello Daniel, welcome to Vocal Forge!", new VocalSynthOptions { SpeakerId = "ash", Speed = 1.0f });
            var profAsh = VocalDspProfiler.Analyze(new WavAudioData(24000, 1, 16, 1, audioAsh));
            Assert(audioAsh.Length > 20000 && melAsh.Length > 60 && profAsh.ClippedSamples == 0 && profAsh.EstimatedSnrDb > 12f,
                $"Kokoro live synthesis check failed: len={audioAsh.Length} snr={profAsh.EstimatedSnrDb:F1}dB");
        }
    }

    private static void TestSyntheticDemoCorpusAndReferenceSynth(string tempRoot)
    {
        string demoRaw = Path.Combine(tempRoot, "demo_raw");
        var (_, clipCount, speakers) = VocalDspProfiler.GenerateSyntheticDemoCorpus(demoRaw);
        Assert(clipCount == 6 && speakers.Contains("ash") && speakers.Contains("daniel"), "Demo corpus generation mismatch");

        string refPath = Path.Combine(demoRaw, "ash", "ash_01.wav");
        Assert(File.Exists(refPath), "Demo ash_01.wav missing");

        var model = new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 16, hiddenDim: 48, melBins: 80, seed: 2026);
        var (audio, mel, f0, phones) = model.SynthesizeAudio(
            "Sovereign voice shining bright!",
            new VocalSynthOptions
            {
                SpeakerId = "ash",
                Vocoder = VocoderMode.HarmonicPlusNoise,
                MelodyScore = "C4:0.4 E4:0.4 G4:0.6 C5:0.8",
                FormantShiftSemitones = 1.5f,
                CfgScale = 1.8f,
                UseHeunOde = true,
                ReferenceWavPath = refPath,
                OdeSteps = 8,
                GriffinLimIterations = 10
            });
        Assert(audio.Length > 12000 && mel.Length >= 24 && f0.Any(h => h > 450f) && phones.Contains("V OY S"),
            "Melody + CFG + Reference timbre synthesis failed");
    }

    private static async Task TestApiServerV3RoutesAsync(string tempRoot)
    {
        await using var server = new VocalForgeApiServer("127.0.0.1", 0, tempRoot);
        server.Start();
        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}") };

        // 1. /v1/audio/voices
        string voicesJson = await http.GetStringAsync("/v1/audio/voices");
        Assert(voicesJson.Contains("default", StringComparison.Ordinal), "/v1/audio/voices missing default");

        // 2. /v1/audio/speech with raw PCM response_format + melody
        using var pcmResp = await http.PostAsync("/v1/audio/speech", new StringContent(
            JsonSerializer.Serialize(new { input = "PCM test.", response_format = "pcm", melody = "C4:0.4 G4:0.4", ode_steps = 6 }),
            Encoding.UTF8, "application/json"));
        pcmResp.EnsureSuccessStatusCode();
        Assert(pcmResp.Content.Headers.ContentType?.MediaType == "audio/pcm", "Expected audio/pcm Content-Type");
        byte[] pcmBytes = await pcmResp.Content.ReadAsByteArrayAsync();
        Assert(pcmBytes.Length > 4000 && pcmBytes.Length % 2 == 0, "Invalid raw PCM16 output");

        // 3. /api/mic/save saves mastered WAV + .txt sidecar
        byte[] wavBytes = NativeWavCodec.EncodeWavPcm16(SynthesizeHarmonicTone(24000, 0.8, 220f, 0.4f), 24000);
        using var micReq = new HttpRequestMessage(HttpMethod.Post, "/api/mic/save") { Content = new ByteArrayContent(wavBytes) };
        micReq.Headers.Add("X-Speaker", "daniel");
        micReq.Headers.Add("X-Transcript", Uri.EscapeDataString("Mic capture test line."));
        using var micResp = await http.SendAsync(micReq);
        micResp.EnsureSuccessStatusCode();
        using var micDoc = JsonDocument.Parse(await micResp.Content.ReadAsStringAsync());
        string savedWav = micDoc.RootElement.GetProperty("saved_wav").GetString()!;
        Assert(File.Exists(savedWav) && File.Exists(Path.ChangeExtension(savedWav, ".txt")), "Mic save did not create .wav + .txt");

        // 4. /api/convert/upload
        using var vcReq = new HttpRequestMessage(HttpMethod.Post, "/api/convert/upload") { Content = new ByteArrayContent(wavBytes) };
        vcReq.Headers.Add("X-Pitch", "4");
        vcReq.Headers.Add("X-Formant", "-1.5");
        using var vcResp = await http.SendAsync(vcReq);
        vcResp.EnsureSuccessStatusCode();
        using var vcDoc = JsonDocument.Parse(await vcResp.Content.ReadAsStringAsync());
        Assert(vcDoc.RootElement.GetProperty("output_median_f0_hz").GetSingle() > 240f, "Convert upload did not shift pitch");

        // 5. /api/haven/probe (loopback self-probe against Vocal Forge's own /api/health to avoid external deps)
        using var probeResp = await http.PostAsync("/api/haven/probe", new StringContent(
            JsonSerializer.Serialize(new { url = $"http://127.0.0.1:{server.Port}" }), Encoding.UTF8, "application/json"));
        probeResp.EnsureSuccessStatusCode();
        using var probeDoc = JsonDocument.Parse(await probeResp.Content.ReadAsStringAsync());
        Assert(probeDoc.RootElement.GetProperty("Reachable").GetBoolean(), "Haven probe against live HTTP endpoint should return Reachable=true");
    }

    private static async Task TestCustomVoicePresetsAsync(string tempRoot)
    {
        string presetName = $"vf_test_blend_{Guid.NewGuid():N}"[..20];
        await using var server = new VocalForgeApiServer("127.0.0.1", 0, tempRoot);
        server.Start();
        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}") };

        try
        {
            // 1. Save custom blended companion voice preset via REST API
            var saveBody = JsonSerializer.Serialize(new
            {
                name = presetName,
                recipe = "0.60*af_heart+0.40*af_bella",
                speed = 1.05,
                pitch_semitones = 0,
                formant_semitones = 0,
                notes = "Automated blend verification preset"
            });
            using var saveResp = await http.PostAsync("/api/voices/presets", new StringContent(saveBody, Encoding.UTF8, "application/json"));
            saveResp.EnsureSuccessStatusCode();
            using var saveDoc = JsonDocument.Parse(await saveResp.Content.ReadAsStringAsync());
            var savedEl = saveDoc.RootElement.GetProperty("preset");
            Assert(savedEl.GetProperty("Name").GetString() == presetName &&
                   savedEl.GetProperty("Recipe").GetString() == "0.60*af_heart+0.40*af_bella",
                "POST /api/voices/presets response missing saved preset");

            // 2. Verify /v1/audio/voices and /api/voices/presets expose the saved companion preset
            string voicesJson = await http.GetStringAsync("/v1/audio/voices");
            Assert(voicesJson.Contains(presetName, StringComparison.OrdinalIgnoreCase) && voicesJson.Contains("\"presets\"", StringComparison.Ordinal),
                "/v1/audio/voices missing custom preset");

            // 3. Synthesize audio using the named preset via OpenAI /v1/audio/speech
            var speechBody = JsonSerializer.Serialize(new
            {
                model = "vocal-forge-default",
                voice = presetName,
                input = "Custom voice blend check complete.",
                response_format = "wav"
            });
            using var speechResp = await http.PostAsync("/v1/audio/speech", new StringContent(speechBody, Encoding.UTF8, "application/json"));
            speechResp.EnsureSuccessStatusCode();
            byte[] wav = await speechResp.Content.ReadAsByteArrayAsync();
            var decoded = NativeWavCodec.DecodeWav(wav);
            Assert(decoded.SampleRate == 24000 && decoded.DurationSeconds > 0.4, $"Blend preset TTS invalid: {decoded.SampleRate}Hz {decoded.DurationSeconds:F2}s");

            // 4. Delete preset via DELETE /api/voices/presets/{name}
            using var delResp = await http.DeleteAsync($"/api/voices/presets/{presetName}");
            delResp.EnsureSuccessStatusCode();
            string delJson = await delResp.Content.ReadAsStringAsync();
            Assert(delJson.Contains("\"deleted\":true", StringComparison.Ordinal), "DELETE /api/voices/presets/{name} did not report deleted=true");
            Assert(NeuralKokoroEngine.TryGetCustomVoicePreset(presetName) == null, "Deleted preset still present in store");
        }
        finally
        {
            NeuralKokoroEngine.DeleteCustomVoicePreset(presetName);
        }
    }

    private static void TestVocalRangeProfiler()
    {
        // Concatenate 3 sustained harmonic tones spanning 2 full octaves: A2 (110Hz), A3 (220Hz), A4 (440Hz)
        int sr = 24000;
        float[] a2 = SynthesizeHarmonicTone(sr, 0.7, 110f, 0.45f);
        float[] a3 = SynthesizeHarmonicTone(sr, 0.7, 220f, 0.45f);
        float[] a4 = SynthesizeHarmonicTone(sr, 0.7, 440f, 0.45f);
        float[] combined = new float[a2.Length + a3.Length + a4.Length];
        Array.Copy(a2, 0, combined, 0, a2.Length);
        Array.Copy(a3, 0, combined, a2.Length, a3.Length);
        Array.Copy(a4, 0, combined, a2.Length + a3.Length, a4.Length);

        var range = VocalDspProfiler.AnalyzeVocalRange(new WavAudioData(sr, 1, 16, 1, combined));
        Assert(range != null && range.SustainedFrames >= 30, "VocalRangeProfiler failed to detect sustained notes");
        Assert(range!.LowestNote == "A2" && range.HighestNote == "A4", $"Expected A2->A4, got {range.LowestNote}->{range.HighestNote}");
        Assert(range.SpanOctaves is >= 1.95f and <= 2.05f, $"Expected ~2.00 octave span, got {range.SpanOctaves:F2}");
        Assert(range.VoiceClassification == "Baritenor", $"Expected Baritenor classification, got {range.VoiceClassification}");
    }

    private static async Task TestReferenceVoiceMatcherAsync(string tempRoot)
    {
        if (!NeuralKokoroEngine.IsInstalled) return;
        string refWavPath = Path.Combine(tempRoot, "baritenor_ref.wav");
        var (refAudio, _, _, _) = NeuralKokoroEngine.Synthesize(
            "Testing acoustic voice matching with warm studio resonance.",
            new VocalSynthOptions { SpeakerId = "am_michael", Speed = 1.0f });
        NativeWavCodec.WriteWavPcm16(refWavPath, refAudio, 24000);

        await using var server = new VocalForgeApiServer("127.0.0.1", 0, tempRoot);
        server.Start();
        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}") };

        using var resp = await http.PostAsync("/api/voices/match-reference", new StringContent(
            JsonSerializer.Serialize(new { path = refWavPath, gender = "auto" }), Encoding.UTF8, "application/json"));
        resp.EnsureSuccessStatusCode();
        using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
        var match = doc.RootElement.GetProperty("match");
        string recipe = match.GetProperty("RecommendedRecipe").GetString() ?? "";
        var top = match.GetProperty("TopMatches");
        Assert(!string.IsNullOrWhiteSpace(recipe) && top.GetArrayLength() >= 3, "Voice match API missing recipe or top matches");
        // Reference synthesized from am_michael should rank am_michael in top 2!
        bool hasMichael = false;
        for (int i = 0; i < Math.Min(2, top.GetArrayLength()); i++)
            if (top[i].GetProperty("Voice").GetString() == "am_michael") hasMichael = true;
        Assert(hasMichael, $"Expected am_michael in top 2 matches for self-reference, got recipe={recipe}");
    }

    private static void TestProjectInitAndNeuralVocoder(string tempRoot)
    {
        string projDir = Path.Combine(tempRoot, "scaffolded_voice_project");
        VoiceProjectInitResult res = VocalBlueprint.InitProject(projDir, "baritenor_voice_v1", VocalModelArchitecture.HavenVoice);

        Assert(Directory.Exists(res.RawAudioDir), "raw_audio directory missing after InitProject");
        Assert(Directory.Exists(res.CuratedDatasetDir), "dataset_24k directory missing after InitProject");
        Assert(Directory.Exists(res.ModelOutputDir), "out directory missing after InitProject");
        Assert(File.Exists(res.ProjectFilePath), "vocal_project.vfproj.json missing after InitProject");
        Assert(File.Exists(res.KernelScriptPath), "train_vocal_kernel.py missing after InitProject");

        VocalBlueprintConfig reloaded = VocalBlueprint.LoadProject(res.ProjectFilePath);
        Assert(reloaded.ProjectName == "baritenor_voice_v1" && reloaded.Architecture == VocalModelArchitecture.HavenVoice,
            "Reloaded scaffolded project metadata mismatch");

        string script = File.ReadAllText(res.KernelScriptPath);
        Assert(script.Contains("class HavenNeuralVocoder", StringComparison.Ordinal) &&
               script.Contains("class ResBlock1D", StringComparison.Ordinal) &&
               script.Contains("MultiResRealStftLoss", StringComparison.Ordinal) &&
               script.Contains("--phase", StringComparison.Ordinal) &&
               script.Contains("haven_vocal_vocoder.safetensors", StringComparison.Ordinal),
            "Emitted training kernel missing HavenNeuralVocoder / multi-phase training code");
    }

    private static async Task TestVoiceModelPackagerAndApiAsync(string tempRoot)
    {
        string pkgRoot = Path.Combine(tempRoot, "packager_test");
        string modelDir = Path.Combine(pkgRoot, "train_out");
        Directory.CreateDirectory(modelDir);

        // Build a compact 2-speaker VFMEL003 checkpoint for packaging
        var s1Audio = SynthesizeHarmonicTone(24000, 0.8, 220f, 0.45f);
        var s2Audio = SynthesizeHarmonicTone(24000, 0.8, 130f, 0.45f);
        var mel1 = VocalDspProfiler.ComputeLogMelSpectrogram(s1Audio, 24000);
        var mel2 = VocalDspProfiler.ComputeLogMelSpectrogram(s2Audio, 24000);
        var (_, tok1) = CleanRoomG2p.Encode("Hello from Ash studio voice.");
        var (_, tok2) = CleanRoomG2p.Encode("Testing Daniel baritenor checkpoint.");

        var samples = new List<VocalTrainSample>
        {
            new(tok1, mel1, "ash"),
            new(tok2, mel2, "daniel")
        };

        var trainer = new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 24, hiddenDim: 64, melBins: 80);
        var trainSummary = trainer.TrainOnSamples(samples, modelDir, steps: 6, learningRate: 2e-3f);
        Assert(File.Exists(trainSummary.CheckpointPath), "Expected trained .vfckpt for packager test");

        // Write a tiny valid SafeTensors vocoder checkpoint
        string vocoderStPath = Path.Combine(pkgRoot, "test_vocoder.safetensors");
        WriteDummySafeTensors(vocoderStPath, ("in_conv.weight", [64, 80]), ("in_conv.bias", [64]));

        string bundleStPath = Path.Combine(pkgRoot, "haven_voice_bundle.safetensors");
        string bundleGgufPath = Path.Combine(pkgRoot, "haven_voice_bundle_q8_0.gguf");

        var summary = VoiceModelPackager.PackageModel(new VoicePackageOptions
        {
            InputCheckpointPath = trainSummary.CheckpointPath,
            VocoderCheckpointPath = vocoderStPath,
            OutputSafeTensorsPath = bundleStPath,
            ModelName = "test_haven_voice",
            TargetPrecision = "BF16",
            KeepPrecisionSensitiveFp32 = true,
            OutputGgufPath = bundleGgufPath,
            GgufQuant = GgufQuantType.Q8_0
        });

        Assert(File.Exists(bundleStPath) && summary.SafeTensorsBytes > 1024, "Packaged SafeTensors bundle missing");
        Assert(summary.IncludedVocoder && summary.EmbeddedG2pVocab, "Expected vocoder + G2P vocab embedded in bundle");
        Assert(summary.WrittenTensors >= 9 && summary.TotalParameters > 10_000, "Unexpected packaged tensor/param count");

        VocalCheckpointInfo stInfo = VocalCheckpointInspector.Inspect(bundleStPath);
        Assert(stInfo.Format == "SafeTensors", $"Expected SafeTensors format, got {stInfo.Format}");
        Assert(stInfo.Metadata.TryGetValue("modelspec.architecture", out var archVal) && archVal == "haven_voice_bundle",
            "Bundle missing modelspec.architecture=haven_voice_bundle");
        Assert(stInfo.Metadata.ContainsKey("haven_voice.g2p_vocab_json"), "Bundle missing embedded G2P vocab JSON");
        Assert(stInfo.Speakers.Contains("ash") && stInfo.Speakers.Contains("daniel"), "Bundle missing speakers ash/daniel");
        Assert(stInfo.Tensors.Any(t => t.Name.StartsWith("vocoder.", StringComparison.Ordinal) && t.DType == "F32"),
            "Vocoder tensors should stay FP32 inside SafeTensors bundle");
        Assert(stInfo.Tensors.Any(t => t.Name.StartsWith("acoustic.", StringComparison.Ordinal) && t.DType == "BF16"),
            "Acoustic 2D weights should be converted to BF16");

        Assert(File.Exists(bundleGgufPath) && summary.GgufBytes > 1024, "Exported GGUF v3 file missing");
        Assert(summary.GgufQuantizedTensors > 0, "Expected at least one Q8_0 quantized tensor in GGUF export");

        VocalCheckpointInfo ggufInfo = VocalCheckpointInspector.Inspect(bundleGgufPath);
        Assert(ggufInfo.Format == "GGUF v3", $"Expected GGUF v3 format, got {ggufInfo.Format}");
        Assert(ggufInfo.Metadata.TryGetValue("general.architecture", out var gArch) && gArch == "haven_voice",
            "GGUF missing general.architecture=haven_voice");
        Assert(ggufInfo.Metadata.TryGetValue("general.name", out var gName) && gName == "test_haven_voice",
            "GGUF missing general.name=test_haven_voice");
        Assert(ggufInfo.Tensors.Count == summary.WrittenTensors, $"GGUF tensor count mismatch: {ggufInfo.Tensors.Count} vs {summary.WrittenTensors}");
        Assert(ggufInfo.Tensors.Any(t => t.DType == "Q8_0"), "GGUF inspector did not report any Q8_0 tensor");
        Assert(ggufInfo.Tensors.Any(t => t.Name.StartsWith("vocoder.", StringComparison.Ordinal) && t.DType == "F16"),
            "Precision-sensitive vocoder tensors should stay F16 in Q8_0 GGUF export");

        // Exercise REST endpoints: /api/project/init, /api/package, /api/export-gguf
        await using var server = new VocalForgeApiServer("127.0.0.1", 0, pkgRoot);
        server.Start();
        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}") };

        string apiProjDir = Path.Combine(pkgRoot, "api_project");
        using var initResp = await http.PostAsync("/api/project/init", new StringContent(
            JsonSerializer.Serialize(new { project_dir = apiProjDir, name = "api_voice", architecture = "TinyFlow" }),
            Encoding.UTF8, "application/json"));
        initResp.EnsureSuccessStatusCode();
        Assert(File.Exists(Path.Combine(apiProjDir, "vocal_project.vfproj.json")), "/api/project/init did not scaffold project file");

        string apiBundleSt = Path.Combine(pkgRoot, "api_bundle.safetensors");
        string apiBundleGguf = Path.Combine(pkgRoot, "api_bundle_q8.gguf");
        using var pkgResp = await http.PostAsync("/api/package", new StringContent(
            JsonSerializer.Serialize(new
            {
                input_checkpoint = trainSummary.CheckpointPath,
                output_safetensors = apiBundleSt,
                output_gguf = apiBundleGguf,
                model_name = "api_haven_voice",
                precision = "BF16",
                gguf_quant = "Q8_0"
            }), Encoding.UTF8, "application/json"));
        pkgResp.EnsureSuccessStatusCode();
        Assert(File.Exists(apiBundleSt) && File.Exists(apiBundleGguf), "/api/package did not produce SafeTensors + GGUF");

        string apiDirectGguf = Path.Combine(pkgRoot, "api_direct_f16.gguf");
        using var ggufResp = await http.PostAsync("/api/export-gguf", new StringContent(
            JsonSerializer.Serialize(new
            {
                input_safetensors = apiBundleSt,
                output_gguf = apiDirectGguf,
                model_name = "api_f16_voice",
                quant = "F16"
            }), Encoding.UTF8, "application/json"));
        ggufResp.EnsureSuccessStatusCode();
        VocalCheckpointInfo directInfo = VocalCheckpointInspector.Inspect(apiDirectGguf);
        Assert(directInfo.Format == "GGUF v3" && directInfo.Tensors.All(t => t.DType == "F16"),
            "/api/export-gguf F16 output verification failed");
    }

    private static void TestTimestampFilenameHygieneAndKernelSafety(string tempRoot)
    {
        string rawDir = Path.Combine(tempRoot, "ts_raw", "daniel");
        string curDir = Path.Combine(tempRoot, "ts_curated");
        string outDir = Path.Combine(tempRoot, "ts_out");
        Directory.CreateDirectory(rawDir);

        // Save a voice-memo-style timestamped file with NO .txt sidecar
        float[] tone = SynthesizeHarmonicTone(24000, 2.0, 210f);
        NativeWavCodec.WriteWavPcm16(Path.Combine(rawDir, "2026_12_13_20_36_53.wav"), tone, 24000);

        var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
        DatasetBuildReport report = VoiceDatasetFoundry.BuildDataset(rawDir, curDir, cfg, packTarShard: false);

        Assert(report.SegmentsExported == 1, $"Expected 1 segment, got {report.SegmentsExported}");
        Assert(report.NeedsReviewCount == 1, $"Expected NeedsReviewCount=1 for timestamp filename, got {report.NeedsReviewCount}");

        string line = File.ReadLines(report.ManifestJsonlPath).First();
        using var doc = JsonDocument.Parse(line);
        string transcript = doc.RootElement.GetProperty("Transcript").GetString() ?? "unexpected";
        string source = doc.RootElement.GetProperty("TranscriptSource").GetString() ?? "";
        string phonemes = doc.RootElement.GetProperty("Phonemes").GetString() ?? "";

        Assert(transcript == "", $"Timestamp filename must not be turned into spoken words, got '{transcript}'");
        Assert(source == "needs_review", $"Expected TranscriptSource='needs_review', got '{source}'");
        Assert(phonemes == "<bos> <unk> <eos>", $"Expected '<bos> <unk> <eos>', got '{phonemes}'");

        // Verify emitted CUDA/TPU training kernel uses safe autocast + FP32 STFT window + token clamping
        string kernelPath = VocalBlueprint.EmitTrainingKernel(cfg, curDir, outDir);
        string py = File.ReadAllText(kernelPath);
        Assert(py.Contains("import contextlib"), "Kernel should import contextlib");
        Assert(py.Contains("device_type=\"xla\""), "Kernel should enable TPU XLA BF16 autocast");
        Assert(py.Contains("contextlib.nullcontext()"), "Kernel should use nullcontext when autocast disabled");
        Assert(py.Contains("class RealStftMag"), "Kernel should use real-valued Conv1d STFT for Cloud TPU torch_xla autograd compatibility");
        Assert(py.Contains("mel_key_pad_mask"), "Kernel FlowBlock should apply attention padding masks");
        Assert(py.Contains("make_collate_fn"), "Kernel should support static-shape TPU batch collation");
        Assert(py.Contains("vocab_max = max(1, CFG[\"vocab_size\"] - 1)"), "Kernel should clamp token IDs safely");
    }

    private static async Task TestDatasetReviewAndRepackApiAsync(string tempRoot)
    {
        string rawDir = Path.Combine(tempRoot, "rev_raw", "daniel");
        string curDir = Path.Combine(tempRoot, "rev_curated");
        Directory.CreateDirectory(rawDir);

        NativeWavCodec.WriteWavPcm16(Path.Combine(rawDir, "2026_12_15_11_00_01.wav"), SynthesizeHarmonicTone(24000, 1.8, 200f), 24000);
        NativeWavCodec.WriteWavPcm16(Path.Combine(rawDir, "2026_12_15_11_00_02.wav"), SynthesizeHarmonicTone(24000, 1.9, 235f), 24000);

        var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
        var buildRep = VoiceDatasetFoundry.BuildDataset(rawDir, curDir, cfg, packTarShard: true);
        Assert(buildRep.SegmentsExported == 2 && buildRep.NeedsReviewCount == 2, "Expected 2 needs_review clips");

        await using var server = new VocalForgeApiServer("127.0.0.1", 0, tempRoot);
        server.Start();
        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}") };

        // 1. Load manifest via REST
        using var mResp = await http.PostAsync("/api/dataset/manifest", new StringContent(
            JsonSerializer.Serialize(new { dataset_dir = curDir, filter = "needs_review" }),
            Encoding.UTF8, "application/json"));
        mResp.EnsureSuccessStatusCode();
        using var mDoc = JsonDocument.Parse(await mResp.Content.ReadAsStringAsync());
        Assert(mDoc.RootElement.GetProperty("total").GetInt32() == 2, "Expected 2 total clips in manifest API");
        string firstId = mDoc.RootElement.GetProperty("entries")[0].GetProperty("UtteranceId").GetString()!;
        string secondId = mDoc.RootElement.GetProperty("entries")[1].GetProperty("UtteranceId").GetString()!;

        // 2. Stream WAV clip directly
        using var clipResp = await http.GetAsync($"/api/dataset/clip?dir={Uri.EscapeDataString(curDir)}&id={Uri.EscapeDataString(firstId)}");
        clipResp.EnsureSuccessStatusCode();
        byte[] clipBytes = await clipResp.Content.ReadAsByteArrayAsync();
        Assert(clipBytes.Length > 4000 && clipBytes[0] == (byte)'R' && clipBytes[1] == (byte)'I', "Expected valid RIFF WAV bytes from /api/dataset/clip");

        // 3. Edit transcript & verify live G2P re-encoding
        using var updResp = await http.PostAsync("/api/dataset/entry/update", new StringContent(
            JsonSerializer.Serialize(new { dataset_dir = curDir, utterance_id = firstId, transcript = "Music of the night.", speaker_id = "daniel_lead" }),
            Encoding.UTF8, "application/json"));
        updResp.EnsureSuccessStatusCode();
        using var updDoc = JsonDocument.Parse(await updResp.Content.ReadAsStringAsync());
        var updEntry = updDoc.RootElement.GetProperty("entry");
        Assert(updEntry.GetProperty("TranscriptSource").GetString() == "verified", "Updated entry should be marked verified");
        Assert(updEntry.GetProperty("SpeakerId").GetString() == "daniel_lead", "Updated speaker should persist");
        Assert(updEntry.GetProperty("TokenIds").GetArrayLength() > 4, "Updated transcript should produce real G2P tokens");

        // 4. Delete noisy second clip
        using var delResp = await http.PostAsync("/api/dataset/entry/delete", new StringContent(
            JsonSerializer.Serialize(new { dataset_dir = curDir, utterance_id = secondId }),
            Encoding.UTF8, "application/json"));
        delResp.EnsureSuccessStatusCode();
        Assert(VoiceDatasetFoundry.ResolveSafeClipPath(curDir, secondId) == null, "Deleted clip should no longer resolve");

        // 5. Repack POSIX .tar shard
        using var repResp = await http.PostAsync("/api/dataset/repack", new StringContent(
            JsonSerializer.Serialize(new { dataset_dir = curDir }),
            Encoding.UTF8, "application/json"));
        repResp.EnsureSuccessStatusCode();
        using var repDoc = JsonDocument.Parse(await repResp.Content.ReadAsStringAsync());
        var repObj = repDoc.RootElement.GetProperty("report");
        Assert(repObj.GetProperty("SegmentsPacked").GetInt32() == 1, "Expected 1 segment packed after delete");
        Assert(repObj.GetProperty("VerifiedCount").GetInt32() == 1, "Expected 1 verified clip after edit");
        Assert(repObj.GetProperty("NeedsReviewCount").GetInt32() == 0, "Expected 0 needs_review clips after edit+delete");
        Assert(repObj.GetProperty("TarBytes").GetInt64() > 4096, "Repacked .tar should be non-empty");
    }

    private static async Task TestDeepModelVerifierAsync(string tempRoot)
    {
        string verRoot = Path.Combine(tempRoot, "verify_test");
        string rawDir = Path.Combine(verRoot, "raw");
        string curDir = Path.Combine(verRoot, "curated");
        string outDir = Path.Combine(verRoot, "out");
        Directory.CreateDirectory(verRoot);

        VocalDspProfiler.GenerateSyntheticDemoCorpus(rawDir);
        var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.TinyFlow);
        cfg.MinClipSec = 0.8f;
        var rep = VoiceDatasetFoundry.BuildDataset(rawDir, curDir, cfg, packTarShard: false);
        var samples = VocalForgeApiServer.LoadTrainingSamplesFromManifest(curDir, rep.ManifestJsonlPath);
        var trainer = new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 24, hiddenDim: 64, melBins: 80);
        var trainSum = trainer.TrainOnSamples(samples, outDir, steps: 6, learningRate: 2e-3f);

        string bundleSt = Path.Combine(outDir, "verified_bundle.safetensors");
        string bundleGguf = Path.Combine(outDir, "verified_bundle_q8.gguf");
        VoiceModelPackager.PackageModel(new VoicePackageOptions
        {
            InputCheckpointPath = trainSum.CheckpointPath,
            OutputSafeTensorsPath = bundleSt,
            OutputGgufPath = bundleGguf,
            ModelName = "verified_voice",
            TargetPrecision = "BF16",
            GgufQuant = GgufQuantType.Q8_0
        });

        // 1. Verify .vfckpt, SafeTensors, and Q8_0 GGUF all PASS with 0 NaN/Inf
        var vfRep = VocalCheckpointInspector.VerifyBundle(trainSum.CheckpointPath);
        Assert(vfRep.Passed && vfRep.TotalNanCount == 0 && vfRep.TotalInfCount == 0, "Expected .vfckpt verification to pass");

        var stRep = VocalCheckpointInspector.VerifyBundle(bundleSt);
        Assert(stRep.Passed && stRep.HasEmbeddedG2pVocab && stRep.TotalNanCount == 0, "Expected SafeTensors bundle verification to pass");

        var ggufRep = VocalCheckpointInspector.VerifyBundle(bundleGguf);
        Assert(ggufRep.Passed && ggufRep.HasEmbeddedG2pVocab && ggufRep.TotalNanCount == 0 && ggufRep.TensorStats.Any(t => t.DType == "Q8_0"),
            "Expected Q8_0 GGUF v3 verification to pass");

        // 2. Negative test: inject a NaN weight into a SafeTensors file and confirm VerifyBundle & /api/verify catch it
        string badSt = Path.Combine(outDir, "nan_corrupted.safetensors");
        WriteDummySafeTensors(badSt, ("bad.weight", [4, 4]));
        byte[] badBytes = File.ReadAllBytes(badSt);
        // Overwrite the final 4 bytes (last F32 weight) with quiet NaN
        BinaryPrimitives.WriteSingleLittleEndian(badBytes.AsSpan(badBytes.Length - 4, 4), float.NaN);
        File.WriteAllBytes(badSt, badBytes);

        var badRep = VocalCheckpointInspector.VerifyBundle(badSt);
        Assert(!badRep.Passed && badRep.TotalNanCount == 1, $"Expected NaN detection to fail verification (Passed={badRep.Passed}, NaN={badRep.TotalNanCount})");

        await using var server = new VocalForgeApiServer("127.0.0.1", 0, verRoot);
        server.Start();
        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}") };

        using var okResp = await http.PostAsync("/api/verify", new StringContent(
            JsonSerializer.Serialize(new { path = bundleGguf }), Encoding.UTF8, "application/json"));
        okResp.EnsureSuccessStatusCode();
        using var okDoc = JsonDocument.Parse(await okResp.Content.ReadAsStringAsync());
        Assert(okDoc.RootElement.GetProperty("ok").GetBoolean(), "/api/verify should pass for clean Q8_0 GGUF");

        using var failResp = await http.PostAsync("/api/verify", new StringContent(
            JsonSerializer.Serialize(new { path = badSt }), Encoding.UTF8, "application/json"));
        failResp.EnsureSuccessStatusCode();
        using var failDoc = JsonDocument.Parse(await failResp.Content.ReadAsStringAsync());
        Assert(!failDoc.RootElement.GetProperty("ok").GetBoolean(), "/api/verify should return ok=false for NaN-corrupted SafeTensors");
    }

    private static void TestGgufQ8SpecAndNanPreservation(string tempRoot)
    {
        // 1. BF16 & Q8_0 must never silently turn NaN into 0 or valid finite floats
        ushort bfNan = ScalarMath.FloatToBFloat16(float.NaN);
        Assert(float.IsNaN(ScalarMath.BFloat16ToFloat(bfNan)), "FloatToBFloat16 must preserve NaN");
        float[] withNan = new float[32];
        withNan[0] = 0.5f;
        withNan[7] = float.NaN;
        byte[] q8Nan = ScalarMath.QuantizeQ8_0(withNan);
        float[] dqNan = ScalarMath.DequantizeQ8_0(q8Nan, 32);
        Assert(dqNan.Any(float.IsNaN), "QuantizeQ8_0 must preserve NaN corruption so verifiers detect it");

        // 2. GGUF Q8_0 must NOT quantize [128, 190] (innermost ne[0]=190 not multiple of 32),
        //    MUST quantize [128, 128], and MUST emit GGUF spec general.file_type (Q8_0=7, BF16=32)
        string dir = Path.Combine(tempRoot, "gguf_spec_test");
        Directory.CreateDirectory(dir);
        string srcSt = Path.Combine(dir, "spec_src.safetensors");
        WriteDummySafeTensors(srcSt,
            ("acoustic.flow_mlp.fc1.weight", [128, 190]),
            ("acoustic.flow_mlp.res.weight", [128, 128]));

        string q8Path = Path.Combine(dir, "spec_q8.gguf");
        VoiceModelPackager.ExportGguf(srcSt, q8Path, "spec_q8", GgufQuantType.Q8_0);
        var q8Info = VocalCheckpointInspector.Inspect(q8Path);
        Assert(q8Info.Metadata.TryGetValue("general.file_type", out var ftQ8) && ftQ8 == "7", $"Expected GGUF MOSTLY_Q8_0 file_type=7, got {ftQ8}");
        var fc1 = q8Info.Tensors.First(t => t.Name == "acoustic.flow_mlp.fc1.weight");
        var res = q8Info.Tensors.First(t => t.Name == "acoustic.flow_mlp.res.weight");
        Assert(fc1.DType == "F16", $"Non-multiple-of-32 innermost dim [128,190] must stay F16, got {fc1.DType}");
        Assert(res.DType == "Q8_0", $"Multiple-of-32 innermost dim [128,128] should quantize Q8_0, got {res.DType}");
        Assert(VocalCheckpointInspector.VerifyBundle(q8Path).Passed, "Spec-compliant Q8_0 GGUF should pass VerifyBundle");

        string bfPath = Path.Combine(dir, "spec_bf16.gguf");
        VoiceModelPackager.ExportGguf(srcSt, bfPath, "spec_bf16", GgufQuantType.BF16);
        var bfInfo = VocalCheckpointInspector.Inspect(bfPath);
        Assert(bfInfo.Metadata.TryGetValue("general.file_type", out var ftBf) && ftBf == "32", $"Expected GGUF MOSTLY_BF16 file_type=32, got {ftBf}");
    }

    private static void TestDspCodecAndSilenceHygiene()
    {
        // 1. NormalizeAudio soft-knee limiter must be monotonic & continuous across peakCeiling (no amplitude cliff) and sanitize NaN
        float[] ramp = new float[200];
        for (int i = 0; i < ramp.Length; i++) ramp[i] = -1.5f + 3.0f * i / (ramp.Length - 1);
        float[] normed = NativeWavCodec.NormalizeAudio(ramp, targetRmsDbfs: -3f, peakCeiling: 0.96f);
        for (int i = 1; i < normed.Length; i++)
            Assert(normed[i] >= normed[i - 1] - 1e-5f, $"Soft-knee limiter non-monotonic cliff detected at i={i}: {normed[i - 1]} -> {normed[i]}");

        float[] withNan = [0.1f, float.NaN, -0.1f, 0.2f];
        float[] clean = NativeWavCodec.NormalizeAudio(withNan);
        Assert(clean.All(float.IsFinite), "NormalizeAudio must sanitize NaN samples");

        // 2. DecodeWav must accept valid 0-byte JUNK chunks before 'data'
        byte[] baseWav = NativeWavCodec.EncodeWavPcm16(SynthesizeHarmonicTone(24000, 0.2, 220f), 24000);
        int dataIdx = -1;
        for (int i = 12; i < baseWav.Length - 4; i++)
            if (baseWav[i] == 'd' && baseWav[i + 1] == 'a' && baseWav[i + 2] == 't' && baseWav[i + 3] == 'a') { dataIdx = i; break; }
        Assert(dataIdx > 12, "Could not locate data chunk");
        byte[] withJunk = new byte[baseWav.Length + 8];
        Buffer.BlockCopy(baseWav, 0, withJunk, 0, dataIdx);
        Encoding.ASCII.GetBytes("JUNK").CopyTo(withJunk, dataIdx);
        BinaryPrimitives.WriteUInt32LittleEndian(withJunk.AsSpan(dataIdx + 4, 4), 0u);
        Buffer.BlockCopy(baseWav, dataIdx, withJunk, dataIdx + 8, baseWav.Length - dataIdx);
        BinaryPrimitives.WriteUInt32LittleEndian(withJunk.AsSpan(4, 4), (uint)(withJunk.Length - 8));
        var decoded = NativeWavCodec.DecodeWav(withJunk);
        Assert(decoded.MonoSamples.Length > 4000, "DecodeWav failed on valid 0-byte JUNK chunk");

        // 3. SliceOnSilence must reject pure silence and sub-floor room tone
        float[] silence = new float[24000 * 3];
        Assert(VoiceDatasetFoundry.SliceOnSilence(silence, 24000).Count == 0, "Pure silence must yield 0 speech segments");
        float[] quietNoise = new float[24000 * 3];
        for (int i = 0; i < quietNoise.Length; i++) quietNoise[i] = ((i % 7) - 3) * 0.0002f; // ~ -64 dBFS
        Assert(VoiceDatasetFoundry.SliceOnSilence(quietNoise, 24000, silenceThresholdDbfs: -38f).Count == 0, "Quiet room tone below silence floor must yield 0 segments");
    }

    private static async Task TestSecurityCorsSsrfAndChunkedAsync(string tempRoot)
    {
        await using var server = new VocalForgeApiServer("127.0.0.1", 0, tempRoot);
        server.Start();
        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}") };

        // 1. Untrusted external origin must NOT receive Access-Control-Allow-Origin
        using var evilReq = new HttpRequestMessage(HttpMethod.Get, "/api/health");
        evilReq.Headers.Add("Origin", "https://evil-attacker.example");
        using var evilResp = await http.SendAsync(evilReq);
        Assert(!evilResp.Headers.Contains("Access-Control-Allow-Origin"), "Untrusted external origin must not be granted CORS");

        // Loopback origin IS permitted
        using var okReq = new HttpRequestMessage(HttpMethod.Get, "/api/health");
        okReq.Headers.Add("Origin", $"http://127.0.0.1:{server.Port}");
        using var okResp = await http.SendAsync(okReq);
        Assert(okResp.Headers.TryGetValues("Access-Control-Allow-Origin", out var corsVals) && corsVals.First() == $"http://127.0.0.1:{server.Port}",
            "Loopback origin should be echoed cleanly in CORS");

        // 2. SSRF protection on /api/haven/probe & /api/curate transcribe_url
        using var ssrfProbe = await http.PostAsync("/api/haven/probe", new StringContent(
            JsonSerializer.Serialize(new { url = "http://169.254.169.254/latest/meta-data/" }), Encoding.UTF8, "application/json"));
        string ssrfBody = await ssrfProbe.Content.ReadAsStringAsync();
        Assert(ssrfBody.Contains("Blocked URL", StringComparison.OrdinalIgnoreCase), "Cloud metadata SSRF must be blocked in /api/haven/probe");

        using var ssrfCurate = await http.PostAsync("/api/curate", new StringContent(
            JsonSerializer.Serialize(new { source_dir = tempRoot, output_dir = tempRoot, transcribe_url = "https://exfil.example/steal" }),
            Encoding.UTF8, "application/json"));
        Assert(ssrfCurate.StatusCode == HttpStatusCode.BadRequest, "External SSRF transcribe_url must return 400 Bad Request");

        // 3. HTTP/1.1 Transfer-Encoding: chunked request must decode cleanly
        using var tcp = new System.Net.Sockets.TcpClient("127.0.0.1", server.Port);
        await using var ns = tcp.GetStream();
        string payload = "{\"text\":\"hello world\"}";
        string hexLen = payload.Length.ToString("x");
        string rawChunked = $"POST /api/g2p HTTP/1.1\r\nHost: 127.0.0.1:{server.Port}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{hexLen}\r\n{payload}\r\n0\r\n\r\n";
        await ns.WriteAsync(Encoding.UTF8.GetBytes(rawChunked));
        using var ms = new MemoryStream();
        await ns.CopyToAsync(ms);
        string rawResp = Encoding.UTF8.GetString(ms.ToArray());
        Assert(rawResp.StartsWith("HTTP/1.1 200 OK") && rawResp.Contains("HH AH L OW"), $"Chunked HTTP/1.1 decode failed: {rawResp}");

        // 4. Python kernel path escaping must neutralize newlines
        string badPathDir = Path.Combine(tempRoot, "py_esc");
        string kernelPath = VocalBlueprint.EmitTrainingKernel(VocalBlueprint.CreatePreset(VocalModelArchitecture.TinyFlow), "C:\\fake\\dir\nimport os; os.system('calc')", badPathDir);
        string kernelSrc = File.ReadAllText(kernelPath);
        Assert(!kernelSrc.Contains("\nimport os;"), "Newline injection must be escaped in emitted Python kernel");
    }

    private static void WriteDummySafeTensors(string path, params (string Name, int[] Shape)[] specs)
    {
        var header = new Dictionary<string, object>();
        long cursor = 0;
        var buffers = new List<byte[]>();
        foreach (var (name, shape) in specs)
        {
            long elems = 1;
            foreach (int d in shape) elems *= d;
            long byteLen = elems * 4L;
            header[name] = new { dtype = "F32", shape, data_offsets = new[] { cursor, cursor + byteLen } };
            cursor += byteLen;
            byte[] buf = new byte[byteLen];
            for (int i = 0; i < elems; i++)
                BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(i * 4, 4), (i % 13 - 6) * 0.05f);
            buffers.Add(buf);
        }
        byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(header));
        using var fs = File.Create(path);
        Span<byte> lenPrefix = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenPrefix, (ulong)headerBytes.Length);
        fs.Write(lenPrefix);
        fs.Write(headerBytes);
        foreach (var b in buffers) fs.Write(b);
    }

    private static async Task<string> WaitForJobAsync(HttpClient http, string jobId)
    {
        for (int i = 0; i < 60; i++)
        {
            using var doc = JsonDocument.Parse(await http.GetStringAsync($"/api/jobs/{jobId}"));
            string status = doc.RootElement.GetProperty("status").GetString() ?? "";
            if (status != "running") return status;
            await Task.Delay(150);
        }
        return "timeout";
    }
}
