// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

namespace VocalForge.Core;

public enum VocalModelArchitecture
{
    TinyFlow,
    HavenVoice,
    SingingTimbreLora
}

public enum VocoderMode
{
    NeuralKokoro,
    ArticulatoryHybrid,
    HarmonicPlusNoise,
    FastGriffinLim
}

public enum GgufQuantType : uint
{
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    BF16 = 30
}

public sealed record WavAudioData(
    int SampleRate,
    int Channels,
    int BitsPerSample,
    int AudioFormatCode,
    float[] MonoSamples)
{
    public double DurationSeconds => SampleRate > 0 ? (double)MonoSamples.Length / SampleRate : 0.0;
}

public sealed record VocalAudioProfile(
    string? SourcePath,
    int SampleRate,
    int OriginalChannels,
    int BitsPerSample,
    double DurationSeconds,
    float PeakLinear,
    float PeakDbfs,
    float RmsDbfs,
    float DcOffset,
    int ClippedSamples,
    float EstimatedSnrDb,
    float MedianF0Hz,
    float VoicedRatio,
    float SpectralCentroidHz,
    int MelFrames,
    int MelBins,
    bool PassesHygiene,
    IReadOnlyList<string> Warnings);

public sealed record VocalRangeProfile(
    float LowestHz,
    float HighestHz,
    string LowestNote,
    string HighestNote,
    float TessituraLowHz,
    float TessituraHighHz,
    string TessituraLowNote,
    string TessituraHighNote,
    float MedianHz,
    string MedianNote,
    float SpanOctaves,
    int SustainedFrames,
    string VoiceClassification);

public sealed record VocalAuditVisualization(
    VocalAudioProfile Profile,
    float[] WaveformMin,
    float[] WaveformMax,
    float[] F0ContourHz,
    float[] EnergyContourDb,
    int MelHeatmapRows,
    int MelHeatmapCols,
    byte[] MelHeatmapBytes,
    VocalRangeProfile? VocalRange = null);

public sealed record SpeechSegment(
    int Index,
    double StartSeconds,
    double EndSeconds,
    double DurationSeconds,
    float RmsDbfs,
    float PeakLinear,
    float[] Samples);

public sealed record DatasetManifestEntry(
    string UtteranceId,
    string AudioRelativePath,
    string Transcript,
    string Phonemes,
    int[] TokenIds,
    double DurationSeconds,
    int SampleRate,
    float RmsDbfs,
    float MedianF0Hz,
    string Sha256,
    string SpeakerId = "default",
    string TranscriptSource = "sidecar",
    float VoicedRatio = 0f,
    float EstimatedSnrDb = 0f);

public sealed record RejectedAudioRecord(
    string FilePath,
    string Reason);

public sealed record DatasetBuildReport(
    string SourceDir,
    string OutputDir,
    int FilesScanned,
    int SegmentsExported,
    int DuplicateSkipped,
    int RejectedFiles,
    double TotalHours,
    string ManifestJsonlPath,
    string? TarShardPath,
    IReadOnlyList<string>? SpeakersDiscovered = null,
    IReadOnlyList<RejectedAudioRecord>? Rejections = null,
    int NeedsReviewCount = 0);

public sealed class DatasetCurateOptions
{
    public bool PackTarShard { get; set; } = true;
    public bool EnforceMinSnr { get; set; } = false;
    public float MinSnrDb { get; set; } = 12.0f;
    public float SilenceThresholdDbfs { get; set; } = -38.0f;
    public double MergeGapSec { get; set; } = 0.35;
    public string? DefaultSpeaker { get; set; }
    /// <summary>Optional Haven Server CS / Whisper transcription endpoint (e.g. http://127.0.0.1:18799/api/voice/transcribe).</summary>
    public string? TranscribeEndpointUrl { get; set; }
    public string? TranscribeApiKey { get; set; }
    /// <summary>Optional local whisper-cli executable path for offline ASR on sliced clips.</summary>
    public string? WhisperCliPath { get; set; }
    public string? WhisperModelPath { get; set; }
}

public sealed class VocalBlueprintConfig
{
    public string ProjectName { get; set; } = "haven-vocal-custom";
    public VocalModelArchitecture Architecture { get; set; } = VocalModelArchitecture.HavenVoice;
    public int SampleRate { get; set; } = 24000;
    public int MelBins { get; set; } = 80;
    public int FftSize { get; set; } = 1024;
    public int HopLength { get; set; } = 256;
    public int HiddenDim { get; set; } = 512;
    public int Layers { get; set; } = 12;
    public int Heads { get; set; } = 8;
    public int SpeakerEmbedDim { get; set; } = 192;
    public int VocabSize { get; set; } = 64;
    public int LoraRank { get; set; } = 16;
    public float LoraAlpha { get; set; } = 16.0f;
    public float LearningRate { get; set; } = 2e-4f;
    public float MinSnrDb { get; set; } = 15.0f;
    public float TargetRmsDbfs { get; set; } = -20.0f;
    public float MinClipSec { get; set; } = 1.2f;
    public float MaxClipSec { get; set; } = 12.0f;
}

public sealed record BlueprintEstimate(
    string ArchitectureName,
    long TotalParameters,
    long TrainableParameters,
    double WeightsF32Mb,
    double WeightsBf16Mb,
    double WeightsQ8Mb,
    double EstimatedTrainVramGb,
    double GflopsPerSecondAudio,
    string RecommendedTargetHardware);

public sealed record VocalTrainSample(
    int[] TokenIds,
    float[][] LogMelFrames,
    string SpeakerId = "default",
    float[]? F0ContourHz = null,
    float[]? EnergyContourDb = null);

public sealed record VocalTrainMetrics(
    int Step,
    int TotalSteps,
    float FlowLoss,
    float MelReconMae,
    float LearningRate,
    double StepTimeMs);

public sealed record VocalTrainSummary(
    int StepsCompleted,
    float InitialLoss,
    float FinalLoss,
    float BestLoss,
    string CheckpointPath,
    string SafeTensorsPath,
    string? PreviewWavPath,
    IReadOnlyList<string>? Speakers = null,
    int FormatVersion = 2);

public sealed class VocalSynthOptions
{
    public string SpeakerId { get; set; } = "default";
    /// <summary>Target mel frame count; <= 0 auto-computes natural duration from phoneme weights &amp; Speed.</summary>
    public int Frames { get; set; } = 0;
    public float Speed { get; set; } = 1.0f;
    public float PitchShiftSemitones { get; set; } = 0.0f;
    public float FormantShiftSemitones { get; set; } = 0.0f;
    public float VibratoDepthSemitones { get; set; } = 0.14f;
    public float VibratoRateHz { get; set; } = 5.5f;
    public float TargetF0Hz { get; set; } = 0.0f;
    public float CfgScale { get; set; } = 1.6f;
    public bool UseHeunOde { get; set; } = true;
    public bool ApplyMastering { get; set; } = true;
    /// <summary>Optional musical melody score, e.g. "C4:0.4 D4:0.4 E4:0.6 G4:0.8".</summary>
    public string? MelodyScore { get; set; }
    /// <summary>Optional reference speaker .wav path for instant spectral tilt &amp; F0 timbre adaptation.</summary>
    public string? ReferenceWavPath { get; set; }
    public float ReferenceTimbreBlend { get; set; } = 0.55f;
    public int OdeSteps { get; set; } = 14;
    public int GriffinLimIterations { get; set; } = 28;
    public VocoderMode Vocoder { get; set; } = VocoderMode.NeuralKokoro;
    public int Seed { get; set; } = 777;
}

public sealed record SpeakerReferenceProfile(
    string? SourcePath,
    float MedianF0Hz,
    float VoicedRatio,
    float[] MelMean,
    float[] MelStd);

public sealed class VoiceConversionOptions
{
    public float PitchShiftSemitones { get; set; } = 0.0f;
    public float FormantShiftSemitones { get; set; } = 0.0f;
    public float VibratoDepthSemitones { get; set; } = 0.0f;
    public float VibratoRateHz { get; set; } = 5.5f;
    public float TimbreBlend { get; set; } = 0.55f;
    public int GriffinLimIterations { get; set; } = 18;
    public VocoderMode Vocoder { get; set; } = VocoderMode.HarmonicPlusNoise;
    public bool ApplyMastering { get; set; } = true;
}

public sealed record VoiceConversionResult(
    float[] Audio,
    float[][] LogMel,
    float[] F0ContourHz,
    float SourceMedianF0Hz,
    float OutputMedianF0Hz,
    double DurationSeconds);

public sealed record HavenProbeResult(
    string Url,
    bool Reachable,
    int StatusCode,
    double LatencyMs,
    string Summary);

public sealed record VocalCheckpointTensorInfo(
    string Name,
    string DType,
    int[] Shape,
    long ByteLength,
    long DataOffset = 0);

public sealed record CustomVoicePreset(
    string Name,
    string Recipe,
    float Speed = 1.0f,
    float PitchSemitones = 0.0f,
    float FormantSemitones = 0.0f,
    string Notes = "",
    DateTime? UpdatedUtc = null);

public sealed record VoiceMatchCandidate(
    string Voice,
    float Similarity,
    float MedianF0Hz,
    float CentroidHz);

public sealed record VoiceMatchResult(
    string ReferenceName,
    float ReferenceF0Hz,
    float ReferenceCentroidHz,
    VocalRangeProfile? VocalRange,
    string RecommendedRecipe,
    float RecommendedPitchSemitones,
    float RecommendedFormantSemitones,
    IReadOnlyList<VoiceMatchCandidate> TopMatches);

public sealed record VocalCheckpointInfo(
    string FilePath,
    string Format,
    long FileSizeBytes,
    string Sha256,
    int VocabSize,
    int CondDim,
    int HiddenDim,
    int MelBins,
    int SpeakerDim,
    long TotalParameters,
    IReadOnlyList<string> Speakers,
    IReadOnlyList<VocalCheckpointTensorInfo> Tensors,
    IReadOnlyDictionary<string, string> Metadata,
    long TensorDataBaseOffset = 0);

public sealed record VoiceProjectInitResult(
    string ProjectDir,
    string ProjectFilePath,
    VocalBlueprintConfig Config,
    string RawAudioDir,
    string CuratedDatasetDir,
    string ModelOutputDir,
    string KernelScriptPath);

public sealed class VoicePackageOptions
{
    public required string InputCheckpointPath { get; init; }
    public required string OutputSafeTensorsPath { get; init; }
    public string? ModelName { get; set; }
    public string? ProjectConfigPath { get; set; }
    public string? VocoderCheckpointPath { get; set; }
    public string TargetPrecision { get; set; } = "BF16";
    public bool KeepPrecisionSensitiveFp32 { get; set; } = true;
    public string? OutputGgufPath { get; set; }
    public GgufQuantType GgufQuant { get; set; } = GgufQuantType.Q8_0;
}

public sealed record VoicePackageSummary(
    string SafeTensorsPath,
    long SafeTensorsBytes,
    int WrittenTensors,
    long TotalParameters,
    bool EmbeddedG2pVocab,
    bool IncludedVocoder,
    string TargetPrecision,
    string? GgufPath = null,
    long GgufBytes = 0,
    int GgufQuantizedTensors = 0,
    string? GgufQuant = null);

public sealed record DatasetRepackReport(
    string DatasetDir,
    int SegmentsPacked,
    int VerifiedCount,
    int NeedsReviewCount,
    double TotalMinutes,
    string TarShardPath,
    long TarBytes);

public sealed record VerifiedTensorStat(
    string Name,
    string DType,
    int[] Shape,
    long Elements,
    float Min,
    float Max,
    float Rms,
    int NanCount,
    int InfCount,
    bool AllZero);

public sealed record VoiceModelVerificationReport(
    string FilePath,
    string Format,
    long FileSizeBytes,
    string Sha256,
    bool Passed,
    int TensorCount,
    long TotalParameters,
    int TotalNanCount,
    int TotalInfCount,
    int DegenerateZeroTensors,
    bool HasEmbeddedG2pVocab,
    IReadOnlyList<string> Speakers,
    IReadOnlyList<string> Checks,
    IReadOnlyList<string> Warnings,
    IReadOnlyList<string> Errors,
    IReadOnlyList<VerifiedTensorStat> TensorStats);
