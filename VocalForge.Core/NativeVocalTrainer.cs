// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Buffers.Binary;
using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace VocalForge.Core;

/// <summary>
/// 100% zero-Python native .NET 10 clean-room Time-Aligned Rectified Flow acoustic trainer
/// (VFMEL003 2-layer residual SIMD MLP + AdamW + Classifier-Free Guidance + 2nd-order Heun ODE sampler,
/// with full VFMEL002 &amp; legacy VFMEL001 backward compatibility), SafeTensors exporter,
/// reference-voice timbre adaptation, musical melody singing, and HNM / Fast Griffin-Lim synthesizer.
/// </summary>
public sealed class NativeVocalTrainer
{
    public const string MagicHeaderV1 = "VFMEL001";
    public const string MagicHeaderV2 = "VFMEL002";
    public const string MagicHeaderV3 = "VFMEL003";
    public const string MagicHeader = MagicHeaderV3;

    private const int TimeDim = 16;
    private const int ProsodyDim = 6;
    private const int MaxSpeakersDefault = 32;

    public int FormatVersion { get; private set; } = 3;
    public int VocabSize { get; }
    public int CondDim { get; }
    public int SpeakerDim { get; }
    public int MaxSpeakers { get; }
    public int HiddenDim { get; }
    public int MelBins { get; }
    public int InputDim => FormatVersion == 1
        ? MelBins + CondDim + TimeDim
        : MelBins + CondDim * 3 + SpeakerDim + ProsodyDim + TimeDim;

    // Weights stored row-major by output neuron for contiguous Vector<float> SIMD Dot & Axpy
    public float[] TokenEmbed { get; }   // [VocabSize * CondDim]
    public float[] SpeakerEmbed { get; } // [MaxSpeakers * SpeakerDim]
    public float[] W1 { get; }           // [HiddenDim * InputDim]
    public float[] B1 { get; }           // [HiddenDim]
    public float[] WRes { get; }         // [HiddenDim * HiddenDim] (active in VFMEL003+)
    public float[] BRes { get; }         // [HiddenDim] (active in VFMEL003+)
    public float[] W2 { get; }           // [MelBins * HiddenDim]
    public float[] B2 { get; }           // [MelBins]

    public float[] EmaTok { get; }
    public float[] EmaSpk { get; }
    public float[] EmaW1 { get; }
    public float[] EmaB1 { get; }
    public float[] EmaWRes { get; }
    public float[] EmaBRes { get; }
    public float[] EmaW2 { get; }
    public float[] EmaB2 { get; }

    private readonly List<string> _speakers = ["default"];
    private readonly Dictionary<string, float> _speakerMedianF0 = new(StringComparer.OrdinalIgnoreCase) { ["default"] = 180f };

    public IReadOnlyList<string> Speakers => _speakers;

    public NativeVocalTrainer(
        int vocabSize = 49,
        int condDim = 24,
        int hiddenDim = 128,
        int melBins = 80,
        int seed = 2026,
        int speakerDim = 16,
        int maxSpeakers = MaxSpeakersDefault,
        int formatVersion = 3)
    {
        FormatVersion = formatVersion is 1 or 2 ? formatVersion : 3;
        VocabSize = Math.Max(4, vocabSize);
        CondDim = Math.Max(4, condDim);
        SpeakerDim = FormatVersion == 1 ? 0 : Math.Max(4, speakerDim);
        MaxSpeakers = FormatVersion == 1 ? 1 : Math.Max(1, maxSpeakers);
        HiddenDim = Math.Max(8, hiddenDim);
        MelBins = Math.Max(8, melBins);

        TokenEmbed = new float[VocabSize * CondDim];
        SpeakerEmbed = new float[Math.Max(1, MaxSpeakers * Math.Max(1, SpeakerDim))];
        W1 = new float[HiddenDim * InputDim];
        B1 = new float[HiddenDim];
        WRes = FormatVersion >= 3 ? new float[HiddenDim * HiddenDim] : Array.Empty<float>();
        BRes = FormatVersion >= 3 ? new float[HiddenDim] : Array.Empty<float>();
        W2 = new float[MelBins * HiddenDim];
        B2 = new float[MelBins];

        var rng = new Random(seed);
        InitNormal(TokenEmbed, rng, 0.08f);
        InitNormal(SpeakerEmbed, rng, 0.08f);
        InitNormal(W1, rng, MathF.Sqrt(2.0f / InputDim));
        if (FormatVersion >= 3)
            InitNormal(WRes, rng, MathF.Sqrt(1.0f / HiddenDim) * 0.5f); // small residual init keeps early flow smooth
        InitNormal(W2, rng, 0.04f);

        EmaTok = (float[])TokenEmbed.Clone();
        EmaSpk = (float[])SpeakerEmbed.Clone();
        EmaW1 = (float[])W1.Clone();
        EmaB1 = (float[])B1.Clone();
        EmaWRes = (float[])WRes.Clone();
        EmaBRes = (float[])BRes.Clone();
        EmaW2 = (float[])W2.Clone();
        EmaB2 = (float[])B2.Clone();
    }

    public int FindSpeakerIndex(string? speakerId)
    {
        if (string.IsNullOrWhiteSpace(speakerId)) return 0;
        string key = speakerId.Trim();
        for (int i = 0; i < _speakers.Count; i++)
        {
            if (_speakers[i].Equals(key, StringComparison.OrdinalIgnoreCase))
                return i;
        }
        return 0;
    }

    public int ResolveOrRegisterSpeaker(string? speakerId, float? observedF0Hz = null)
    {
        string key = string.IsNullOrWhiteSpace(speakerId) ? "default" : speakerId.Trim();
        int idx = _speakers.FindIndex(s => s.Equals(key, StringComparison.OrdinalIgnoreCase));
        if (idx < 0)
        {
            if (_speakers.Count < MaxSpeakers)
            {
                idx = _speakers.Count;
                _speakers.Add(key);
            }
            else
            {
                idx = 0;
            }
        }
        if (observedF0Hz is > 55f and < 700f)
        {
            if (_speakerMedianF0.TryGetValue(key, out float prev))
                _speakerMedianF0[key] = prev * 0.8f + observedF0Hz.Value * 0.2f;
            else
                _speakerMedianF0[key] = observedF0Hz.Value;
        }
        return idx;
    }

    public float GetSpeakerMedianF0(string? speakerId)
    {
        string key = string.IsNullOrWhiteSpace(speakerId) ? "default" : speakerId.Trim();
        return _speakerMedianF0.TryGetValue(key, out float hz) && hz > 50f ? hz : 180f;
    }

    public long TotalParameters =>
        TokenEmbed.LongLength +
        (FormatVersion >= 2 ? SpeakerEmbed.LongLength : 0L) +
        W1.LongLength + B1.LongLength +
        (FormatVersion >= 3 ? WRes.LongLength + BRes.LongLength : 0L) +
        W2.LongLength + B2.LongLength;

    private static void InitNormal(float[] dst, Random rng, float std)
    {
        for (int i = 0; i < dst.Length; i++)
        {
            double u1 = Math.Max(1e-7, rng.NextDouble());
            double u2 = rng.NextDouble();
            double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            dst[i] = (float)(z * std);
        }
    }

    private static void FillTimeFeatures(float t, Span<float> dst)
    {
        for (int i = 0; i < TimeDim / 2; i++)
        {
            float freq = MathF.Pow(2f, i) * MathF.PI;
            dst[2 * i] = MathF.Sin(t * freq);
            dst[2 * i + 1] = MathF.Cos(t * freq);
        }
    }

    private static float NormalizeLogF0(float f0Hz) =>
        f0Hz > 30f ? Math.Clamp(MathF.Log2(f0Hz / 180f) / 2.0f, -1.5f, 1.5f) : 0f;

    private static float NormalizeEnergyDb(float energyDb) =>
        Math.Clamp((energyDb + 35f) / 35f, -1.5f, 1.5f);

    private void BuildFrameInputV2(
        ReadOnlySpan<float> xt,
        int prevTok,
        int curTok,
        int nextTok,
        int speakerIdx,
        float phonemeProg,
        float frameNormPos,
        float f0Hz,
        float voiced,
        float energyDb,
        float t,
        Span<float> inputBuf,
        bool useEma,
        bool dropConditioning = false)
    {
        float[] tok = useEma ? EmaTok : TokenEmbed;
        float[] spk = useEma ? EmaSpk : SpeakerEmbed;

        int offset = 0;
        xt.CopyTo(inputBuf[..MelBins]);
        offset += MelBins;

        int condTotal = CondDim * 3 + SpeakerDim;
        if (dropConditioning)
        {
            inputBuf.Slice(offset, condTotal).Clear();
            offset += condTotal;
        }
        else
        {
            int pId = Math.Clamp(prevTok, 0, VocabSize - 1);
            int cId = Math.Clamp(curTok, 0, VocabSize - 1);
            int nId = Math.Clamp(nextTok, 0, VocabSize - 1);

            tok.AsSpan(pId * CondDim, CondDim).CopyTo(inputBuf.Slice(offset, CondDim));
            offset += CondDim;
            tok.AsSpan(cId * CondDim, CondDim).CopyTo(inputBuf.Slice(offset, CondDim));
            offset += CondDim;
            tok.AsSpan(nId * CondDim, CondDim).CopyTo(inputBuf.Slice(offset, CondDim));
            offset += CondDim;

            int sId = Math.Clamp(speakerIdx, 0, MaxSpeakers - 1);
            spk.AsSpan(sId * SpeakerDim, SpeakerDim).CopyTo(inputBuf.Slice(offset, SpeakerDim));
            offset += SpeakerDim;
        }

        // Prosody & temporal envelope features
        inputBuf[offset++] = phonemeProg * 2f - 1f;
        inputBuf[offset++] = MathF.Sin(frameNormPos * MathF.PI);
        inputBuf[offset++] = MathF.Cos(frameNormPos * MathF.PI);
        inputBuf[offset++] = NormalizeLogF0(f0Hz);
        inputBuf[offset++] = voiced * 2f - 1f;
        inputBuf[offset++] = NormalizeEnergyDb(energyDb);

        FillTimeFeatures(t, inputBuf.Slice(offset, TimeDim));
    }

    private void BuildFrameInputV1(
        ReadOnlySpan<float> xt,
        ReadOnlySpan<int> tokenIds,
        float t,
        Span<float> inputBuf,
        bool useEma)
    {
        float[] tok = useEma ? EmaTok : TokenEmbed;
        xt.CopyTo(inputBuf[..MelBins]);
        var condSlice = inputBuf.Slice(MelBins, CondDim);
        condSlice.Clear();
        if (!tokenIds.IsEmpty)
        {
            float inv = 1f / tokenIds.Length;
            for (int k = 0; k < tokenIds.Length; k++)
            {
                int tid = Math.Clamp(tokenIds[k], 0, VocabSize - 1);
                ScalarMath.Axpy(condSlice, tok.AsSpan(tid * CondDim, CondDim), inv);
            }
        }
        FillTimeFeatures(t, inputBuf.Slice(MelBins + CondDim, TimeDim));
    }

    private void ForwardMlp(
        ReadOnlySpan<float> inputBuf,
        Span<float> h1Pre,
        Span<float> h1Act,
        Span<float> h2Pre,
        Span<float> h2Act,
        Span<float> velOut,
        bool useEma)
    {
        float[] w1 = useEma ? EmaW1 : W1;
        float[] b1 = useEma ? EmaB1 : B1;
        float[] w2 = useEma ? EmaW2 : W2;
        float[] b2 = useEma ? EmaB2 : B2;

        for (int h = 0; h < HiddenDim; h++)
        {
            float acc = b1[h] + ScalarMath.Dot(inputBuf, w1.AsSpan(h * InputDim, InputDim));
            h1Pre[h] = acc;
            float sig = 1f / (1f + MathF.Exp(-Math.Clamp(acc, -20f, 20f)));
            h1Act[h] = acc * sig;
        }

        ReadOnlySpan<float> finalHidden;
        if (FormatVersion >= 3)
        {
            float[] wRes = useEma ? EmaWRes : WRes;
            float[] bRes = useEma ? EmaBRes : BRes;
            for (int h = 0; h < HiddenDim; h++)
            {
                float acc = bRes[h] + ScalarMath.Dot(h1Act, wRes.AsSpan(h * HiddenDim, HiddenDim));
                h2Pre[h] = acc;
                float sig = 1f / (1f + MathF.Exp(-Math.Clamp(acc, -20f, 20f)));
                h2Act[h] = h1Act[h] + acc * sig; // Residual skip connection
            }
            finalHidden = h2Act;
        }
        else
        {
            finalHidden = h1Act;
        }

        for (int m = 0; m < MelBins; m++)
        {
            velOut[m] = b2[m] + ScalarMath.Dot(finalHidden, w2.AsSpan(m * HiddenDim, HiddenDim));
        }
    }

    /// <summary>
    /// Backwards-compatible training entry point over (TokenIds, LogMelFrames) tuples.
    /// </summary>
    public VocalTrainSummary TrainOnMelFrames(
        IReadOnlyList<(int[] TokenIds, float[][] LogMelFrames)> corpus,
        string outputDir,
        int steps = 80,
        float learningRate = 3e-3f,
        Action<VocalTrainMetrics>? onStep = null,
        CancellationToken ct = default)
    {
        var samples = corpus.Select(x => new VocalTrainSample(x.TokenIds, x.LogMelFrames)).ToList();
        return TrainOnSamples(samples, outputDir, steps, learningRate, onStep, ct);
    }

    /// <summary>
    /// Trains time-aligned, speaker- and F0-conditioned Rectified Flow velocity matching natively in .NET 10
    /// using SIMD Vector&lt;float&gt; inner loops, 2-layer Residual MLP (VFMEL003), CFG conditioning dropout,
    /// AdamW + warmup/cosine LR, EMA weights, and SafeTensors export.
    /// </summary>
    public VocalTrainSummary TrainOnSamples(
        IReadOnlyList<VocalTrainSample> corpus,
        string outputDir,
        int steps = 80,
        float learningRate = 3e-3f,
        Action<VocalTrainMetrics>? onStep = null,
        CancellationToken ct = default)
    {
        if (corpus.Count == 0)
            throw new ArgumentException("Training corpus must contain at least one utterance.");

        Directory.CreateDirectory(outputDir);
        var rng = new Random(42);

        var prepared = new List<(
            int SpeakerIdx,
            float[][] Mel,
            int[] PrevTok,
            int[] CurTok,
            int[] NextTok,
            float[] Prog,
            float[] Voiced,
            float[] F0,
            float[] Energy,
            int[] RawTokens)>(corpus.Count);

        foreach (var s in corpus)
        {
            if (s.LogMelFrames.Length == 0) continue;
            int nFrames = s.LogMelFrames.Length;
            float medF0 = 0f;
            if (s.F0ContourHz is { Length: > 0 })
            {
                var voicedVals = s.F0ContourHz.Where(v => v > 50f).OrderBy(v => v).ToArray();
                if (voicedVals.Length > 0) medF0 = voicedVals[voicedVals.Length / 2];
            }
            int spkIdx = ResolveOrRegisterSpeaker(s.SpeakerId, medF0 > 50f ? medF0 : null);
            var (prev, cur, next, prog, voicedPrior) = CleanRoomG2p.BuildFrameAlignment(s.TokenIds, nFrames);

            float[] f0 = s.F0ContourHz is { Length: > 0 } ? s.F0ContourHz : new float[nFrames];
            float[] energy = s.EnergyContourDb is { Length: > 0 } ? s.EnergyContourDb : Enumerable.Repeat(-22f, nFrames).ToArray();
            if (s.F0ContourHz == null || s.F0ContourHz.Length == 0)
            {
                float baseF0 = GetSpeakerMedianF0(s.SpeakerId);
                for (int i = 0; i < nFrames; i++)
                    f0[i] = voicedPrior[i] > 0.3f ? baseF0 : 0f;
            }

            prepared.Add((spkIdx, s.LogMelFrames, prev, cur, next, prog, voicedPrior, f0, energy, s.TokenIds));
        }

        if (prepared.Count == 0)
            throw new ArgumentException("Training corpus contained no non-empty mel spectrograms.");

        float[] mW1 = new float[W1.Length], vW1 = new float[W1.Length];
        float[] mB1 = new float[B1.Length], vB1 = new float[B1.Length];
        float[] mWRes = new float[WRes.Length], vWRes = new float[WRes.Length];
        float[] mBRes = new float[BRes.Length], vBRes = new float[BRes.Length];
        float[] mW2 = new float[W2.Length], vW2 = new float[W2.Length];
        float[] mB2 = new float[B2.Length], vB2 = new float[B2.Length];
        float[] mTok = new float[TokenEmbed.Length], vTok = new float[TokenEmbed.Length];
        float[] mSpk = new float[SpeakerEmbed.Length], vSpk = new float[SpeakerEmbed.Length];

        float[] gW1 = new float[W1.Length], gB1 = new float[B1.Length];
        float[] gWRes = new float[WRes.Length], gBRes = new float[BRes.Length];
        float[] gW2 = new float[W2.Length], gB2 = new float[B2.Length];
        float[] gTok = new float[TokenEmbed.Length];
        float[] gSpk = new float[SpeakerEmbed.Length];

        float[] x0 = new float[MelBins];
        float[] xt = new float[MelBins];
        float[] targetVel = new float[MelBins];
        float[] predVel = new float[MelBins];
        float[] dOut = new float[MelBins];
        float[] inputBuf = new float[InputDim];
        float[] dInput = new float[InputDim];
        float[] h1Pre = new float[HiddenDim];
        float[] h1Act = new float[HiddenDim];
        float[] h2Pre = new float[HiddenDim];
        float[] h2Act = new float[HiddenDim];
        float[] dH2 = new float[HiddenDim];
        float[] dH1 = new float[HiddenDim];

        float initialLoss = 0f;
        float finalLoss = 0f;
        float bestLoss = float.MaxValue;
        int completedSteps = 0;
        var sw = new Stopwatch();
        int warmupSteps = Math.Max(1, Math.Min(10, steps / 8));

        for (int step = 1; step <= steps; step++)
        {
            ct.ThrowIfCancellationRequested();
            sw.Restart();

            Array.Clear(gW1); Array.Clear(gB1);
            if (FormatVersion >= 3) { Array.Clear(gWRes); Array.Clear(gBRes); }
            Array.Clear(gW2); Array.Clear(gB2);
            Array.Clear(gTok); Array.Clear(gSpk);

            var item = prepared[(step - 1) % prepared.Count];
            const int microFrames = 6;
            float stepLoss = 0f;
            float invScale = 1f / (microFrames * MelBins);

            for (int f = 0; f < microFrames; f++)
            {
                int frameIdx = rng.Next(item.Mel.Length);
                float[] x1 = item.Mel[frameIdx];

                for (int m = 0; m < MelBins; m++)
                {
                    double u1 = Math.Max(1e-7, rng.NextDouble());
                    double u2 = rng.NextDouble();
                    x0[m] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
                }

                float t = 0.02f + (float)rng.NextDouble() * 0.96f;
                for (int m = 0; m < MelBins; m++)
                {
                    xt[m] = (1f - t) * x0[m] + t * x1[m];
                    targetVel[m] = x1[m] - x0[m];
                }

                // 10% CFG unconditional dropout during VFMEL003 training
                bool dropCond = FormatVersion >= 3 && rng.NextDouble() < 0.10;

                if (FormatVersion >= 2)
                {
                    float framePos = item.Mel.Length > 1 ? (float)frameIdx / (item.Mel.Length - 1) : 0.5f;
                    float f0Val = frameIdx < item.F0.Length ? item.F0[frameIdx] : 0f;
                    float enVal = frameIdx < item.Energy.Length ? item.Energy[frameIdx] : -22f;
                    float vVal = f0Val > 30f ? 1f : item.Voiced[frameIdx];
                    BuildFrameInputV2(
                        xt,
                        item.PrevTok[frameIdx],
                        item.CurTok[frameIdx],
                        item.NextTok[frameIdx],
                        item.SpeakerIdx,
                        item.Prog[frameIdx],
                        framePos,
                        f0Val,
                        vVal,
                        enVal,
                        t,
                        inputBuf,
                        useEma: false,
                        dropConditioning: dropCond);
                }
                else
                {
                    BuildFrameInputV1(xt, item.RawTokens, t, inputBuf, useEma: false);
                }

                ForwardMlp(inputBuf, h1Pre, h1Act, h2Pre, h2Act, predVel, useEma: false);

                for (int m = 0; m < MelBins; m++)
                {
                    float diff = predVel[m] - targetVel[m];
                    stepLoss += diff * diff * invScale;
                    dOut[m] = 2f * diff * invScale;
                }

                // Backprop output layer (W2)
                ReadOnlySpan<float> outIn = FormatVersion >= 3 ? h2Act : h1Act;
                Array.Clear(dH2);
                for (int m = 0; m < MelBins; m++)
                {
                    float dout = dOut[m];
                    gB2[m] += dout;
                    int rowOff = m * HiddenDim;
                    ScalarMath.Axpy(gW2.AsSpan(rowOff, HiddenDim), outIn, dout);
                    ScalarMath.Axpy(dH2, W2.AsSpan(rowOff, HiddenDim), dout);
                }

                // Backprop residual block (VFMEL003) or direct pass-through (V1/V2)
                if (FormatVersion >= 3)
                {
                    // Skip connection: dH1 starts with direct gradient dH2
                    Array.Copy(dH2, dH1, HiddenDim);
                    for (int h = 0; h < HiddenDim; h++)
                    {
                        float x = h2Pre[h];
                        float sig = 1f / (1f + MathF.Exp(-Math.Clamp(x, -20f, 20f)));
                        float dSilu = sig * (1f + x * (1f - sig));
                        float dh = dH2[h] * dSilu;
                        gBRes[h] += dh;

                        int rowOff = h * HiddenDim;
                        ScalarMath.Axpy(gWRes.AsSpan(rowOff, HiddenDim), h1Act, dh);
                        ScalarMath.Axpy(dH1, WRes.AsSpan(rowOff, HiddenDim), dh);
                    }
                }
                else
                {
                    Array.Copy(dH2, dH1, HiddenDim);
                }

                // Backprop SiLU + layer 1 (W1)
                Array.Clear(dInput);
                for (int h = 0; h < HiddenDim; h++)
                {
                    float x = h1Pre[h];
                    float sig = 1f / (1f + MathF.Exp(-Math.Clamp(x, -20f, 20f)));
                    float dSilu = sig * (1f + x * (1f - sig));
                    float dh = dH1[h] * dSilu;
                    gB1[h] += dh;

                    int rowOff = h * InputDim;
                    ScalarMath.Axpy(gW1.AsSpan(rowOff, InputDim), inputBuf, dh);
                    ScalarMath.Axpy(dInput, W1.AsSpan(rowOff, InputDim), dh);
                }

                // Backprop embeddings (skip on CFG-dropped frames)
                if (FormatVersion >= 2)
                {
                    if (!dropCond)
                    {
                        int off = MelBins;
                        int pId = Math.Clamp(item.PrevTok[frameIdx], 0, VocabSize - 1);
                        int cId = Math.Clamp(item.CurTok[frameIdx], 0, VocabSize - 1);
                        int nId = Math.Clamp(item.NextTok[frameIdx], 0, VocabSize - 1);

                        ScalarMath.Axpy(gTok.AsSpan(pId * CondDim, CondDim), dInput.AsSpan(off, CondDim), 1f);
                        off += CondDim;
                        ScalarMath.Axpy(gTok.AsSpan(cId * CondDim, CondDim), dInput.AsSpan(off, CondDim), 1f);
                        off += CondDim;
                        ScalarMath.Axpy(gTok.AsSpan(nId * CondDim, CondDim), dInput.AsSpan(off, CondDim), 1f);
                        off += CondDim;

                        int sId = Math.Clamp(item.SpeakerIdx, 0, MaxSpeakers - 1);
                        ScalarMath.Axpy(gSpk.AsSpan(sId * SpeakerDim, SpeakerDim), dInput.AsSpan(off, SpeakerDim), 1f);
                    }
                }
                else if (item.RawTokens.Length > 0)
                {
                    float invTok = 1f / item.RawTokens.Length;
                    var dCondSlice = dInput.AsSpan(MelBins, CondDim);
                    for (int k = 0; k < item.RawTokens.Length; k++)
                    {
                        int tid = Math.Clamp(item.RawTokens[k], 0, VocabSize - 1);
                        ScalarMath.Axpy(gTok.AsSpan(tid * CondDim, CondDim), dCondSlice, invTok);
                    }
                }
            }

            // Linear warmup + cosine annealing LR schedule
            float lr;
            if (step <= warmupSteps)
                lr = learningRate * ((float)step / warmupSteps);
            else
            {
                float progress = (float)(step - warmupSteps) / Math.Max(1, steps - warmupSteps);
                lr = learningRate * (0.08f + 0.92f * 0.5f * (1f + MathF.Cos(MathF.PI * progress)));
            }

            AdamWStep(W1, gW1, mW1, vW1, lr, step);
            AdamWStep(B1, gB1, mB1, vB1, lr, step);
            if (FormatVersion >= 3)
            {
                AdamWStep(WRes, gWRes, mWRes, vWRes, lr, step);
                AdamWStep(BRes, gBRes, mBRes, vBRes, lr, step);
            }
            AdamWStep(W2, gW2, mW2, vW2, lr, step);
            AdamWStep(B2, gB2, mB2, vB2, lr, step);
            AdamWStep(TokenEmbed, gTok, mTok, vTok, lr, step);
            if (FormatVersion >= 2)
                AdamWStep(SpeakerEmbed, gSpk, mSpk, vSpk, lr, step);

            float emaDecay = MathF.Min(0.995f, (float)(step + 1) / (step + 10));
            UpdateEma(EmaW1, W1, emaDecay);
            UpdateEma(EmaB1, B1, emaDecay);
            if (FormatVersion >= 3)
            {
                UpdateEma(EmaWRes, WRes, emaDecay);
                UpdateEma(EmaBRes, BRes, emaDecay);
            }
            UpdateEma(EmaW2, W2, emaDecay);
            UpdateEma(EmaB2, B2, emaDecay);
            UpdateEma(EmaTok, TokenEmbed, emaDecay);
            if (FormatVersion >= 2)
                UpdateEma(EmaSpk, SpeakerEmbed, emaDecay);

            if (step == 1) initialLoss = stepLoss;
            finalLoss = stepLoss;
            if (stepLoss < bestLoss) bestLoss = stepLoss;
            completedSteps = step;

            sw.Stop();
            onStep?.Invoke(new VocalTrainMetrics(step, steps, stepLoss, MathF.Sqrt(MathF.Max(0f, stepLoss)), lr, sw.Elapsed.TotalMilliseconds));
        }

        string ckptPath = Path.Combine(outputDir, "vocal_model.vfckpt");
        SaveCheckpoint(ckptPath);

        string safeTensorsPath = Path.Combine(outputDir, "vocal_model.safetensors");
        SaveSafeTensors(safeTensorsPath);

        var first = prepared[0];
        var synthOpts = new VocalSynthOptions
        {
            SpeakerId = _speakers[first.SpeakerIdx],
            Frames = Math.Clamp(first.Mel.Length, 48, 128),
            OdeSteps = 12,
            GriffinLimIterations = 16,
            Vocoder = VocoderMode.HarmonicPlusNoise
        };
        var (synthWav, _, _, _) = SynthesizeFromTokens(first.RawTokens, synthOpts);
        string previewPath = Path.Combine(outputDir, "preview_synth.wav");
        NativeWavCodec.WriteWavPcm16(previewPath, synthWav, 24000);

        return new VocalTrainSummary(
            completedSteps,
            initialLoss,
            finalLoss,
            bestLoss,
            ckptPath,
            safeTensorsPath,
            previewPath,
            _speakers.ToArray(),
            FormatVersion);
    }

    private static void UpdateEma(float[] ema, float[] current, float decay)
    {
        float oneMinus = 1f - decay;
        for (int i = 0; i < ema.Length; i++)
            ema[i] = ema[i] * decay + current[i] * oneMinus;
    }

    private static void AdamWStep(float[] w, float[] g, float[] m, float[] v, float lr, int step)
    {
        const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 1e-4f;
        float b1Corr = 1f - MathF.Pow(beta1, step);
        float b2Corr = 1f - MathF.Pow(beta2, step);

        double normSq = ScalarMath.SumOfSquares(g);
        float clipScale = normSq > 1.0 ? 1.0f / (float)Math.Sqrt(normSq) : 1.0f;

        for (int i = 0; i < w.Length; i++)
        {
            float grad = g[i] * clipScale;
            m[i] = beta1 * m[i] + (1f - beta1) * grad;
            v[i] = beta2 * v[i] + (1f - beta2) * grad * grad;
            float mHat = m[i] / b1Corr;
            float vHat = v[i] / b2Corr;
            w[i] = w[i] * (1f - lr * wd) - lr * (mHat / (MathF.Sqrt(vHat) + eps));
        }
    }

    private void PredictGuidedVelocity(
        ReadOnlySpan<float> xt,
        ReadOnlySpan<int> rawTokens,
        int prevTok,
        int curTok,
        int nextTok,
        int spkIdx,
        float prog,
        float framePos,
        float f0Val,
        float vVal,
        float enVal,
        float t,
        float cfgScale,
        Span<float> inputBuf,
        Span<float> h1Pre,
        Span<float> h1Act,
        Span<float> h2Pre,
        Span<float> h2Act,
        Span<float> velCond,
        Span<float> velUncond)
    {
        if (FormatVersion >= 2)
            BuildFrameInputV2(xt, prevTok, curTok, nextTok, spkIdx, prog, framePos, f0Val, vVal, enVal, t, inputBuf, useEma: true, dropConditioning: false);
        else
            BuildFrameInputV1(xt, rawTokens, t, inputBuf, useEma: true);

        ForwardMlp(inputBuf, h1Pre, h1Act, h2Pre, h2Act, velCond, useEma: true);

        if (FormatVersion >= 3 && cfgScale > 1.01f)
        {
            BuildFrameInputV2(xt, prevTok, curTok, nextTok, spkIdx, prog, framePos, f0Val, vVal, enVal, t, inputBuf, useEma: true, dropConditioning: true);
            ForwardMlp(inputBuf, h1Pre, h1Act, h2Pre, h2Act, velUncond, useEma: true);
            for (int m = 0; m < MelBins; m++)
                velCond[m] = velUncond[m] + cfgScale * (velCond[m] - velUncond[m]);
        }
    }

    /// <summary>
    /// Runs Rectified Flow ODE integration (2nd-order Heun or 1st-order Euler, t = 0 -> 1)
    /// with optional Classifier-Free Guidance (CFG) over time-aligned phoneme, speaker, and pitch frames.
    /// </summary>
    public float[][] SampleMel(
        ReadOnlySpan<int> tokenIds,
        int numFrames = 64,
        int odeSteps = 12,
        int seed = 777,
        string? speakerId = null,
        float[]? f0ContourHz = null,
        float[]? voicedMask = null,
        float cfgScale = 1.6f,
        bool useHeunOde = true)
    {
        numFrames = Math.Clamp(numFrames, 8, 2048);
        odeSteps = Math.Clamp(odeSteps, 1, 64);
        cfgScale = Math.Clamp(cfgScale, 1.0f, 4.0f);

        var rng = new Random(seed);
        // Read-only lookup during inference prevents data races on shared cached models and avoids untrained rows
        int spkIdx = FindSpeakerIndex(speakerId);
        float spkBaseF0 = GetSpeakerMedianF0(speakerId);

        var (prevTok, curTok, nextTok, prog, voicedPrior) = CleanRoomG2p.BuildFrameAlignment(tokenIds, numFrames);

        float[] xt = new float[MelBins];
        float[] xtMid = new float[MelBins];
        float[] vel1 = new float[MelBins];
        float[] vel2 = new float[MelBins];
        float[] velUncond = new float[MelBins];
        float[] inputBuf = new float[InputDim];
        float[] h1Pre = new float[HiddenDim];
        float[] h1Act = new float[HiddenDim];
        float[] h2Pre = new float[HiddenDim];
        float[] h2Act = new float[HiddenDim];

        // Correlated initial noise across adjacent frames reduces frame-to-frame shimmer
        float[] baseNoise = new float[MelBins];
        for (int m = 0; m < MelBins; m++)
        {
            double u1 = Math.Max(1e-7, rng.NextDouble());
            double u2 = rng.NextDouble();
            baseNoise[m] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2)) * 0.20f;
        }

        float[][] frames = new float[numFrames][];
        float dt = 1.0f / odeSteps;

        for (int f = 0; f < numFrames; f++)
        {
            for (int m = 0; m < MelBins; m++)
            {
                double u1 = Math.Max(1e-7, rng.NextDouble());
                double u2 = rng.NextDouble();
                float fresh = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2)) * 0.18f;
                baseNoise[m] = baseNoise[m] * 0.65f + fresh * 0.35f;
                xt[m] = baseNoise[m];
            }

            float framePos = numFrames > 1 ? (float)f / (numFrames - 1) : 0.5f;
            float vVal = voicedMask != null && f < voicedMask.Length ? voicedMask[f] : voicedPrior[f];
            float f0Val = f0ContourHz != null && f < f0ContourHz.Length
                ? f0ContourHz[f]
                : (vVal > 0.25f ? spkBaseF0 * (1.04f - 0.10f * framePos) : 0f);
            float enVal = vVal > 0.25f ? -18f : -30f;

            for (int s = 0; s < odeSteps; s++)
            {
                float t = s * dt;
                PredictGuidedVelocity(
                    xt, tokenIds, prevTok[f], curTok[f], nextTok[f], spkIdx, prog[f], framePos, f0Val, vVal, enVal,
                    t, cfgScale, inputBuf, h1Pre, h1Act, h2Pre, h2Act, vel1, velUncond);

                if (useHeunOde && s < odeSteps - 1)
                {
                    // 2nd-order Heun predictor-corrector step
                    for (int m = 0; m < MelBins; m++)
                        xtMid[m] = xt[m] + dt * vel1[m];
                    float tNext = MathF.Min(1.0f, t + dt);
                    PredictGuidedVelocity(
                        xtMid, tokenIds, prevTok[f], curTok[f], nextTok[f], spkIdx, prog[f], framePos, f0Val, vVal, enVal,
                        tNext, cfgScale, inputBuf, h1Pre, h1Act, h2Pre, h2Act, vel2, velUncond);
                    float halfDt = 0.5f * dt;
                    for (int m = 0; m < MelBins; m++)
                        xt[m] += halfDt * (vel1[m] + vel2[m]);
                }
                else
                {
                    ScalarMath.Axpy(xt, vel1, dt);
                }
            }

            frames[f] = new float[MelBins];
            for (int m = 0; m < MelBins; m++)
                frames[f][m] = Math.Clamp(xt[m], -11.5f, 4.0f);
        }

        if (numFrames >= 3)
        {
            float[][] smoothed = new float[numFrames][];
            smoothed[0] = frames[0];
            smoothed[numFrames - 1] = frames[numFrames - 1];
            for (int f = 1; f < numFrames - 1; f++)
            {
                float[] dst = new float[MelBins];
                for (int m = 0; m < MelBins; m++)
                    dst[m] = 0.15f * frames[f - 1][m] + 0.70f * frames[f][m] + 0.15f * frames[f + 1][m];
                smoothed[f] = dst;
            }
            frames = smoothed;
        }

        return frames;
    }

    /// <summary>
    /// High-level end-to-end TTS &amp; singing synthesizer: normalizes text -> G2P -> auto-duration ->
    /// melody score or intonation F0 curve -> CFG + Heun ODE mel sampling -> reference speaker timbre adaptation ->
    /// HNM (with formant shift &amp; vibrato) or Fast Griffin-Lim vocoder -> broadcast mastering.
    /// </summary>
    public (float[] Audio, float[][] LogMel, float[] F0Hz, string Phonemes) SynthesizeAudio(string text, VocalSynthOptions? opts = null)
    {
        opts ??= new VocalSynthOptions();
        if (opts.Vocoder == VocoderMode.NeuralKokoro && NeuralKokoroEngine.IsInstalled)
        {
            return NeuralKokoroEngine.Synthesize(text, opts);
        }

        var (phonemes, tokenIds) = CleanRoomG2p.Encode(text);
        var effectiveOpts = opts.Vocoder == VocoderMode.NeuralKokoro
            ? new VocalSynthOptions
            {
                SpeakerId = opts.SpeakerId,
                Frames = opts.Frames,
                Speed = opts.Speed,
                PitchShiftSemitones = opts.PitchShiftSemitones,
                FormantShiftSemitones = opts.FormantShiftSemitones,
                VibratoDepthSemitones = opts.VibratoDepthSemitones,
                VibratoRateHz = opts.VibratoRateHz,
                TargetF0Hz = opts.TargetF0Hz,
                CfgScale = opts.CfgScale,
                UseHeunOde = opts.UseHeunOde,
                ApplyMastering = opts.ApplyMastering,
                MelodyScore = opts.MelodyScore,
                ReferenceWavPath = opts.ReferenceWavPath,
                ReferenceTimbreBlend = opts.ReferenceTimbreBlend,
                OdeSteps = opts.OdeSteps,
                GriffinLimIterations = opts.GriffinLimIterations,
                Vocoder = VocoderMode.ArticulatoryHybrid,
                Seed = opts.Seed
            }
            : opts;
        var (audio, mel, f0, _) = SynthesizeFromTokens(tokenIds, effectiveOpts);
        return (audio, mel, f0, phonemes);
    }

    public (float[] Audio, float[][] LogMel, float[] F0Hz, float[] VoicedMask) SynthesizeFromTokens(int[] tokenIds, VocalSynthOptions? opts = null)
    {
        opts ??= new VocalSynthOptions();
        int numFrames = opts.Frames > 0
            ? Math.Clamp(opts.Frames, 16, 1536)
            : CleanRoomG2p.EstimateNaturalFrameCount(tokenIds, opts.Speed);

        var (_, _, _, _, voicedPrior) = CleanRoomG2p.BuildFrameAlignment(tokenIds, numFrames);

        SpeakerReferenceProfile? refProf = null;
        if (!string.IsNullOrWhiteSpace(opts.ReferenceWavPath) && File.Exists(opts.ReferenceWavPath))
        {
            try
            {
                WavAudioData refWav = NativeWavCodec.ReadAudioFile(opts.ReferenceWavPath);
                refProf = VocalDspProfiler.ExtractSpeakerReference(refWav, opts.ReferenceWavPath);
            }
            catch { /* keep going without ref profile if file unreadable */ }
        }

        // Articulatory Hybrid mode: clean-room Klatt formant speech conditioned on learned speaker F0 + optional reference timbre
        if (opts.Vocoder == VocoderMode.ArticulatoryHybrid)
        {
            float spkF0 = opts.TargetF0Hz > 50f
                ? opts.TargetF0Hz
                : (refProf is { MedianF0Hz: > 50f } ? refProf.MedianF0Hz : GetSpeakerMedianF0(opts.SpeakerId));

            var (artAudio, artMel, artF0) = CleanRoomFormantSynth.Synthesize(
                tokenIds,
                baseF0Hz: spkF0,
                speed: opts.Speed,
                pitchShiftSemitones: opts.PitchShiftSemitones,
                formantShiftSemitones: opts.FormantShiftSemitones,
                vibratoDepthSemitones: opts.VibratoDepthSemitones,
                vibratoRateHz: opts.VibratoRateHz,
                melodyScore: opts.MelodyScore,
                referenceTimbre: refProf,
                referenceBlend: opts.ReferenceTimbreBlend,
                applyMastering: opts.ApplyMastering,
                sampleRate: 24000);

            float[] artVoiced = artF0.Select(hz => hz > 40f ? 1f : 0f).ToArray();
            return (artAudio, artMel, artF0, artVoiced);
        }

        float[]? melodyF0 = VocalDspProfiler.ParseMelodyContour(opts.MelodyScore, numFrames);
        float baseF0 = opts.TargetF0Hz > 50f
            ? opts.TargetF0Hz
            : (refProf is { MedianF0Hz: > 50f } ? refProf.MedianF0Hz : GetSpeakerMedianF0(opts.SpeakerId));

        float[] f0Contour = new float[numFrames];
        float[] effVoiced = new float[numFrames];
        for (int f = 0; f < numFrames; f++)
        {
            if (melodyF0 != null)
            {
                // Melody score drives pitch directly; keep vowels/voiced consonants singing cleanly
                float mHz = melodyF0[f];
                if (mHz <= 30f || voicedPrior[f] <= 0.12f)
                {
                    f0Contour[f] = 0f;
                    effVoiced[f] = MathF.Min(voicedPrior[f], 0.15f);
                }
                else
                {
                    f0Contour[f] = Math.Clamp(mHz, 65f, 950f);
                    effVoiced[f] = MathF.Max(voicedPrior[f], 0.85f);
                }
                continue;
            }

            effVoiced[f] = voicedPrior[f];
            if (voicedPrior[f] <= 0.2f)
            {
                f0Contour[f] = 0f;
                continue;
            }
            float pos = numFrames > 1 ? (float)f / (numFrames - 1) : 0.5f;
            float arch = 1.0f + 0.06f * MathF.Sin(pos * MathF.PI) - 0.05f * pos;
            f0Contour[f] = Math.Clamp(baseF0 * arch, 65f, 700f);
        }

        float[][] mel = SampleMel(
            tokenIds,
            numFrames,
            opts.OdeSteps,
            opts.Seed,
            opts.SpeakerId,
            f0Contour,
            effVoiced,
            opts.CfgScale,
            opts.UseHeunOde);

        if (refProf != null)
            mel = VocalDspProfiler.ApplyReferenceTimbreAdaptation(mel, refProf, opts.ReferenceTimbreBlend);

        float[] audio = opts.Vocoder == VocoderMode.HarmonicPlusNoise
            ? VocalDspProfiler.SynthesizeHarmonicPlusNoise(
                mel,
                f0Contour,
                effVoiced,
                24000,
                1024,
                256,
                opts.PitchShiftSemitones,
                opts.GriffinLimIterations,
                opts.FormantShiftSemitones,
                opts.VibratoDepthSemitones,
                opts.VibratoRateHz,
                opts.ApplyMastering)
            : (opts.ApplyMastering
                ? VocalDspProfiler.ApplyBroadcastMastering(VocalDspProfiler.SynthesizeFromLogMelGriffinLim(mel, 24000, 1024, 256, opts.GriffinLimIterations))
                : VocalDspProfiler.SynthesizeFromLogMelGriffinLim(mel, 24000, 1024, 256, opts.GriffinLimIterations));

        return (audio, mel, f0Contour, effVoiced);
    }

    public void SaveCheckpoint(string path)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        string header = FormatVersion switch
        {
            1 => MagicHeaderV1,
            2 => MagicHeaderV2,
            _ => MagicHeaderV3
        };

        using var bw = new BinaryWriter(File.Open(path, FileMode.Create, FileAccess.Write, FileShare.None), Encoding.UTF8);
        bw.Write(Encoding.ASCII.GetBytes(header));
        bw.Write(VocabSize);
        bw.Write(CondDim);
        bw.Write(HiddenDim);
        bw.Write(MelBins);

        if (FormatVersion >= 2)
        {
            bw.Write(SpeakerDim);
            bw.Write(MaxSpeakers);
            bw.Write(_speakers.Count);
            foreach (string spk in _speakers)
            {
                bw.Write(spk);
                bw.Write(GetSpeakerMedianF0(spk));
            }
            WriteArray(bw, TokenEmbed);
            WriteArray(bw, SpeakerEmbed);
            WriteArray(bw, W1);
            WriteArray(bw, B1);
            if (FormatVersion >= 3)
            {
                WriteArray(bw, WRes);
                WriteArray(bw, BRes);
            }
            WriteArray(bw, W2);
            WriteArray(bw, B2);
            WriteArray(bw, EmaTok);
            WriteArray(bw, EmaSpk);
            WriteArray(bw, EmaW1);
            WriteArray(bw, EmaB1);
            if (FormatVersion >= 3)
            {
                WriteArray(bw, EmaWRes);
                WriteArray(bw, EmaBRes);
            }
            WriteArray(bw, EmaW2);
            WriteArray(bw, EmaB2);
        }
        else
        {
            WriteArray(bw, TokenEmbed);
            WriteArray(bw, W1);
            WriteArray(bw, B1);
            WriteArray(bw, W2);
            WriteArray(bw, B2);
            WriteArray(bw, EmaW1);
            WriteArray(bw, EmaW2);
        }
    }

    public static NativeVocalTrainer LoadCheckpoint(string path)
    {
        using var br = new BinaryReader(File.OpenRead(path), Encoding.UTF8);
        byte[] magicBytes = br.ReadBytes(8);
        if (magicBytes.Length < 8)
            throw new InvalidDataException("Truncated checkpoint header.");
        string magic = Encoding.ASCII.GetString(magicBytes);

        int vocab = br.ReadInt32();
        int cond = br.ReadInt32();
        int hid = br.ReadInt32();
        int mel = br.ReadInt32();

        if (magic == MagicHeaderV1)
        {
            var model = new NativeVocalTrainer(vocab, cond, hid, mel, formatVersion: 1);
            ReadArray(br, model.TokenEmbed);
            ReadArray(br, model.W1);
            ReadArray(br, model.B1);
            ReadArray(br, model.W2);
            ReadArray(br, model.B2);
            ReadArray(br, model.EmaW1);
            ReadArray(br, model.EmaW2);
            Array.Copy(model.TokenEmbed, model.EmaTok, model.TokenEmbed.Length);
            Array.Copy(model.B1, model.EmaB1, model.B1.Length);
            Array.Copy(model.B2, model.EmaB2, model.B2.Length);
            return model;
        }

        if (magic == MagicHeaderV2 || magic == MagicHeaderV3)
        {
            int ver = magic == MagicHeaderV3 ? 3 : 2;
            int spkDim = br.ReadInt32();
            int maxSpk = br.ReadInt32();
            int rawSpkCount = br.ReadInt32();
            if (vocab < 4 || vocab > 65536 || cond < 4 || cond > 4096 || hid < 8 || hid > 8192 || mel < 16 || mel > 512 || spkDim < 4 || spkDim > 2048 || maxSpk < 1 || maxSpk > 4096 || rawSpkCount < 0 || rawSpkCount > maxSpk)
                throw new InvalidDataException($"Corrupt .vfckpt header dimensions (vocab={vocab}, cond={cond}, hid={hid}, mel={mel}, spkDim={spkDim}, maxSpk={maxSpk}, spkCount={rawSpkCount}).");
            int spkCount = rawSpkCount;

            var model = new NativeVocalTrainer(vocab, cond, hid, mel, speakerDim: spkDim, maxSpeakers: maxSpk, formatVersion: ver);
            model._speakers.Clear();
            model._speakerMedianF0.Clear();
            for (int i = 0; i < spkCount; i++)
            {
                string name = br.ReadString();
                float f0 = br.ReadSingle();
                model._speakers.Add(name);
                model._speakerMedianF0[name] = f0;
            }
            if (model._speakers.Count == 0)
            {
                model._speakers.Add("default");
                model._speakerMedianF0["default"] = 180f;
            }

            ReadArray(br, model.TokenEmbed);
            ReadArray(br, model.SpeakerEmbed);
            ReadArray(br, model.W1);
            ReadArray(br, model.B1);
            if (ver >= 3)
            {
                ReadArray(br, model.WRes);
                ReadArray(br, model.BRes);
            }
            ReadArray(br, model.W2);
            ReadArray(br, model.B2);
            ReadArray(br, model.EmaTok);
            ReadArray(br, model.EmaSpk);
            ReadArray(br, model.EmaW1);
            ReadArray(br, model.EmaB1);
            if (ver >= 3)
            {
                ReadArray(br, model.EmaWRes);
                ReadArray(br, model.EmaBRes);
            }
            ReadArray(br, model.EmaW2);
            ReadArray(br, model.EmaB2);
            return model;
        }

        throw new InvalidDataException($"Unsupported checkpoint header: '{magic}' (expected {MagicHeaderV3}, {MagicHeaderV2}, or {MagicHeaderV1}).");
    }

    public void SaveSafeTensors(string path)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        var tensors = new List<(string Name, int[] Shape, float[] Data)>
        {
            ("token_embed.weight", [VocabSize, CondDim], EmaTok),
            ("flow_mlp.fc1.weight", [HiddenDim, InputDim], EmaW1),
            ("flow_mlp.fc1.bias", [HiddenDim], EmaB1),
            ("flow_mlp.fc2.weight", [MelBins, HiddenDim], EmaW2),
            ("flow_mlp.fc2.bias", [MelBins], EmaB2)
        };
        if (FormatVersion >= 2)
        {
            tensors.Insert(1, ("speaker_embed.weight", [MaxSpeakers, SpeakerDim], EmaSpk));
        }
        if (FormatVersion >= 3)
        {
            int insertIdx = tensors.FindIndex(t => t.Name == "flow_mlp.fc2.weight");
            tensors.Insert(insertIdx, ("flow_mlp.res.weight", [HiddenDim, HiddenDim], EmaWRes));
            tensors.Insert(insertIdx + 1, ("flow_mlp.res.bias", [HiddenDim], EmaBRes));
        }

        var headerDict = new Dictionary<string, object>();
        long byteOffset = 0;
        foreach (var (name, shape, data) in tensors)
        {
            long len = (long)data.Length * sizeof(float);
            headerDict[name] = new Dictionary<string, object>
            {
                ["dtype"] = "F32",
                ["shape"] = shape,
                ["data_offsets"] = new long[] { byteOffset, byteOffset + len }
            };
            byteOffset += len;
        }
        string verTag = FormatVersion switch { 1 => MagicHeaderV1, 2 => MagicHeaderV2, _ => MagicHeaderV3 };
        var meta = new Dictionary<string, string>
        {
            ["format"] = "pt",
            ["engine"] = "VocalForge",
            ["checkpoint_version"] = verTag,
            ["sample_rate"] = "24000",
            ["mel_bins"] = MelBins.ToString(),
            ["speakers"] = string.Join(',', _speakers)
        };
        foreach (var (spk, f0) in _speakerMedianF0)
            meta[$"speaker_f0.{spk}"] = f0.ToString("F1", System.Globalization.CultureInfo.InvariantCulture);
        headerDict["__metadata__"] = meta;

        byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(headerDict));
        string tmpPath = $"{path}.tmp.{Guid.NewGuid():N}";
        try
        {
            using (var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 256 * 1024))
            {
                Span<byte> lenPrefix = stackalloc byte[8];
                BinaryPrimitives.WriteUInt64LittleEndian(lenPrefix, (ulong)headerBytes.Length);
                fs.Write(lenPrefix);
                fs.Write(headerBytes);

                foreach (var (_, _, data) in tensors)
                {
                    byte[] rawBuf = new byte[data.Length * 4];
                    Buffer.BlockCopy(data, 0, rawBuf, 0, rawBuf.Length);
                    fs.Write(rawBuf);
                }
            }
            File.Move(tmpPath, path, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
            throw;
        }
    }

    private static void WriteArray(BinaryWriter bw, float[] arr)
    {
        for (int i = 0; i < arr.Length; i++) bw.Write(arr[i]);
    }

    private static void ReadArray(BinaryReader br, float[] arr)
    {
        for (int i = 0; i < arr.Length; i++) arr[i] = br.ReadSingle();
    }
}
