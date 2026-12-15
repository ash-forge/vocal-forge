// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Collections.Concurrent;

namespace VocalForge.Core;

/// <summary>
/// Pure .NET 10 DSP suite: Cooley-Tukey Radix-2 FFT/IFFT, cached 80-bin Slaney log-mel spectrograms,
/// sub-sample parabolic autocorrelation F0 pitch &amp; energy contours, spectral centroid, SNR estimation,
/// Fast Griffin-Lim phase recovery, and Harmonic-Plus-Noise (HNM) vocoder synthesis.
/// </summary>
public static class VocalDspProfiler
{
    private static readonly ConcurrentDictionary<(int Sr, int Fft, int Mel, int FMin, int FMax), float[][]> MelBankCache = new();
    private static readonly ConcurrentDictionary<int, double[]> HannCache = new();

    public static void FftInPlace(double[] real, double[] imag, bool inverse = false)
    {
        int n = real.Length;
        if (n != imag.Length || n == 0 || (n & (n - 1)) != 0)
            throw new ArgumentException("FFT size must be a non-zero power of two.");

        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j)
            {
                (real[i], real[j]) = (real[j], real[i]);
                (imag[i], imag[j]) = (imag[j], imag[i]);
            }
        }

        double sign = inverse ? 2.0 * Math.PI : -2.0 * Math.PI;
        for (int len = 2; len <= n; len <<= 1)
        {
            double ang = sign / len;
            double wlenRe = Math.Cos(ang);
            double wlenIm = Math.Sin(ang);
            int half = len >> 1;

            for (int i = 0; i < n; i += len)
            {
                double wRe = 1.0, wIm = 0.0;
                for (int j = 0; j < half; j++)
                {
                    int even = i + j;
                    int odd = even + half;
                    double uRe = real[even], uIm = imag[even];
                    double vRe = real[odd] * wRe - imag[odd] * wIm;
                    double vIm = real[odd] * wIm + imag[odd] * wRe;

                    real[even] = uRe + vRe;
                    imag[even] = uIm + vIm;
                    real[odd] = uRe - vRe;
                    imag[odd] = uIm - vIm;

                    double nextWRe = wRe * wlenRe - wIm * wlenIm;
                    wIm = wRe * wlenIm + wIm * wlenRe;
                    wRe = nextWRe;
                }
            }
        }

        if (inverse)
        {
            double invN = 1.0 / n;
            for (int i = 0; i < n; i++)
            {
                real[i] *= invN;
                imag[i] *= invN;
            }
        }
    }

    public static double[] CreateHannWindow(int size)
    {
        return HannCache.GetOrAdd(size, static s =>
        {
            double[] win = new double[s];
            for (int i = 0; i < s; i++)
                win[i] = 0.5 * (1.0 - Math.Cos(2.0 * Math.PI * i / s));
            return win;
        });
    }

    /// <summary>
    /// Builds (and caches) a Slaney-normalized triangular mel filterbank [melBins, fftBins].
    /// </summary>
    public static float[][] BuildMelFilterbank(int sampleRate, int fftSize, int melBins, double fMin = 20.0, double fMax = 8000.0)
    {
        var key = (sampleRate, fftSize, melBins, (int)Math.Round(fMin), (int)Math.Round(fMax));
        return MelBankCache.GetOrAdd(key, static k =>
        {
            int numSpecBins = k.Fft / 2 + 1;
            double maxFreq = Math.Min(k.FMax, k.Sr * 0.5);

            static double HzToMel(double hz) => 2595.0 * Math.Log10(1.0 + hz / 700.0);
            static double MelToHz(double mel) => 700.0 * (Math.Pow(10.0, mel / 2595.0) - 1.0);

            double melMin = HzToMel(k.FMin);
            double melMax = HzToMel(maxFreq);
            double[] melPoints = new double[k.Mel + 2];
            for (int i = 0; i < melPoints.Length; i++)
                melPoints[i] = MelToHz(melMin + (melMax - melMin) * i / (k.Mel + 1));

            double[] fftFreqs = new double[numSpecBins];
            for (int b = 0; b < numSpecBins; b++)
                fftFreqs[b] = (double)b * k.Sr / k.Fft;

            float[][] bank = new float[k.Mel][];
            for (int m = 0; m < k.Mel; m++)
            {
                bank[m] = new float[numSpecBins];
                double left = melPoints[m];
                double center = melPoints[m + 1];
                double right = melPoints[m + 2];
                double enorm = 2.0 / Math.Max(1e-6, right - left);

                for (int b = 0; b < numSpecBins; b++)
                {
                    double f = fftFreqs[b];
                    double w = 0.0;
                    if (f >= left && f <= center && center > left)
                        w = (f - left) / (center - left);
                    else if (f > center && f <= right && right > center)
                        w = (right - f) / (right - center);
                    bank[m][b] = (float)(w * enorm);
                }
            }
            return bank;
        });
    }

    public static float[][] ComputeLogMelSpectrogram(
        ReadOnlySpan<float> monoSamples,
        int sampleRate = 24000,
        int fftSize = 1024,
        int hopLength = 256,
        int melBins = 80)
    {
        if (monoSamples.IsEmpty) return Array.Empty<float[]>();

        float[][] bank = BuildMelFilterbank(sampleRate, fftSize, melBins);
        double[] hann = CreateHannWindow(fftSize);
        int numSpecBins = fftSize / 2 + 1;

        int numFrames = Math.Max(1, (monoSamples.Length - fftSize) / hopLength + 1);
        float[][] mel = new float[numFrames][];
        double[] re = new double[fftSize];
        double[] im = new double[fftSize];
        float[] mag = new float[numSpecBins];

        for (int f = 0; f < numFrames; f++)
        {
            int start = f * hopLength;
            Array.Clear(im);
            for (int i = 0; i < fftSize; i++)
            {
                int idx = start + i;
                double s = idx < monoSamples.Length ? monoSamples[idx] : 0.0;
                re[i] = s * hann[i];
            }

            FftInPlace(re, im, inverse: false);
            for (int k = 0; k < numSpecBins; k++)
                mag[k] = (float)Math.Sqrt(re[k] * re[k] + im[k] * im[k]);

            float[] frameMel = new float[melBins];
            for (int m = 0; m < melBins; m++)
            {
                float energy = ScalarMath.Dot(bank[m], mag);
                frameMel[m] = MathF.Log(MathF.Max(energy, 1e-5f));
            }
            mel[f] = frameMel;
        }

        return mel;
    }

    /// <summary>
    /// Extracts frame-aligned F0 pitch contour (Hz), voicing confidence mask [0..1], and RMS energy (dBFS)
    /// synchronized 1:1 with the mel spectrogram frames for singing &amp; expressive TTS conditioning.
    /// </summary>
    public static (float[] F0Hz, float[] VoicedMask, float[] EnergyDb) ExtractFramePitchAndEnergy(
        ReadOnlySpan<float> mono,
        int sampleRate,
        int hopLength = 256,
        int? targetFrames = null,
        float minHz = 65f,
        float maxHz = 600f)
    {
        int fftSize = 1024;
        int numFrames = targetFrames ?? Math.Max(1, (mono.Length - fftSize) / hopLength + 1);
        float[] f0 = new float[numFrames];
        float[] voiced = new float[numFrames];
        float[] energyDb = new float[numFrames];

        if (mono.Length < 256 || sampleRate <= 0)
        {
            Array.Fill(energyDb, -140f);
            return (f0, voiced, energyDb);
        }

        int winSize = Math.Clamp((int)(sampleRate * 0.04), 512, 2048);
        int minLag = Math.Max(4, (int)(sampleRate / maxHz));
        int maxLag = Math.Min(winSize / 2, (int)(sampleRate / minHz));
        double[] corrBuf = new double[maxLag + 2];

        for (int f = 0; f < numFrames; f++)
        {
            int center = f * hopLength + fftSize / 2;
            int start = Math.Clamp(center - winSize / 2, 0, Math.Max(0, mono.Length - winSize));
            int avail = Math.Min(winSize, mono.Length - start);
            if (avail < minLag * 2)
            {
                energyDb[f] = -140f;
                continue;
            }

            var frame = mono.Slice(start, avail);
            float rms = ScalarMath.Rms(frame);
            energyDb[f] = ScalarMath.LinearToDbfs(rms);
            if (rms * rms < 1e-5f) continue;

            double bestCorr = 0.0;
            int effMaxLag = Math.Min(maxLag, avail / 2);

            for (int lag = minLag; lag <= effMaxLag; lag++)
            {
                int count = avail - lag;
                float num = ScalarMath.Dot(frame[..count], frame.Slice(lag, count));
                double denA = ScalarMath.SumOfSquares(frame[..count]);
                double denB = ScalarMath.SumOfSquares(frame.Slice(lag, count));
                double denom = Math.Sqrt(denA * denB);
                double corr = denom > 1e-9 ? num / denom : 0.0;
                corrBuf[lag] = corr;
                if (corr > bestCorr)
                    bestCorr = corr;
            }

            // Pick the FIRST local maximum >= 90% of global peak (prevents 2T/3T/4T subharmonic octave errors)
            int bestLag = 0;
            double pickedCorr = 0.0;
            double threshold = Math.Max(0.52, bestCorr * 0.90);
            if (bestCorr >= 0.52)
            {
                for (int lag = minLag + 1; lag < effMaxLag; lag++)
                {
                    double c = corrBuf[lag];
                    if (c >= threshold && c >= corrBuf[lag - 1] && c >= corrBuf[lag + 1])
                    {
                        bestLag = lag;
                        pickedCorr = c;
                        break;
                    }
                }
                if (bestLag == 0)
                {
                    for (int lag = minLag; lag <= effMaxLag; lag++)
                    {
                        if (corrBuf[lag] >= bestCorr - 1e-9)
                        {
                            bestLag = lag;
                            pickedCorr = corrBuf[lag];
                            break;
                        }
                    }
                }
            }

            if (pickedCorr >= 0.52 && bestLag > minLag && bestLag < effMaxLag)
            {
                // Parabolic interpolation around bestLag for sub-sample F0 accuracy
                double y0 = corrBuf[bestLag - 1];
                double y1 = corrBuf[bestLag];
                double y2 = corrBuf[bestLag + 1];
                double denom = y0 - 2.0 * y1 + y2;
                double delta = Math.Abs(denom) > 1e-9 ? Math.Clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5) : 0.0;
                double refinedLag = bestLag + delta;
                f0[f] = Math.Clamp((float)(sampleRate / refinedLag), minHz, maxHz);
                voiced[f] = (float)Math.Clamp((pickedCorr - 0.45) / 0.45, 0.0, 1.0);
            }
            else if (pickedCorr >= 0.55 && bestLag > 0)
            {
                f0[f] = Math.Clamp((float)sampleRate / bestLag, minHz, maxHz);
                voiced[f] = (float)Math.Clamp((pickedCorr - 0.45) / 0.45, 0.0, 1.0);
            }
        }

        // 3-point median filter on voiced F0 to suppress octave-doubling glitches
        if (numFrames >= 3)
        {
            float[] smoothed = (float[])f0.Clone();
            for (int i = 1; i < numFrames - 1; i++)
            {
                if (voiced[i] <= 0.1f) continue;
                float a = f0[i - 1] > 0 ? f0[i - 1] : f0[i];
                float b = f0[i];
                float c = f0[i + 1] > 0 ? f0[i + 1] : f0[i];
                smoothed[i] = MathF.Max(MathF.Min(a, b), MathF.Min(MathF.Max(a, b), c));
            }
            f0 = smoothed;
        }

        return (f0, voiced, energyDb);
    }

    public static (float MedianF0Hz, float VoicedRatio) EstimatePitchAutocorr(
        ReadOnlySpan<float> mono,
        int sampleRate,
        int hopLength = 256,
        float minHz = 65f,
        float maxHz = 600f)
    {
        if (mono.Length < 1024 || sampleRate <= 0) return (0f, 0f);

        var (f0, voiced, _) = ExtractFramePitchAndEnergy(mono, sampleRate, hopLength, targetFrames: null, minHz, maxHz);
        List<float> voicedF0 = new(f0.Length);
        for (int i = 0; i < f0.Length; i++)
        {
            if (voiced[i] > 0.15f && f0[i] >= minHz)
                voicedF0.Add(f0[i]);
        }

        if (voicedF0.Count == 0 || f0.Length == 0) return (0f, 0f);
        voicedF0.Sort();
        return (voicedF0[voicedF0.Count / 2], (float)voicedF0.Count / f0.Length);
    }

    public static VocalAudioProfile Analyze(WavAudioData wav, string? sourcePath = null, float minSnrDb = 15.0f)
    {
        float[] samples = wav.SampleRate == 24000
            ? wav.MonoSamples
            : NativeWavCodec.ResampleSinc(wav.MonoSamples, wav.SampleRate, 24000);

        double sum = 0.0;
        float peak = 0f;
        int clipped = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            float v = samples[i];
            sum += v;
            float a = MathF.Abs(v);
            if (a > peak) peak = a;
            if (a >= 0.999f) clipped++;
        }

        float dcOffset = samples.Length > 0 ? (float)(sum / samples.Length) : 0f;
        float rms = ScalarMath.Rms(samples);
        float peakDbfs = ScalarMath.LinearToDbfs(peak);
        float rmsDbfs = ScalarMath.LinearToDbfs(rms);

        // Estimate speech vs noise floor SNR via 20ms frame RMS quantiles
        int frameLen = 480; // 20ms at 24kHz
        List<float> frameRms = new();
        for (int i = 0; i + frameLen <= samples.Length; i += frameLen)
            frameRms.Add(ScalarMath.Rms(samples.AsSpan(i, frameLen)));

        float snrDb = 0f;
        if (frameRms.Count >= 4)
        {
            frameRms.Sort();
            float noiseFloor = MathF.Max(frameRms[(int)(frameRms.Count * 0.10)], 1e-6f);
            float activeSpeech = MathF.Max(frameRms[(int)(frameRms.Count * 0.90)], noiseFloor);
            snrDb = 20f * MathF.Log10(activeSpeech / noiseFloor);
        }

        var (medianF0, voicedRatio) = EstimatePitchAutocorr(samples, 24000);
        float[][] mel = ComputeLogMelSpectrogram(samples, 24000, 1024, 256, 80);

        // Compute spectral centroid on middle voiced window
        float centroidHz = 0f;
        if (samples.Length >= 1024)
        {
            int mid = Math.Max(0, samples.Length / 2 - 512);
            double[] hann = CreateHannWindow(1024);
            double[] re = new double[1024];
            double[] im = new double[1024];
            for (int i = 0; i < 1024; i++) re[i] = samples[mid + i] * hann[i];
            FftInPlace(re, im);
            double weighted = 0.0, magSum = 0.0;
            for (int k = 1; k <= 512; k++)
            {
                double m = Math.Sqrt(re[k] * re[k] + im[k] * im[k]);
                double hz = k * 24000.0 / 1024.0;
                weighted += hz * m;
                magSum += m;
            }
            if (magSum > 1e-9) centroidHz = (float)(weighted / magSum);
        }

        List<string> warnings = new();
        if (wav.DurationSeconds < 0.8) warnings.Add("Clip shorter than 0.8s");
        if (clipped > 10) warnings.Add($"Digital clipping detected ({clipped} samples)");
        if (MathF.Abs(dcOffset) > 0.02f) warnings.Add($"High DC offset ({dcOffset:F3})");
        if (snrDb < minSnrDb) warnings.Add($"Low estimated SNR ({snrDb:F1} dB < {minSnrDb:F1} dB)");
        if (rmsDbfs < -40f) warnings.Add($"Very quiet signal ({rmsDbfs:F1} dBFS)");

        return new VocalAudioProfile(
            sourcePath,
            wav.SampleRate,
            wav.Channels,
            wav.BitsPerSample,
            wav.DurationSeconds,
            peak,
            peakDbfs,
            rmsDbfs,
            dcOffset,
            clipped,
            snrDb,
            medianF0,
            voicedRatio,
            centroidHz,
            mel.Length,
            80,
            warnings.Count == 0,
            warnings);
    }

    /// <summary>
    /// Runs full DSP audit plus compact waveform peaks, F0/energy contours, and 0..255 mel heatmap
    /// for live visualization in the Headless Web Studio and native WPF Workbench.
    /// </summary>
    public static VocalAuditVisualization AnalyzeWithVisualization(WavAudioData wav, string? sourcePath = null, float minSnrDb = 15.0f)
    {
        VocalAudioProfile profile = Analyze(wav, sourcePath, minSnrDb);
        float[] samples = wav.SampleRate == 24000
            ? wav.MonoSamples
            : NativeWavCodec.ResampleSinc(wav.MonoSamples, wav.SampleRate, 24000);

        var (wfMin, wfMax) = ComputeWaveformPeaks(samples, buckets: 200);
        float[][] mel = ComputeLogMelSpectrogram(samples, 24000, 1024, 256, 80);
        var (f0, _, energyDb) = ExtractFramePitchAndEnergy(samples, 24000, 256, mel.Length);
        var (rows, cols, heatmap) = ComputeMelHeatmap(mel, maxCols: 160, targetRows: 40);

        // Downsample F0 & energy contours to at most 160 points for compact JSON
        float[] f0Compact = DownsampleContour(f0, 160);
        float[] energyCompact = DownsampleContour(energyDb, 160);
        VocalRangeProfile? vocalRange = AnalyzeVocalRange(wav);

        return new VocalAuditVisualization(profile, wfMin, wfMax, f0Compact, energyCompact, rows, cols, heatmap, vocalRange);
    }

    public static string HzToMusicalNote(float hz)
    {
        if (!float.IsFinite(hz) || hz <= 20f) return "N/A";
        ReadOnlySpan<string> names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
        int midi = (int)Math.Round(69.0 + 12.0 * Math.Log2(hz / 440.0));
        int noteIdx = ((midi % 12) + 12) % 12;
        int octave = (int)Math.Floor(midi / 12.0) - 1;
        return $"{names[noteIdx]}{octave}";
    }

    public static string ClassifyVoiceType(float lowHz, float medianHz, float highHz)
    {
        if (medianHz <= 0f) return "Unvoiced";
        if (medianHz < 135f) return highHz >= 330f ? "Baritone" : "Bass";
        if (medianHz < 185f) return highHz >= 415f ? "Baritenor" : "Baritone";
        if (medianHz < 235f) return lowHz <= 125f ? "Baritenor" : (highHz >= 470f ? "Tenor / Alto" : "Tenor");
        if (medianHz < 295f) return lowHz <= 155f ? "Tenor / Contralto" : "Mezzo-Soprano";
        return "Soprano";
    }

    /// <summary>
    /// High-resolution parallel YIN cumulative mean normalized difference (CMND) singing &amp; speech
    /// vocal range analyzer (25 ms hop, sustained 6-frame stability filter) computing exact musical
    /// note span (Low -> High), comfortable P5..P95 tessitura, octaves spanned, and voice classification.
    /// </summary>
    public static VocalRangeProfile? AnalyzeVocalRange(WavAudioData wav)
    {
        if (wav.MonoSamples.Length < 1024 || wav.SampleRate <= 0) return null;

        float[] x = wav.SampleRate == 24000
            ? wav.MonoSamples
            : NativeWavCodec.ResampleSinc(wav.MonoSamples, wav.SampleRate, 24000);
        int sr = 24000;
        int win = (int)(sr * 0.045);    // 45 ms (1080 samples)
        int hop = (int)(sr * 0.025);    // 25 ms (600 samples)
        int minLag = (int)(sr / 1050.0); // ~C6
        int maxLag = (int)(sr / 65.0);   // ~C2
        int wsub = win - maxLag;
        if (x.Length < win + hop || wsub <= 32) return null;

        float rmsAll = ScalarMath.Rms(x);
        float gate = MathF.Max(0.012f, rmsAll * 0.48f);

        int nFrames = Math.Max(0, (x.Length - win) / hop);
        float[] f0s = new float[nFrames];

        Parallel.For(0, nFrames, f =>
        {
            int start = f * hop;
            double mean = 0;
            for (int i = 0; i < win; i++) mean += x[start + i];
            mean /= win;
            double eSum = 0;
            for (int i = 0; i < win; i++) { double v = x[start + i] - mean; eSum += v * v; }
            if (Math.Sqrt(eSum / win) < gate) return;

            Span<float> cmnd = stackalloc float[maxLag + 1];
            cmnd[0] = 1f;
            float running = 0f;
            for (int tau = 1; tau <= maxLag; tau++)
            {
                float acc = 0f;
                for (int j = 0; j < wsub; j++)
                {
                    float diff = x[start + j] - x[start + j + tau];
                    acc += diff * diff;
                }
                running += acc;
                cmnd[tau] = running > 1e-9f ? acc * tau / running : 1f;
            }

            int best = -1;
            for (int tau = minLag; tau < maxLag; tau++)
            {
                if (cmnd[tau] < 0.14f)
                {
                    best = tau;
                    while (best + 1 < maxLag && cmnd[best + 1] < cmnd[best]) best++;
                    break;
                }
            }
            if (best > 1 && best < maxLag)
            {
                float a = cmnd[best - 1], b = cmnd[best], c = cmnd[best + 1];
                float denom = a - 2f * b + c;
                float shift = MathF.Abs(denom) > 1e-9f ? Math.Clamp(0.5f * (a - c) / denom, -0.5f, 0.5f) : 0f;
                f0s[f] = sr / (best + shift);
            }
        });

        // Sustained sung/spoken note filter: >= 5 consecutive frames (~125ms) within +-5.5% (<1 semitone)
        var sustained = new List<float>(nFrames / 3);
        float[] buf = new float[5];
        for (int i = 2; i < nFrames - 2; i++)
        {
            bool allV = true;
            for (int k = 0; k < 5; k++)
            {
                buf[k] = f0s[i - 2 + k];
                if (buf[k] < 65f) { allV = false; break; }
            }
            if (!allV) continue;
            Array.Sort(buf);
            float med = buf[2];
            if (MathF.Abs(buf[0] - med) / med < 0.055f && MathF.Abs(buf[4] - med) / med < 0.055f)
                sustained.Add(med);
        }

        if (sustained.Count < 4) return null;
        sustained.Sort();

        static float Pct(List<float> s, double p) =>
            s[Math.Clamp((int)Math.Floor((s.Count - 1) * p), 0, s.Count - 1)];

        float lo = sustained[0];
        float hi = sustained[^1];
        float p05 = Pct(sustained, 0.05);
        float p50 = Pct(sustained, 0.50);
        float p95 = Pct(sustained, 0.95);
        float span = lo > 20f && hi > lo ? MathF.Round((float)Math.Log2(hi / lo), 2) : 0f;

        return new VocalRangeProfile(
            LowestHz: MathF.Round(lo, 1),
            HighestHz: MathF.Round(hi, 1),
            LowestNote: HzToMusicalNote(lo),
            HighestNote: HzToMusicalNote(hi),
            TessituraLowHz: MathF.Round(p05, 1),
            TessituraHighHz: MathF.Round(p95, 1),
            TessituraLowNote: HzToMusicalNote(p05),
            TessituraHighNote: HzToMusicalNote(p95),
            MedianHz: MathF.Round(p50, 1),
            MedianNote: HzToMusicalNote(p50),
            SpanOctaves: span,
            SustainedFrames: sustained.Count,
            VoiceClassification: ClassifyVoiceType(lo, p50, hi));
    }

    public static (float[] Min, float[] Max) ComputeWaveformPeaks(ReadOnlySpan<float> mono, int buckets = 200)
    {
        if (mono.IsEmpty || buckets <= 0) return (Array.Empty<float>(), Array.Empty<float>());
        int count = Math.Min(buckets, mono.Length);
        float[] mins = new float[count];
        float[] maxs = new float[count];
        double step = (double)mono.Length / count;

        for (int b = 0; b < count; b++)
        {
            int s = (int)(b * step);
            int e = Math.Min(mono.Length, Math.Max(s + 1, (int)((b + 1) * step)));
            float lo = float.MaxValue, hi = float.MinValue;
            for (int i = s; i < e; i++)
            {
                float v = mono[i];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            mins[b] = lo;
            maxs[b] = hi;
        }
        return (mins, maxs);
    }

    public static (int Rows, int Cols, byte[] Pixels) ComputeMelHeatmap(float[][] logMel, int maxCols = 160, int targetRows = 40)
    {
        if (logMel.Length == 0 || logMel[0].Length == 0) return (0, 0, Array.Empty<byte>());
        int srcCols = logMel.Length;
        int srcRows = logMel[0].Length;
        int cols = Math.Min(maxCols, srcCols);
        int rows = Math.Min(targetRows, srcRows);

        float lo = float.MaxValue, hi = float.MinValue;
        for (int c = 0; c < srcCols; c++)
        {
            var frame = logMel[c];
            for (int r = 0; r < srcRows; r++)
            {
                float v = frame[r];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
        }
        float range = MathF.Max(hi - lo, 1e-4f);
        byte[] pixels = new byte[rows * cols];

        for (int r = 0; r < rows; r++)
        {
            int sr = Math.Clamp((int)((double)r * srcRows / rows), 0, srcRows - 1);
            for (int c = 0; c < cols; c++)
            {
                int sc = Math.Clamp((int)((double)c * srcCols / cols), 0, srcCols - 1);
                float norm = Math.Clamp((logMel[sc][sr] - lo) / range, 0f, 1f);
                pixels[r * cols + c] = (byte)Math.Round(norm * 255f);
            }
        }
        return (rows, cols, pixels);
    }

    private static float[] DownsampleContour(float[] src, int maxPoints)
    {
        if (src.Length <= maxPoints) return src;
        float[] dst = new float[maxPoints];
        double step = (double)src.Length / maxPoints;
        for (int i = 0; i < maxPoints; i++)
        {
            int idx = Math.Clamp((int)(i * step), 0, src.Length - 1);
            dst[i] = src[idx];
        }
        return dst;
    }

    private static double[][] InvertMelToLinearMag(float[][] logMel, int sampleRate, int fftSize)
    {
        int melBins = logMel[0].Length;
        int numSpecBins = fftSize / 2 + 1;
        float[][] bank = BuildMelFilterbank(sampleRate, fftSize, melBins);

        float[] binNorm = new float[numSpecBins];
        for (int m = 0; m < melBins; m++)
            for (int k = 0; k < numSpecBins; k++)
                binNorm[k] += bank[m][k] * bank[m][k];

        int numFrames = logMel.Length;
        double[][] targetMag = new double[numFrames][];
        for (int f = 0; f < numFrames; f++)
        {
            var mag = new double[numSpecBins];
            for (int m = 0; m < melBins; m++)
            {
                double e = Math.Exp(Math.Clamp(logMel[f][m], -11.5f, 5.5f));
                var row = bank[m];
                for (int k = 0; k < numSpecBins; k++)
                {
                    if (row[k] > 0f)
                        mag[k] += e * row[k] / (binNorm[k] + 1e-5f);
                }
            }

            // Light 3-tap spectral smoothing reduces triangular filterbank ripple
            for (int k = 1; k < numSpecBins - 1; k++)
                mag[k] = 0.2 * mag[k - 1] + 0.6 * mag[k] + 0.2 * mag[k + 1];

            targetMag[f] = mag;
        }
        return targetMag;
    }

    /// <summary>
    /// Reconstructs a mono waveform from a log-mel spectrogram via regularized mel inversion
    /// and Fast Griffin-Lim (momentum = 0.99) phase recovery.
    /// </summary>
    public static float[] SynthesizeFromLogMelGriffinLim(
        float[][] logMel,
        int sampleRate = 24000,
        int fftSize = 1024,
        int hopLength = 256,
        int iterations = 28)
    {
        if (logMel.Length == 0) return Array.Empty<float>();
        int numSpecBins = fftSize / 2 + 1;
        double[] hann = CreateHannWindow(fftSize);
        double[][] targetMag = InvertMelToLinearMag(logMel, sampleRate, fftSize);

        int numFrames = logMel.Length;
        int signalLen = (numFrames - 1) * hopLength + fftSize;
        float[] audio = new float[signalLen];
        var rng = new Random(1337);

        double[][] reFrames = new double[numFrames][];
        double[][] imFrames = new double[numFrames][];
        double[][] prevRe = new double[numFrames][];
        double[][] prevIm = new double[numFrames][];
        for (int f = 0; f < numFrames; f++)
        {
            reFrames[f] = new double[fftSize];
            imFrames[f] = new double[fftSize];
            prevRe[f] = new double[fftSize];
            prevIm[f] = new double[fftSize];
            for (int k = 0; k < numSpecBins; k++)
            {
                double phase = rng.NextDouble() * 2.0 * Math.PI - Math.PI;
                double m = targetMag[f][k];
                reFrames[f][k] = m * Math.Cos(phase);
                imFrames[f][k] = m * Math.Sin(phase);
                if (k > 0 && k < numSpecBins - 1)
                {
                    reFrames[f][fftSize - k] = reFrames[f][k];
                    imFrames[f][fftSize - k] = -imFrames[f][k];
                }
            }
            Array.Copy(reFrames[f], prevRe[f], fftSize);
            Array.Copy(imFrames[f], prevIm[f], fftSize);
        }

        double[] normWin = new double[signalLen];
        double[] acc = new double[signalLen];
        double[] tmpRe = new double[fftSize];
        double[] tmpIm = new double[fftSize];
        const double momentum = 0.99;

        for (int iter = 0; iter < iterations; iter++)
        {
            Array.Clear(acc);
            Array.Clear(normWin);

            for (int f = 0; f < numFrames; f++)
            {
                Array.Copy(reFrames[f], tmpRe, fftSize);
                Array.Copy(imFrames[f], tmpIm, fftSize);
                FftInPlace(tmpRe, tmpIm, inverse: true);

                int offset = f * hopLength;
                for (int i = 0; i < fftSize; i++)
                {
                    acc[offset + i] += tmpRe[i] * hann[i];
                    normWin[offset + i] += hann[i] * hann[i];
                }
            }

            for (int i = 0; i < signalLen; i++)
                audio[i] = normWin[i] > 1e-8 ? (float)(acc[i] / normWin[i]) : 0f;

            if (iter == iterations - 1) break;

            for (int f = 0; f < numFrames; f++)
            {
                int offset = f * hopLength;
                for (int i = 0; i < fftSize; i++)
                {
                    tmpRe[i] = audio[offset + i] * hann[i];
                    tmpIm[i] = 0.0;
                }
                FftInPlace(tmpRe, tmpIm, inverse: false);

                for (int k = 0; k < numSpecBins; k++)
                {
                    // Fast Griffin-Lim (Perraudin et al.) momentum update
                    double pRe = tmpRe[k] + momentum * (tmpRe[k] - prevRe[f][k]);
                    double pIm = tmpIm[k] + momentum * (tmpIm[k] - prevIm[f][k]);
                    prevRe[f][k] = tmpRe[k];
                    prevIm[f][k] = tmpIm[k];

                    double curMag = Math.Sqrt(pRe * pRe + pIm * pIm) + 1e-9;
                    double scale = targetMag[f][k] / curMag;
                    reFrames[f][k] = pRe * scale;
                    imFrames[f][k] = pIm * scale;
                    if (k > 0 && k < numSpecBins - 1)
                    {
                        reFrames[f][fftSize - k] = reFrames[f][k];
                        imFrames[f][fftSize - k] = -imFrames[f][k];
                    }
                }
            }
        }

        return NativeWavCodec.NormalizeAudio(audio, -20.0f);
    }

    /// <summary>
    /// Broadcast mastering chain: 2nd-order Butterworth 70 Hz high-pass rumble/DC filter,
    /// RMS loudness targeting, smooth tanh soft-limiter (zero hard clipping), and 8 ms edge de-click fades.
    /// </summary>
    public static float[] ApplyBroadcastMastering(
        ReadOnlySpan<float> input,
        int sampleRate = 24000,
        float highPassHz = 70f,
        float targetRmsDbfs = -18.5f)
    {
        if (input.IsEmpty) return Array.Empty<float>();
        float[] y = new float[input.Length];

        // 2nd-order Butterworth high-pass biquad (Q = 1/sqrt(2))
        double omega = 2.0 * Math.PI * Math.Clamp(highPassHz, 20f, sampleRate * 0.2f) / sampleRate;
        double cosW = Math.Cos(omega);
        double sinW = Math.Sin(omega);
        double alpha = sinW / Math.Sqrt(2.0);
        double a0 = 1.0 + alpha;
        double b0 = ((1.0 + cosW) * 0.5) / a0;
        double b1 = -(1.0 + cosW) / a0;
        double b2 = ((1.0 + cosW) * 0.5) / a0;
        double a1 = (-2.0 * cosW) / a0;
        double a2 = (1.0 - alpha) / a0;

        double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (int i = 0; i < input.Length; i++)
        {
            double x0 = input[i];
            double cur = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1; x1 = x0;
            y2 = y1; y1 = cur;
            y[i] = (float)cur;
        }

        // Loudness normalize + smooth tanh soft-limiter (ceiling 0.96)
        float rms = ScalarMath.Rms(y);
        if (rms > 1e-6f)
        {
            float targetLin = MathF.Pow(10f, targetRmsDbfs / 20f);
            float gain = Math.Clamp(targetLin / rms, 0.05f, 12.0f);
            const float driveCeiling = 0.96f;
            for (int i = 0; i < y.Length; i++)
            {
                float s = y[i] * gain;
                y[i] = driveCeiling * MathF.Tanh(s / driveCeiling);
            }
        }

        // 8 ms raised-cosine fade-in / fade-out to prevent playback start/end pops
        int fadeSamples = Math.Min(y.Length / 4, Math.Max(16, (int)(sampleRate * 0.008)));
        for (int i = 0; i < fadeSamples; i++)
        {
            float w = 0.5f * (1f - MathF.Cos(MathF.PI * i / fadeSamples));
            y[i] *= w;
            y[y.Length - 1 - i] *= w;
        }

        return y;
    }

    /// <summary>
    /// Parses a musical melody string such as "C4:0.4 D4:0.4 E4:0.6 G4:0.8" or "C4 E4 G4 C5"
    /// into a smooth portamento-glided frame-level F0 contour in Hz. Rests ("R" or "-") map to 0 Hz.
    /// </summary>
    public static float[]? ParseMelodyContour(
        string? melodyScore,
        int numFrames,
        int sampleRate = 24000,
        int hopLength = 256,
        float portamentoFrames = 3.2f)
    {
        if (string.IsNullOrWhiteSpace(melodyScore) || numFrames <= 0) return null;

        var rawTokens = melodyScore.Split([' ', ',', ';', '\t', '\r', '\n'], StringSplitOptions.RemoveEmptyEntries);
        var notes = new List<(float Hz, double Weight)>(rawTokens.Length);

        foreach (string raw in rawTokens)
        {
            string tok = raw.Trim();
            string notePart = tok;
            double weight = 1.0;

            int colon = tok.IndexOf(':');
            if (colon > 0)
            {
                notePart = tok[..colon].Trim();
                if (double.TryParse(tok[(colon + 1)..].Trim(), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double dur) && dur > 0.02)
                    weight = Math.Clamp(dur, 0.05, 16.0);
            }

            if (notePart.Equals("R", StringComparison.OrdinalIgnoreCase) || notePart == "-" || notePart.Equals("REST", StringComparison.OrdinalIgnoreCase))
            {
                notes.Add((0f, weight));
                continue;
            }

            if (TryParseNoteToHz(notePart, out float hz))
                notes.Add((hz, weight));
        }

        if (notes.Count == 0) return null;

        double totalWeight = notes.Sum(n => n.Weight);
        float[] contour = new float[numFrames];
        int cursor = 0;

        for (int n = 0; n < notes.Count && cursor < numFrames; n++)
        {
            int span = n == notes.Count - 1
                ? numFrames - cursor
                : Math.Max(1, (int)Math.Round(notes[n].Weight / totalWeight * numFrames));
            int end = Math.Min(numFrames, cursor + span);
            for (int f = cursor; f < end; f++)
                contour[f] = notes[n].Hz;
            cursor = end;
        }

        // Smooth portamento glide between adjacent voiced notes (exponential IIR)
        float alpha = 1f - MathF.Exp(-1f / MathF.Max(0.5f, portamentoFrames));
        float prevHz = 0f;
        for (int f = 0; f < numFrames; f++)
        {
            float target = contour[f];
            if (target <= 30f)
            {
                prevHz = 0f;
                contour[f] = 0f;
            }
            else if (prevHz <= 30f)
            {
                prevHz = target;
                contour[f] = target;
            }
            else
            {
                prevHz = prevHz + alpha * (target - prevHz);
                contour[f] = prevHz;
            }
        }

        return contour;
    }

    public static bool TryParseNoteToHz(string noteToken, out float hz)
    {
        hz = 0f;
        if (string.IsNullOrWhiteSpace(noteToken)) return false;

        // Direct numeric Hz support (e.g., "261.6" or "440Hz")
        string cleaned = noteToken.Trim().TrimEnd('z', 'Z', 'h', 'H');
        if (float.TryParse(cleaned, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float directHz) && directHz is >= 50f and <= 1400f)
        {
            hz = directHz;
            return true;
        }

        string s = noteToken.Trim().ToUpperInvariant();
        if (s.Length < 2) return false;
        int semi = s[0] switch
        {
            'C' => 0,
            'D' => 2,
            'E' => 4,
            'F' => 5,
            'G' => 7,
            'A' => 9,
            'B' => 11,
            _ => -1
        };
        if (semi < 0) return false;

        int pos = 1;
        if (pos < s.Length && (s[pos] == '#' || s[pos] == 'B'))
        {
            semi += s[pos] == '#' ? 1 : -1;
            pos++;
        }

        if (pos >= s.Length || !int.TryParse(s[pos..], out int octave) || octave < 1 || octave > 7)
            return false;

        int midi = (octave + 1) * 12 + semi;
        hz = (float)(440.0 * Math.Pow(2.0, (midi - 69) / 12.0));
        return true;
    }

    /// <summary>
    /// Extracts a zero-shot speaker timbre &amp; pitch profile (80-bin mel mean/std + median F0) from any reference WAV.
    /// </summary>
    public static SpeakerReferenceProfile ExtractSpeakerReference(WavAudioData wav, string? sourcePath = null)
    {
        float[] mono = wav.SampleRate == 24000
            ? wav.MonoSamples
            : NativeWavCodec.ResampleSinc(wav.MonoSamples, wav.SampleRate, 24000);
        float[][] mel = ComputeLogMelSpectrogram(mono, 24000, 1024, 256, 80);
        var (f0, voiced, _) = ExtractFramePitchAndEnergy(mono, 24000, 256, mel.Length);

        var voicedF0 = f0.Where(v => v > 50f).OrderBy(v => v).ToArray();
        float medianF0 = voicedF0.Length > 0 ? voicedF0[voicedF0.Length / 2] : 180f;
        float voicedRatio = voiced.Length > 0 ? (float)voiced.Count(v => v > 0.3f) / voiced.Length : 0f;

        int bins = mel.Length > 0 ? mel[0].Length : 80;
        float[] mean = new float[bins];
        float[] std = new float[bins];

        if (mel.Length > 0)
        {
            int used = 0;
            for (int f = 0; f < mel.Length; f++)
            {
                if (voiced.Length == mel.Length && voiced[f] < 0.25f && voicedRatio > 0.15f) continue;
                for (int b = 0; b < bins; b++) mean[b] += mel[f][b];
                used++;
            }
            if (used == 0)
            {
                used = mel.Length;
                for (int f = 0; f < mel.Length; f++)
                    for (int b = 0; b < bins; b++) mean[b] += mel[f][b];
            }
            for (int b = 0; b < bins; b++) mean[b] /= used;

            for (int f = 0; f < mel.Length; f++)
            {
                if (voiced.Length == mel.Length && voiced[f] < 0.25f && voicedRatio > 0.15f && used < mel.Length) continue;
                for (int b = 0; b < bins; b++)
                {
                    float d = mel[f][b] - mean[b];
                    std[b] += d * d;
                }
            }
            for (int b = 0; b < bins; b++)
                std[b] = MathF.Max(0.25f, MathF.Sqrt(std[b] / used));
        }

        return new SpeakerReferenceProfile(sourcePath, medianF0, voicedRatio, mean, std);
    }

    /// <summary>
    /// Adapts a log-mel spectrogram's per-bin spectral mean/variance toward a reference speaker's voice timbre.
    /// </summary>
    public static float[][] ApplyReferenceTimbreAdaptation(float[][] logMel, SpeakerReferenceProfile target, float blend = 0.55f)
    {
        if (logMel.Length == 0 || target.MelMean.Length == 0) return logMel;
        blend = Math.Clamp(blend, 0f, 1f);
        if (blend <= 0.001f) return logMel;

        int frames = logMel.Length;
        int bins = Math.Min(logMel[0].Length, target.MelMean.Length);

        float[] srcMean = new float[bins];
        float[] srcStd = new float[bins];
        for (int f = 0; f < frames; f++)
            for (int b = 0; b < bins; b++) srcMean[b] += logMel[f][b];
        for (int b = 0; b < bins; b++) srcMean[b] /= frames;

        for (int f = 0; f < frames; f++)
            for (int b = 0; b < bins; b++)
            {
                float d = logMel[f][b] - srcMean[b];
                srcStd[b] += d * d;
            }
        for (int b = 0; b < bins; b++)
            srcStd[b] = MathF.Max(0.25f, MathF.Sqrt(srcStd[b] / frames));

        float[][] adapted = new float[frames][];
        for (int f = 0; f < frames; f++)
        {
            adapted[f] = new float[logMel[f].Length];
            for (int b = 0; b < bins; b++)
            {
                float scale = Math.Clamp(target.MelStd[b] / srcStd[b], 0.5f, 1.8f);
                float shifted = (logMel[f][b] - srcMean[b]) * scale + target.MelMean[b];
                adapted[f][b] = Math.Clamp(logMel[f][b] * (1f - blend) + shifted * blend, -11.5f, 4.0f);
            }
        }
        return adapted;
    }

    /// <summary>
    /// Voice-to-Voice conversion &amp; singing pitch/formant shifter: extracts source log-mel + F0 + voicing,
    /// optionally blends reference speaker spectral tilt, and resynthesizes cleanly via HNM or Fast Griffin-Lim.
    /// </summary>
    public static VoiceConversionResult ConvertVoice(
        WavAudioData sourceWav,
        VoiceConversionOptions opts,
        WavAudioData? referenceTimbreWav = null)
    {
        float[] mono = sourceWav.SampleRate == 24000
            ? sourceWav.MonoSamples
            : NativeWavCodec.ResampleSinc(sourceWav.MonoSamples, sourceWav.SampleRate, 24000);

        float[][] mel = ComputeLogMelSpectrogram(mono, 24000, 1024, 256, 80);
        var (f0, voiced, _) = ExtractFramePitchAndEnergy(mono, 24000, 256, mel.Length);

        var voicedSrc = f0.Where(v => v > 50f).OrderBy(v => v).ToArray();
        float srcMedianF0 = voicedSrc.Length > 0 ? voicedSrc[voicedSrc.Length / 2] : 180f;

        float effectivePitchShift = opts.PitchShiftSemitones;
        if (referenceTimbreWav != null)
        {
            SpeakerReferenceProfile refProf = ExtractSpeakerReference(referenceTimbreWav);
            mel = ApplyReferenceTimbreAdaptation(mel, refProf, opts.TimbreBlend);
            // If user left pitchShift near 0, subtly nudge median F0 toward reference speaker range
            if (MathF.Abs(opts.PitchShiftSemitones) < 0.05f && refProf.MedianF0Hz > 55f && srcMedianF0 > 55f)
            {
                float autoShift = 12f * MathF.Log2(refProf.MedianF0Hz / srcMedianF0);
                effectivePitchShift = Math.Clamp(autoShift * opts.TimbreBlend, -12f, 12f);
            }
        }

        float[] outAudio = opts.Vocoder == VocoderMode.HarmonicPlusNoise
            ? SynthesizeHarmonicPlusNoise(
                mel,
                f0,
                voiced,
                24000,
                1024,
                256,
                effectivePitchShift,
                opts.GriffinLimIterations,
                opts.FormantShiftSemitones,
                opts.VibratoDepthSemitones,
                opts.VibratoRateHz,
                opts.ApplyMastering)
            : (opts.ApplyMastering
                ? ApplyBroadcastMastering(SynthesizeFromLogMelGriffinLim(mel, 24000, 1024, 256, opts.GriffinLimIterations))
                : SynthesizeFromLogMelGriffinLim(mel, 24000, 1024, 256, opts.GriffinLimIterations));

        float[][] outMel = ComputeLogMelSpectrogram(outAudio, 24000, 1024, 256, 80);
        var (outF0, _, _) = ExtractFramePitchAndEnergy(outAudio, 24000, 256, outMel.Length);
        var voicedOut = outF0.Where(v => v > 50f).OrderBy(v => v).ToArray();
        float outMedianF0 = voicedOut.Length > 0 ? voicedOut[voicedOut.Length / 2] : srcMedianF0;

        return new VoiceConversionResult(outAudio, outMel, outF0, srcMedianF0, outMedianF0, outAudio.Length / 24000.0);
    }

    /// <summary>
    /// Generates a deterministic 2-speaker articulated English 24 kHz WAV + .txt demo corpus
    /// using the clean-room Klatt formant speech synthesizer (ash &amp; daniel) so users can test
    /// the complete Foundry -> Native SIMD Flow Trainer -> Voice Synth pipeline with real speech acoustics.
    /// </summary>
    public static (string RawDir, int ClipCount, string[] Speakers) GenerateSyntheticDemoCorpus(string rawDir)
    {
        Directory.CreateDirectory(rawDir);
        string ashDir = Path.Combine(rawDir, "ash");
        string danielDir = Path.Combine(rawDir, "daniel");
        Directory.CreateDirectory(ashDir);
        Directory.CreateDirectory(danielDir);

        (string Dir, string FileStem, float BaseF0, float FormantSt, string Text)[] clips =
        [
            (ashDir, "ash_01", 228f, 1.2f, "Hello Daniel, Haven Vocal Forge is online at 24kHz!"),
            (ashDir, "ash_02", 234f, 1.4f, "Sovereign voice synthesis runs natively on dot net ten."),
            (ashDir, "ash_03", 224f, 1.0f, "Rectified flow timbre matching preserves natural pitch and clarity."),
            (danielDir, "daniel_01", 128f, -1.0f, "Welcome to Barrer Software Vocal Forge desktop and web studio."),
            (danielDir, "daniel_02", 124f, -1.2f, "Dataset foundry slices clean twenty four kilohertz audio into shards."),
            (danielDir, "daniel_03", 132f, -0.8f, "Custom singing timbre adapters export cleanly to SafeTensors weights.")
        ];

        const int sr = 24000;
        int pad = (int)(sr * 0.14);

        foreach (var c in clips)
        {
            var (_, ids) = CleanRoomG2p.Encode(c.Text);
            var (speech, _, _) = CleanRoomFormantSynth.Synthesize(
                ids,
                baseF0Hz: c.BaseF0,
                speed: 1.0f,
                pitchShiftSemitones: 0f,
                formantShiftSemitones: c.FormantSt,
                vibratoDepthSemitones: 0.06f,
                applyMastering: true,
                sampleRate: sr);

            // Pad with subtle quiet room-tone margins so VAD slicer & SNR estimator see true speech/silence contrast
            var rng = new Random(c.FileStem.GetHashCode(StringComparison.Ordinal));
            float[] padded = new float[speech.Length + 2 * pad];
            for (int i = 0; i < padded.Length; i++)
                padded[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.0012);
            for (int i = 0; i < speech.Length; i++)
                padded[pad + i] += speech[i];

            NativeWavCodec.WriteWavPcm16(Path.Combine(c.Dir, c.FileStem + ".wav"), padded, sr);
            File.WriteAllText(Path.Combine(c.Dir, c.FileStem + ".txt"), c.Text);
        }

        return (rawDir, clips.Length, ["ash", "daniel"]);
    }

    /// <summary>
    /// Clean-room Harmonic-Plus-Noise (HNM) Vocoder: synthesizes phase-dispersed harmonic partials
    /// driven by the F0 pitch contour and shaped by the target mel spectral envelope, with per-frame
    /// RMS energy matching, voiced high-pass breath/aspiration crossover (eliminating low-band comb
    /// warbling), independent pitch transposition, vocal-tract formant shifting, and broadcast mastering.
    /// </summary>
    public static float[] SynthesizeHarmonicPlusNoise(
        float[][] logMel,
        float[]? f0Hz = null,
        float[]? voicedMask = null,
        int sampleRate = 24000,
        int fftSize = 1024,
        int hopLength = 256,
        float pitchShiftSemitones = 0f,
        int griffinLimIterations = 16,
        float formantShiftSemitones = 0f,
        float vibratoDepthSemitones = 0f,
        float vibratoRateHz = 5.5f,
        bool applyMastering = true)
    {
        if (logMel.Length == 0) return Array.Empty<float>();
        int numFrames = logMel.Length;
        int numSpecBins = fftSize / 2 + 1;
        double[][] targetMag = InvertMelToLinearMag(logMel, sampleRate, fftSize);
        float[] noiseTrack = SynthesizeFromLogMelGriffinLim(logMel, sampleRate, fftSize, hopLength, griffinLimIterations);

        int signalLen = noiseTrack.Length;
        float[] harmonicTrack = new float[signalLen];

        // Deterministic minimum-phase-like dispersion offsets prevent buzzsaw peak stacking
        double[] harmPhaseOffset = new double[49];
        var phRng = new Random(4099);
        for (int h = 1; h < harmPhaseOffset.Length; h++)
            harmPhaseOffset[h] = h <= 3 ? 0.0 : (phRng.NextDouble() * 2.0 - 1.0) * Math.Min(Math.PI, (h - 2) * 0.22);

        double pitchMul = Math.Pow(2.0, pitchShiftSemitones / 12.0);
        double invFormantMul = Math.Pow(2.0, -Math.Clamp(formantShiftSemitones, -8f, 8f) / 12.0);
        double vibDepth = Math.Clamp(vibratoDepthSemitones, 0f, 2.0f);
        double vibRate = Math.Clamp(vibratoRateHz, 1.0f, 12.0f);
        double nyquist = sampleRate * 0.46;
        double binPerHz = (double)fftSize / sampleRate;
        double phase = 0.0;

        for (int s = 0; s < signalLen; s++)
        {
            // Align with STFT frame centers (f * hopLength + fftSize / 2) so harmonics match noiseTrack with 0ms offset
            double framePos = Math.Clamp((s - fftSize * 0.5) / hopLength, 0.0, Math.Max(0, numFrames - 1));
            int f0Idx = Math.Clamp((int)framePos, 0, numFrames - 1);
            int f1Idx = Math.Min(numFrames - 1, f0Idx + 1);
            double frac = framePos - f0Idx;

            double curF0 = 165.0;
            double vWeight = 0.65;
            if (f0Hz != null && f0Hz.Length > 0)
            {
                float a = f0Hz[Math.Min(f0Idx, f0Hz.Length - 1)];
                float b = f0Hz[Math.Min(f1Idx, f0Hz.Length - 1)];
                curF0 = a > 30f && b > 30f ? a + (b - a) * frac : (a > 30f ? a : (b > 30f ? b : 0.0));
            }
            if (voicedMask != null && voicedMask.Length > 0)
            {
                float va = voicedMask[Math.Min(f0Idx, voicedMask.Length - 1)];
                float vb = voicedMask[Math.Min(f1Idx, voicedMask.Length - 1)];
                vWeight = Math.Clamp(va + (vb - va) * frac, 0.0, 1.0);
            }

            if (curF0 <= 30.0 || vWeight <= 0.05) continue;

            double vibMul = vibDepth > 0.001
                ? Math.Pow(2.0, (vibDepth * Math.Sin(2.0 * Math.PI * vibRate * s / sampleRate)) / 12.0)
                : 1.0;

            double shiftedF0 = Math.Clamp(curF0 * pitchMul * vibMul, 55.0, 1100.0);
            phase += 2.0 * Math.PI * shiftedF0 / sampleRate;
            if (phase > 2.0 * Math.PI) phase -= 2.0 * Math.PI;

            // Sum harmonic partials weighted directly by formant-warped linear spectral envelope
            int maxHarm = Math.Min(48, (int)(nyquist / shiftedF0));
            double sum = 0.0;
            var mag0 = targetMag[f0Idx];
            var mag1 = targetMag[f1Idx];
            for (int h = 1; h <= maxHarm; h++)
            {
                double freq = shiftedF0 * h;
                double envFreq = Math.Clamp(freq * invFormantMul, 20.0, nyquist);
                double binF = envFreq * binPerHz;
                int b0 = Math.Clamp((int)binF, 0, numSpecBins - 1);
                int b1 = Math.Min(numSpecBins - 1, b0 + 1);
                double bf = binF - b0;
                double m0 = mag0[b0] + (mag0[b1] - mag0[b0]) * bf;
                double m1 = mag1[b0] + (mag1[b1] - mag1[b0]) * bf;
                double envAmp = m0 + (m1 - m0) * frac;
                // Gentle natural high-frequency damping keeps voice warm instead of metallic
                double amp = envAmp / (1.0 + 0.025 * (h - 1));
                sum += amp * Math.Sin(phase * h + harmPhaseOffset[h]);
            }

            harmonicTrack[s] = (float)(sum * vWeight);
        }

        // Per-frame RMS gain matching (smoothly tracks speech loudness envelope without pumping silence)
        float[] frameGain = new float[numFrames];
        for (int f = 0; f < numFrames; f++)
        {
            int start = f * hopLength;
            int len = Math.Min(fftSize, signalLen - start);
            if (len <= 0) continue;
            float nRms = ScalarMath.Rms(noiseTrack.AsSpan(start, len));
            float hRms = ScalarMath.Rms(harmonicTrack.AsSpan(start, len));
            frameGain[f] = hRms > 1e-6f && nRms > 1e-6f ? Math.Clamp(nRms / hRms, 0f, 16f) : 0f;
        }
        // Smooth per-frame gain with 3-tap kernel to avoid zipper noise
        float[] smoothGain = (float[])frameGain.Clone();
        for (int f = 1; f < numFrames - 1; f++)
            smoothGain[f] = 0.25f * frameGain[f - 1] + 0.50f * frameGain[f] + 0.25f * frameGain[f + 1];

        // Blend harmonic track with high-pass-filtered noise on voiced frames (keeps breathiness, kills comb warble)
        float[] mixed = new float[signalLen];
        float prevNoise = 0f;
        for (int s = 0; s < signalLen; s++)
        {
            double fp = Math.Clamp((s - fftSize * 0.5) / hopLength, 0.0, Math.Max(0, numFrames - 1));
            int f0 = Math.Clamp((int)fp, 0, numFrames - 1);
            int f1 = Math.Min(numFrames - 1, f0 + 1);
            float frac = (float)(fp - f0);

            float g = smoothGain[f0] + (smoothGain[f1] - smoothGain[f0]) * frac;
            float v = 0.65f;
            if (voicedMask != null && voicedMask.Length > 0)
            {
                float va = voicedMask[Math.Min(f0, voicedMask.Length - 1)];
                float vb = voicedMask[Math.Min(f1, voicedMask.Length - 1)];
                v = Math.Clamp(va + (vb - va) * frac, 0f, 1f);
            }

            float nFull = noiseTrack[s];
            float nHigh = nFull - 0.82f * prevNoise; // ~2.2 kHz high-pass breath/sibilance component
            prevNoise = nFull;

            float harm = harmonicTrack[s] * g;
            // Smooth voicing crossfade eliminates clicks at voiced/unvoiced boundaries
            float voicedMix = Math.Clamp((v - 0.15f) / 0.45f, 0f, 1f);
            float voicedNoise = nHigh * 0.55f + nFull * (1f - v) * 0.45f;
            float noisePart = nFull * (1f - voicedMix) + voicedNoise * voicedMix;
            mixed[s] = harm * (0.90f * v) + noisePart * (1f - 0.55f * v);
        }

        return applyMastering
            ? ApplyBroadcastMastering(mixed, sampleRate, 70f, -18.5f)
            : NativeWavCodec.NormalizeAudio(mixed, -20.0f);
    }
}
