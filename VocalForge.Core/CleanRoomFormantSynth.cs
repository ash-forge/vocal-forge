// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

namespace VocalForge.Core;

/// <summary>
/// 100% zero-NuGet clean-room Klatt cascade/parallel articulatory formant speech &amp; singing synthesizer.
/// Maps the 49-token ARPAbet inventory to real acoustic phonetic targets (F1/F2/F3/F4 formants,
/// diphthongs, Rosenberg glottal excitation, nasal murmur, stop closures/bursts, and band-shaped
/// fricative/aspiration noise) with smooth coarticulation — producing intelligible human speech
/// natively on CPU without tonal warbling or external models.
/// </summary>
public static class CleanRoomFormantSynth
{
    private readonly record struct PhoneSpec(
        float F1, float F2, float F3,
        float B1, float B2, float B3,
        float F1End, float F2End, float F3End, // diphthong / glide targets (0 = steady)
        float DurationMs,
        float Av,        // voicing amplitude [0..1]
        float Ah,        // breath/aspiration amplitude [0..1]
        float Af,        // frication noise amplitude [0..1]
        float FricHz,    // fricative bandpass center frequency
        float FricBw,    // fricative bandpass bandwidth
        bool IsStop,
        bool IsNasal,
        bool IsSilence);

    private static readonly Dictionary<string, PhoneSpec> Table = new(StringComparer.OrdinalIgnoreCase)
    {
        // Control / pauses
        ["<pad>"] = Sil(0f),
        ["<bos>"] = Sil(18f),
        ["<eos>"] = Sil(40f),
        ["<sp>"]  = Sil(24f),
        [","]     = Sil(125f),
        ["."]     = Sil(210f),
        ["!"]     = Sil(195f),
        ["?"]     = Sil(195f),

        // Monophthong vowels (published Peterson-Barney / Klatt male-neutral acoustic targets)
        ["IY"] = Vowel(285, 2260, 2960, 55, 95, 160, 105),
        ["IH"] = Vowel(410, 1960, 2550, 60, 100, 160, 82),
        ["EH"] = Vowel(545, 1810, 2490, 65, 105, 165, 92),
        ["AE"] = Vowel(675, 1710, 2420, 75, 110, 175, 112),
        ["AA"] = Vowel(730, 1090, 2440, 80, 95, 170, 115),
        ["AO"] = Vowel(570,  850, 2410, 75, 90, 165, 112),
        ["AH"] = Vowel(610, 1220, 2440, 70, 100, 165, 82),
        ["UH"] = Vowel(440, 1030, 2250, 65, 95, 160, 85),
        ["UW"] = Vowel(310,  870, 2240, 60, 90, 160, 108),
        ["ER"] = Vowel(485, 1350, 1690, 65, 100, 145, 110), // signature low F3 for /r/

        // Diphthongs (smooth F1/F2/F3 trajectory from onset to glide target)
        ["EY"] = Diphthong(490, 1980, 2560, 310, 2260, 2900, 132),
        ["OW"] = Diphthong(510,  930, 2380, 340,  760, 2240, 132),
        ["AY"] = Diphthong(720, 1180, 2460, 350, 2120, 2780, 142),
        ["AW"] = Diphthong(700, 1160, 2420, 370,  820, 2260, 140),
        ["OY"] = Diphthong(540,  860, 2380, 350, 2100, 2750, 140),

        // Liquids & Glides
        ["L"]  = new(360, 1050, 2650, 65, 110, 180, 0, 0, 0, 72, 0.78f, 0.04f, 0.00f, 0, 0, false, false, false),
        ["R"]  = new(420, 1260, 1640, 65, 110, 150, 0, 0, 0, 74, 0.80f, 0.04f, 0.00f, 0, 0, false, false, false),
        ["W"]  = new(310,  680, 2220, 65,  95, 160, 0, 0, 0, 74, 0.82f, 0.04f, 0.00f, 0, 0, false, false, false),
        ["Y"]  = new(285, 2240, 2940, 60, 100, 170, 0, 0, 0, 68, 0.82f, 0.05f, 0.00f, 0, 0, false, false, false),

        // Nasals (warm low murmur + labial/alveolar/velar F2 locus)
        ["M"]  = new(265,  980, 2200, 70, 160, 220, 0, 0, 0, 76, 0.62f, 0.02f, 0.00f, 0, 0, false, true, false),
        ["N"]  = new(275, 1550, 2500, 70, 160, 220, 0, 0, 0, 70, 0.62f, 0.02f, 0.00f, 0, 0, false, true, false),
        ["NG"] = new(275, 1920, 2400, 70, 170, 230, 0, 0, 0, 82, 0.60f, 0.02f, 0.00f, 0, 0, false, true, false),

        // Unvoiced fricatives & breath /h/
        ["S"]  = new(350, 1700, 2600, 120, 160, 220, 0, 0, 0, 96, 0.00f, 0.04f, 0.78f, 6200, 1600, false, false, false),
        ["SH"] = new(350, 1950, 2500, 120, 160, 220, 0, 0, 0, 98, 0.00f, 0.05f, 0.75f, 3200, 1100, false, false, false),
        ["F"]  = new(350, 1200, 2300, 120, 160, 220, 0, 0, 0, 88, 0.00f, 0.08f, 0.42f, 5200, 2600, false, false, false),
        ["TH"] = new(350, 1500, 2450, 120, 160, 220, 0, 0, 0, 84, 0.00f, 0.08f, 0.36f, 4800, 2600, false, false, false),
        ["HH"] = new(550, 1500, 2500, 110, 150, 210, 0, 0, 0, 72, 0.00f, 0.58f, 0.10f, 2200, 1800, false, false, false),

        // Voiced fricatives
        ["Z"]  = new(320, 1700, 2600, 100, 150, 210, 0, 0, 0, 84, 0.52f, 0.04f, 0.58f, 6000, 1600, false, false, false),
        ["ZH"] = new(320, 1950, 2500, 100, 150, 210, 0, 0, 0, 84, 0.55f, 0.04f, 0.54f, 3100, 1100, false, false, false),
        ["V"]  = new(310, 1180, 2300,  95, 140, 200, 0, 0, 0, 74, 0.58f, 0.04f, 0.28f, 4800, 2400, false, false, false),
        ["DH"] = new(320, 1500, 2450,  95, 140, 200, 0, 0, 0, 64, 0.58f, 0.04f, 0.24f, 4500, 2400, false, false, false),

        // Unvoiced plosives (closure + burst + aspiration)
        ["P"]  = new(250,  850, 2150, 90, 140, 200, 0, 0, 0, 76, 0.00f, 0.32f, 0.36f, 1200,  900, true, false, false),
        ["T"]  = new(250, 1750, 2650, 90, 140, 200, 0, 0, 0, 74, 0.00f, 0.36f, 0.52f, 4200, 1600, true, false, false),
        ["K"]  = new(250, 2100, 2600, 90, 140, 200, 0, 0, 0, 78, 0.00f, 0.36f, 0.48f, 2400, 1200, true, false, false),

        // Voiced plosives (voiced murmur closure + gentle release burst)
        ["B"]  = new(240,  850, 2150, 85, 130, 190, 0, 0, 0, 64, 0.48f, 0.06f, 0.22f, 1100,  850, true, false, false),
        ["D"]  = new(240, 1750, 2650, 85, 130, 190, 0, 0, 0, 62, 0.48f, 0.06f, 0.30f, 3900, 1500, true, false, false),
        ["G"]  = new(240, 2050, 2550, 85, 130, 190, 0, 0, 0, 66, 0.48f, 0.06f, 0.28f, 2200, 1100, true, false, false),

        // Affricates
        ["CH"] = new(280, 1950, 2550, 100, 150, 210, 0, 0, 0, 96, 0.00f, 0.14f, 0.68f, 3300, 1200, true, false, false),
        ["JH"] = new(280, 1950, 2550, 100, 150, 210, 0, 0, 0, 90, 0.50f, 0.08f, 0.46f, 3100, 1200, true, false, false)
    };

    private static PhoneSpec Sil(float ms) =>
        new(500, 1500, 2500, 100, 140, 200, 0, 0, 0, ms, 0, 0, 0, 0, 0, false, false, true);

    private static PhoneSpec Vowel(float f1, float f2, float f3, float b1, float b2, float b3, float ms) =>
        new(f1, f2, f3, b1, b2, b3, 0, 0, 0, ms, 1.0f, 0.05f, 0f, 0, 0, false, false, false);

    private static PhoneSpec Diphthong(float f1, float f2, float f3, float f1e, float f2e, float f3e, float ms) =>
        new(f1, f2, f3, 70, 105, 165, f1e, f2e, f3e, ms, 1.0f, 0.05f, 0f, 0, 0, false, false, false);

    private struct Resonator
    {
        private double _a, _b, _c, _y1, _y2;

        public void Configure(double freqHz, double bwHz, double sampleRate)
        {
            freqHz = Math.Clamp(freqHz, 60.0, sampleRate * 0.46);
            bwHz = Math.Clamp(bwHz, 25.0, sampleRate * 0.35);
            double r = Math.Exp(-Math.PI * bwHz / sampleRate);
            _c = -(r * r);
            _b = 2.0 * r * Math.Cos(2.0 * Math.PI * freqHz / sampleRate);
            _a = 1.0 - _b - _c;
        }

        public double Process(double x)
        {
            double y = _a * x + _b * _y1 + _c * _y2;
            _y2 = _y1;
            _y1 = y;
            return y;
        }
    }

    private struct BandpassFilter
    {
        private double _b0, _b2, _a1, _a2, _x1, _x2, _y1, _y2;

        public void Configure(double centerHz, double bwHz, double sampleRate)
        {
            centerHz = Math.Clamp(centerHz, 200.0, sampleRate * 0.45);
            bwHz = Math.Clamp(bwHz, 120.0, sampleRate * 0.4);
            double w0 = 2.0 * Math.PI * centerHz / sampleRate;
            double q = Math.Max(0.4, centerHz / bwHz);
            double alpha = Math.Sin(w0) / (2.0 * q);
            double a0 = 1.0 + alpha;
            _b0 = alpha / a0;
            _b2 = -alpha / a0;
            _a1 = (-2.0 * Math.Cos(w0)) / a0;
            _a2 = (1.0 - alpha) / a0;
        }

        public double Process(double x)
        {
            double y = _b0 * x + _b2 * _x2 - _a1 * _y1 - _a2 * _y2;
            _x2 = _x1; _x1 = x;
            _y2 = _y1; _y1 = y;
            return y;
        }
    }

    /// <summary>
    /// Synthesizes intelligible 24 kHz English speech (or melody-guided singing) directly from ARPAbet token IDs
    /// using a Rosenberg glottal pulse source, 4-stage cascaded Klatt formant resonators with smooth coarticulation,
    /// stop closures/bursts, nasal murmur, and band-limited fricative noise.
    /// </summary>
    public static (float[] Audio, float[][] LogMel, float[] F0Hz) Synthesize(
        int[] tokenIds,
        float baseF0Hz = 165f,
        float speed = 1.0f,
        float pitchShiftSemitones = 0f,
        float formantShiftSemitones = 0f,
        float vibratoDepthSemitones = 0.08f,
        float vibratoRateHz = 5.4f,
        string? melodyScore = null,
        SpeakerReferenceProfile? referenceTimbre = null,
        float referenceBlend = 0.35f,
        bool applyMastering = true,
        int sampleRate = 24000)
    {
        speed = Math.Clamp(speed, 0.45f, 2.4f);
        double pitchMul = Math.Pow(2.0, Math.Clamp(pitchShiftSemitones, -12f, 12f) / 12.0);
        double effBaseF0 = Math.Clamp(baseF0Hz * pitchMul, 65.0, 560.0);

        // Natural vocal tract scaling correlates subtly with pitch range unless explicitly overridden
        double tractScale = baseF0Hz > 195f ? 1.13 : (baseF0Hz < 145f ? 0.94 : 1.02);
        tractScale *= Math.Pow(2.0, Math.Clamp(formantShiftSemitones, -6f, 6f) / 12.0);

        // Build per-token timeline with lookahead for /HH/ aspiration coloring & question intonation
        var segs = new List<(PhoneSpec Spec, int Samples, bool IsQuestionEnd)>(tokenIds.Length);
        bool endsWithQuestion = tokenIds.Any(id => id >= 0 && id < CleanRoomG2p.Inventory.Length && CleanRoomG2p.Inventory[id] == "?");

        for (int i = 0; i < tokenIds.Length; i++)
        {
            string tok = tokenIds[i] >= 0 && tokenIds[i] < CleanRoomG2p.Inventory.Length
                ? CleanRoomG2p.Inventory[tokenIds[i]]
                : "<sp>";
            PhoneSpec spec = Table.TryGetValue(tok, out var found) ? found : Sil(30f);

            // /HH/ anticipates the upcoming vowel's vocal-tract formants
            if (tok == "HH" && i + 1 < tokenIds.Length)
            {
                string nextTok = tokenIds[i + 1] >= 0 && tokenIds[i + 1] < CleanRoomG2p.Inventory.Length
                    ? CleanRoomG2p.Inventory[tokenIds[i + 1]]
                    : "";
                if (Table.TryGetValue(nextTok, out var nextSpec) && nextSpec.Av > 0.7f)
                    spec = spec with { F1 = nextSpec.F1, F2 = nextSpec.F2, F3 = nextSpec.F3 };
            }

            // Natural conversational pacing (~165 wpm at speed=1.0), sustained vowels when singing melody
            float durMs = spec.DurationMs / (speed * 1.22f);
            if (!string.IsNullOrWhiteSpace(melodyScore) && spec.Av >= 0.8f)
                durMs *= 1.55f;
            int len = Math.Max(0, (int)Math.Round(durMs * sampleRate / 1000.0));
            if (len > 0)
                segs.Add((spec, len, endsWithQuestion));
        }

        int totalSamples = segs.Sum(s => s.Samples);
        if (totalSamples < 400) totalSamples = 400;

        int estFrames = Math.Max(8, totalSamples / 256 + 1);
        float[]? melodyF0 = VocalDspProfiler.ParseMelodyContour(melodyScore, estFrames, sampleRate, 256);

        float[] audio = new float[totalSamples];
        Resonator r1 = default, r2 = default, r3 = default, r4 = default, rNasal = default;
        BandpassFilter fricBp = default;
        rNasal.Configure(265.0 * tractScale, 85.0, sampleRate);
        r4.Configure(3550.0 * tractScale, 260.0, sampleRate);

        double curF1 = 500 * tractScale, curF2 = 1500 * tractScale, curF3 = 2500 * tractScale;
        double curB1 = 70, curB2 = 105, curB3 = 165;
        double curAv = 0, curAh = 0, curAf = 0;

        double glottalPhase = 0.0;
        double prevGlottal = 0.0;
        double lpNoise = 0.0;
        var rng = new Random(202603);
        int cursor = 0;
        double vibDepth = Math.Clamp(vibratoDepthSemitones, 0f, 1.5f);
        double vibRate = Math.Clamp(vibratoRateHz, 2.0f, 10.0f);

        // Smooth coarticulation time constant (~22 ms for natural formant transitions)
        const double smoothStep = 32; // update biquad coeffs every 32 samples (~1.33 ms)
        double coeffAlpha = 1.0 - Math.Exp(-smoothStep / (sampleRate * 0.020));

        for (int si = 0; si < segs.Count; si++)
        {
            var (sp, len, isQ) = segs[si];
            PhoneSpec nextSp = si + 1 < segs.Count ? segs[si + 1].Spec : sp;

            for (int n = 0; n < len && cursor < totalSamples; n++, cursor++)
            {
                double u = len > 1 ? (double)n / (len - 1) : 0.5;
                double globalPos = (double)cursor / totalSamples;

                // Target formants with diphthong glide & anticipation toward next phoneme
                double tf1 = sp.F1End > 0 ? sp.F1 + (sp.F1End - sp.F1) * Math.Clamp((u - 0.15) / 0.70, 0.0, 1.0) : sp.F1;
                double tf2 = sp.F2End > 0 ? sp.F2 + (sp.F2End - sp.F2) * Math.Clamp((u - 0.15) / 0.70, 0.0, 1.0) : sp.F2;
                double tf3 = sp.F3End > 0 ? sp.F3 + (sp.F3End - sp.F3) * Math.Clamp((u - 0.15) / 0.70, 0.0, 1.0) : sp.F3;

                // Subtle coarticulation pull in final 20% of segment
                if (!sp.IsSilence && !nextSp.IsSilence && u > 0.80)
                {
                    double pull = (u - 0.80) / 0.20 * 0.25;
                    tf1 = tf1 * (1.0 - pull) + nextSp.F1 * pull;
                    tf2 = tf2 * (1.0 - pull) + nextSp.F2 * pull;
                    tf3 = tf3 * (1.0 - pull) + nextSp.F3 * pull;
                }

                tf1 *= tractScale;
                tf2 *= tractScale;
                tf3 *= tractScale;

                // Stop consonant internal envelope: 55% closure -> 20% release burst -> 25% VOT aspiration
                double segAv = sp.Av;
                double segAh = sp.Ah;
                double segAf = sp.Af;
                if (sp.IsStop)
                {
                    if (u < 0.55)
                    {
                        segAv = sp.Av * 0.45; // voiced pre-voicing murmur only for B/D/G
                        segAh = 0.0;
                        segAf = 0.0;
                    }
                    else if (u < 0.75)
                    {
                        segAv = sp.Av * 0.35;
                        segAh = sp.Ah * 0.5;
                        segAf = sp.Af * 1.35; // crisp plosive release burst
                    }
                    else
                    {
                        segAv = sp.Av * 0.85;
                        segAh = sp.Ah * 0.9;
                        segAf = sp.Af * 0.15;
                    }
                }
                else if (sp.IsSilence)
                {
                    segAv = 0; segAh = 0; segAf = 0;
                }
                else
                {
                    // Gentle onset/offset envelope on vowels and fricatives
                    double edge = 1.0;
                    if (u < 0.08) edge = u / 0.08;
                    else if (u > 0.92) edge = (1.0 - u) / 0.08;
                    segAv *= (0.35 + 0.65 * edge);
                    segAf *= (0.20 + 0.80 * edge);
                }

                // Update filter coefficients every 32 samples (~1.3 ms) for crispness + speed
                if ((cursor & 31) == 0)
                {
                    curF1 += coeffAlpha * (tf1 - curF1);
                    curF2 += coeffAlpha * (tf2 - curF2);
                    curF3 += coeffAlpha * (tf3 - curF3);
                    curB1 += coeffAlpha * (sp.B1 - curB1);
                    curB2 += coeffAlpha * (sp.B2 - curB2);
                    curB3 += coeffAlpha * (sp.B3 - curB3);

                    r1.Configure(curF1, curB1, sampleRate);
                    r2.Configure(curF2, curB2, sampleRate);
                    r3.Configure(curF3, curB3, sampleRate);
                    if (sp.FricHz > 100f)
                        fricBp.Configure(sp.FricHz * Math.Clamp(tractScale, 0.82, 1.22), sp.FricBw, sampleRate);
                }

                // Smooth amplitude envelopes per-sample to eliminate clicks
                curAv += 0.018 * (segAv - curAv);
                curAh += 0.025 * (segAh - curAh);
                curAf += 0.030 * (segAf - curAf);

                // Pitch contour: melody score OR natural declarative/question intonation declination
                double instF0;
                if (melodyF0 != null)
                {
                    int fIdx = Math.Clamp(cursor / 256, 0, melodyF0.Length - 1);
                    float mHz = melodyF0[fIdx];
                    instF0 = mHz > 40f ? mHz * pitchMul : effBaseF0;
                }
                else
                {
                    // Natural English prosody: slight rise early, gentle declination, optional question upturn
                    double prosody = 1.0 + 0.08 * Math.Sin(Math.PI * Math.Min(1.0, globalPos * 1.15)) - 0.14 * globalPos;
                    if (isQ && globalPos > 0.78)
                        prosody += 0.24 * ((globalPos - 0.78) / 0.22);
                    // Micro-prosodic pitch lift on stressed vowels
                    double micro = 1.0 + 0.015 * Math.Sin(2.0 * Math.PI * 2.1 * cursor / sampleRate);
                    instF0 = effBaseF0 * prosody * micro;
                }

                if (vibDepth > 0.005)
                {
                    double vibMul = Math.Pow(2.0, (vibDepth * Math.Sin(2.0 * Math.PI * vibRate * cursor / sampleRate)) / 12.0);
                    instF0 *= vibMul;
                }
                // Subtle human vocal-fold micro-jitter (~0.4%) reduces mechanical periodicity
                double jitter = 1.0 + (rng.NextDouble() - 0.5) * 0.008;
                instF0 = Math.Clamp(instF0 * jitter, 60.0, 950.0);

                // Rosenberg glottal pulse wave (open phase 0..0.48, return phase 0.48..0.64, closed 0.64..1.0)
                // Differentiated lip-radiation pulse gives natural warm human vocal spectrum (-6 dB/oct + formants)
                glottalPhase += instF0 / sampleRate;
                if (glottalPhase >= 1.0) glottalPhase -= 1.0;

                double g;
                const double tOpen = 0.48;
                const double tClose = 0.65;
                if (glottalPhase < tOpen)
                    g = 0.5 * (1.0 - Math.Cos(Math.PI * glottalPhase / tOpen));
                else if (glottalPhase < tClose)
                    g = Math.Cos(0.5 * Math.PI * (glottalPhase - tOpen) / (tClose - tOpen));
                else
                    g = 0.0;

                // Lip radiation derivative (pre-emphasis on glottal flow)
                double glottalRad = (g - prevGlottal) * 14.0;
                prevGlottal = g;

                // White + gentle pink-tinted noise source for warm breathiness & frication
                double white = rng.NextDouble() * 2.0 - 1.0;
                lpNoise = 0.78 * lpNoise + 0.22 * white;

                // Cascade vocal tract filter (glottal + subtle natural vocal breathiness + aspiration -> F1..F4)
                double breath = curAv * lpNoise * 0.055;
                double tractIn = curAv * glottalRad + breath + curAh * lpNoise * 0.55;
                double vocal = r4.Process(r3.Process(r2.Process(r1.Process(tractIn))));

                // Add nasal murmur on M/N/NG
                if (sp.IsNasal)
                    vocal = vocal * 0.35 + rNasal.Process(curAv * glottalRad) * 0.95;

                // Parallel frication channel (S, SH, F, TH, Z, ZH, stop bursts)
                double fric = curAf > 0.002 ? fricBp.Process(white) * curAf * 0.58 : 0.0;

                audio[cursor] = (float)(vocal * 0.28 + fric);
            }
        }

        // Optional reference speaker spectral tilt EQ (adapts timbre toward a real speaker WAV via soft mel-tilt)
        if (referenceTimbre != null && referenceBlend > 0.05f)
        {
            float[][] srcMel = VocalDspProfiler.ComputeLogMelSpectrogram(audio, sampleRate, 1024, 256, 80);
            var (f0Est, voicedEst, _) = VocalDspProfiler.ExtractFramePitchAndEnergy(audio, sampleRate, 256, srcMel.Length);
            float[][] adapted = VocalDspProfiler.ApplyReferenceTimbreAdaptation(srcMel, referenceTimbre, Math.Clamp(referenceBlend, 0f, 0.65f));
            audio = VocalDspProfiler.SynthesizeHarmonicPlusNoise(
                adapted, f0Est, voicedEst, sampleRate, 1024, 256,
                pitchShiftSemitones: 0f, griffinLimIterations: 18,
                formantShiftSemitones: 0f, vibratoDepthSemitones: 0f,
                applyMastering: applyMastering);
        }
        else if (applyMastering)
        {
            audio = VocalDspProfiler.ApplyBroadcastMastering(audio, sampleRate, 70f, -18.5f);
        }

        float[][] outMel = VocalDspProfiler.ComputeLogMelSpectrogram(audio, sampleRate, 1024, 256, 80);
        var (outF0, _, _) = VocalDspProfiler.ExtractFramePitchAndEnergy(audio, sampleRate, 256, outMel.Length);
        return (audio, outMel, outF0);
    }
}
