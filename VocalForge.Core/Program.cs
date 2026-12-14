// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace VocalForge.Core;

public static class Program
{
    private static readonly JsonSerializerOptions PrettyJson = new() { WriteIndented = true };

    public static int Main(string[] args)
    {
        if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
        {
            PrintHelp();
            return 0;
        }

        string cmd = args[0].ToLowerInvariant();
        string[] rest = args.Skip(1).ToArray();

        try
        {
            return cmd switch
            {
                "doctor" => RunDoctor(),
                "blueprint" => RunBlueprint(rest),
                "g2p" => RunG2p(rest),
                "audit" => RunAudit(rest),
                "curate" or "slice" => RunCurate(rest),
                "train-cpu" or "train" => RunTrainCpu(rest),
                "demo-train" => RunDemoTrain(rest),
                "install-neural" => RunInstallNeural(),
                "synth" or "speak" => RunSynth(rest),
                "convert" or "vc" => RunConvert(rest),
                "haven-check" => RunHavenCheck(rest),
                "inspect" => RunInspect(rest),
                "emit-kernel" => RunEmitKernel(rest),
                "serve" => RunServeAsync(rest).GetAwaiter().GetResult(),
                _ => UnknownCommand(cmd)
            };
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[VocalForge] Error: {ex.Message}");
            return 1;
        }
    }

    private static void PrintHelp()
    {
        Console.WriteLine("""
Vocal Forge (vocal-forge) v0.3.0 — Clean-Room .NET 10 Voice, TTS & Singing Timbre Studio
Copyright (C) 2026 Daniel Elliott / Barrer Software (AGPLv3 | Commercial)

Commands:
  doctor                                   Verify .NET 10 runtime, SIMD lanes, G2P & workspace readiness
  blueprint [--arch <name>] [--save <f>]   Compute parameter/VRAM/GFLOPs estimates (TinyFlow|HavenVoice|SingingTimbreLora)
  g2p "<text>" [--speed 1.0]               Normalize text & encode to ARPAbet phonemes, token IDs & duration
  audit <wav_or_dir> [--min-snr 15]        Measure sample rate, RMS/peak dBFS, clipping, SNR, F0 pitch & mel frames
  curate <src_dir> <out_dir> [options]     VAD-slice, anti-aliased 24 kHz resample, normalize, multi-speaker tag & pack tar
       [--no-tar] [--min-snr 12] [--enforce-snr] [--speaker <name>] [--transcribe-url <url>]
       [--whisper-cli <bin> --whisper-model <model.bin>]
  train-cpu <manifest_dir> <out_dir>       Run zero-Python SIMD VFMEL003 residual Flow-Matching + CFG trainer
       [--steps 120] [--lr 0.003] [--hidden 128] [--resume <ckpt.vfckpt>]
  demo-train [out_dir] [--steps 90]        Generate synthetic 2-speaker corpus, curate & train a VFMEL003 test voice
  synth <ckpt.vfckpt> "<text>" <out.wav>   Synthesize speech/singing via Heun ODE + CFG + HNM / Fast Griffin-Lim vocoder
       [--speaker default] [--speed 1.0] [--pitch 0] [--formant 0] [--vibrato 0.14] [--cfg 1.6]
       [--melody "C4:0.4 E4:0.4 G4:0.8"] [--ref <speaker.wav>] [--f0 0] [--frames 0] [--ode-steps 14] [--vocoder hnm|gl]
  convert <in.wav> <out.wav> [options]     Voice-to-Voice pitch, vocal-tract formant shift & reference timbre transfer
       [--pitch 0] [--formant 0] [--vibrato 0] [--ref <target_speaker.wav>] [--blend 0.55]
  haven-check [url]                        Probe live haven-server-cs health (default http://127.0.0.1:18799)
  inspect <file.vfckpt|file.safetensors>   Inspect checkpoint headers, tensor shapes, speakers & SHA-256
  emit-kernel <data_dir> <out_dir>         Emit production PyTorch CUDA / Cloud TPU (torch_xla) Flow-Matching DiT script
       [--arch TinyFlow|HavenVoice|SingingTimbreLora]
  serve [options]                          Launch zero-NuGet REST, OpenAI /v1/audio/speech & Web Workbench
       [--host 127.0.0.1] [--port 18940] [--workspace <dir>] [--api-key <key>] [--model <ckpt.vfckpt>] [--open]
  test                                     Execute Vocal Forge DSP, G2P, VAD, Flow-Matching, VC & API verification suite
""");
    }

    private static int UnknownCommand(string cmd)
    {
        Console.Error.WriteLine($"Unknown command '{cmd}'. Run with --help for usage.");
        return 1;
    }

    private static int RunDoctor()
    {
        string simd = ScalarMath.IsHardwareAccelerated ? $"SIMD {ScalarMath.SimdWidth}x f32" : "Scalar";
        Console.WriteLine($"Vocal Forge v0.3.0 | Runtime={Environment.Version} | Cores={Environment.ProcessorCount} | {simd} | Zero-NuGet Native BCL");
        var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
        var est = VocalBlueprint.Estimate(cfg);
        Console.WriteLine($"Default Preset ({est.ArchitectureName}): {est.TotalParameters:N0} params | BF16={est.WeightsBf16Mb:F1} MB | Target={est.RecommendedTargetHardware}");
        Console.WriteLine($"Clean-Room G2P Inventory: {CleanRoomG2p.Inventory.Length} tokens | Mel={cfg.MelBins} bins @ {cfg.SampleRate} Hz");
        var ckpts = VocalCheckpointInspector.DiscoverCheckpoints(Directory.GetCurrentDirectory(), 16);
        var neural = NeuralKokoroEngine.GetStatus();
        Console.WriteLine($"Studio Neural Voice Pack (Kokoro-82M ONNX): {(neural.Installed ? $"READY ({neural.Voices.Count} voices)" : "Not installed (run 'install-neural')")}");
        Console.WriteLine($"Workspace Checkpoints Discovered: {ckpts.Count}");
        return 0;
    }

    private static int RunBlueprint(string[] args)
    {
        VocalModelArchitecture arch = VocalModelArchitecture.HavenVoice;
        string? savePath = null;

        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--arch" && i + 1 < args.Length && Enum.TryParse<VocalModelArchitecture>(args[++i], true, out var parsed))
                arch = parsed;
            else if (args[i] == "--save" && i + 1 < args.Length)
                savePath = args[++i];
        }

        var cfg = VocalBlueprint.CreatePreset(arch);
        var est = VocalBlueprint.Estimate(cfg);
        Console.WriteLine(JsonSerializer.Serialize(new { config = cfg, estimate = est }, PrettyJson));
        if (!string.IsNullOrWhiteSpace(savePath))
        {
            VocalBlueprint.SaveProject(savePath, cfg);
            Console.WriteLine($"Saved project blueprint: {savePath}");
        }
        return 0;
    }

    private static int RunG2p(string[] args)
    {
        float speed = 1.0f;
        var textParts = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--speed" && i + 1 < args.Length && float.TryParse(args[++i], CultureInfo.InvariantCulture, out float sp))
                speed = Math.Clamp(sp, 0.4f, 2.5f);
            else
                textParts.Add(args[i]);
        }

        string text = textParts.Count > 0 ? string.Join(' ', textParts) : "Hello Daniel, Haven Vocal Forge online at 24kHz.";
        string normalized = CleanRoomG2p.NormalizeText(text);
        var (phonemes, ids) = CleanRoomG2p.Encode(text);
        int estFrames = CleanRoomG2p.EstimateNaturalFrameCount(ids, speed);
        Console.WriteLine($"Text      : {text}");
        Console.WriteLine($"Normalized: {normalized}");
        Console.WriteLine($"Phonemes  : {phonemes}");
        Console.WriteLine($"Tokens    : [{string.Join(", ", ids)}] ({ids.Length} tokens, ~{estFrames * 256.0 / 24000.0:F2}s @ {speed:F2}x)");
        return 0;
    }

    private static int RunAudit(string[] args)
    {
        if (args.Length == 0) throw new ArgumentException("Specify a WAV file or directory.");
        string target = args[0];
        float minSnr = 15.0f;
        for (int i = 1; i < args.Length - 1; i++)
            if (args[i] == "--min-snr" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float parsed)) minSnr = parsed;

        IEnumerable<string> files = Directory.Exists(target)
            ? Directory.EnumerateFiles(target, "*.wav", SearchOption.AllDirectories)
            : [target];

        foreach (string f in files)
        {
            WavAudioData wav = NativeWavCodec.ReadWav(f);
            VocalAudioProfile p = VocalDspProfiler.Analyze(wav, f, minSnr);
            Console.WriteLine($"{Path.GetFileName(f)} | {p.SampleRate}Hz {p.OriginalChannels}ch {p.BitsPerSample}bit | {p.DurationSeconds:F2}s | RMS={p.RmsDbfs:F1}dBFS | Peak={p.PeakDbfs:F1}dBFS | SNR={p.EstimatedSnrDb:F1}dB | F0={p.MedianF0Hz:F1}Hz ({p.VoicedRatio:P0}) | Pass={p.PassesHygiene}");
            foreach (string w in p.Warnings) Console.WriteLine($"  WARNING: {w}");
        }
        return 0;
    }

    private static int RunCurate(string[] args)
    {
        if (args.Length < 2) throw new ArgumentException("Usage: curate <src_dir> <out_dir> [--no-tar] [--min-snr 12] [--enforce-snr] [--speaker <name>]");
        string src = args[0], dst = args[1];
        var opts = new DatasetCurateOptions();

        for (int i = 2; i < args.Length; i++)
        {
            if (args[i].Equals("--no-tar", StringComparison.OrdinalIgnoreCase)) opts.PackTarShard = false;
            else if (args[i].Equals("--enforce-snr", StringComparison.OrdinalIgnoreCase)) opts.EnforceMinSnr = true;
            else if (args[i] == "--min-snr" && i + 1 < args.Length && float.TryParse(args[++i], CultureInfo.InvariantCulture, out float snr)) opts.MinSnrDb = snr;
            else if (args[i] == "--speaker" && i + 1 < args.Length) opts.DefaultSpeaker = args[++i];
            else if (args[i] == "--transcribe-url" && i + 1 < args.Length) opts.TranscribeEndpointUrl = args[++i];
            else if (args[i] == "--transcribe-key" && i + 1 < args.Length) opts.TranscribeApiKey = args[++i];
            else if (args[i] == "--whisper-cli" && i + 1 < args.Length) opts.WhisperCliPath = args[++i];
            else if (args[i] == "--whisper-model" && i + 1 < args.Length) opts.WhisperModelPath = args[++i];
        }

        var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
        DatasetBuildReport report = VoiceDatasetFoundry.BuildDataset(src, dst, cfg, opts.PackTarShard, opts, msg => Console.WriteLine($"[curate] {msg}"));
        Console.WriteLine(JsonSerializer.Serialize(report, PrettyJson));
        return 0;
    }

    private static int RunTrainCpu(string[] args)
    {
        if (args.Length < 2) throw new ArgumentException("Usage: train-cpu <manifest_dir> <out_dir> [--steps 120] [--lr 0.003] [--hidden 128] [--resume <ckpt>]");
        string dataDir = args[0], outDir = args[1];
        int steps = 120;
        float lr = 3e-3f;
        int hiddenDim = 128;
        string? resumePath = null;

        for (int i = 2; i < args.Length - 1; i++)
        {
            if (args[i] == "--steps" && int.TryParse(args[i + 1], out int s)) { steps = Math.Max(1, s); i++; }
            else if (args[i] == "--lr" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float parsedLr)) { lr = Math.Clamp(parsedLr, 1e-6f, 0.1f); i++; }
            else if (args[i] == "--hidden" && int.TryParse(args[i + 1], out int h)) { hiddenDim = Math.Clamp(h, 32, 512); i++; }
            else if (args[i] == "--resume") { resumePath = args[++i]; }
        }

        string manifestPath = Path.Combine(dataDir, "manifest.jsonl");
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException("Dataset manifest.jsonl not found; run 'curate' first.", manifestPath);

        var corpus = VocalForgeApiServer.LoadTrainingSamplesFromManifest(dataDir, manifestPath);
        NativeVocalTrainer trainer = !string.IsNullOrWhiteSpace(resumePath) && File.Exists(resumePath)
            ? NativeVocalTrainer.LoadCheckpoint(resumePath)
            : new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 24, hiddenDim: hiddenDim, melBins: 80);

        var summary = trainer.TrainOnSamples(corpus, outDir, steps, lr, onStep: m =>
        {
            if (m.Step == 1 || m.Step % 20 == 0 || m.Step == m.TotalSteps)
                Console.WriteLine($"Step {m.Step}/{m.TotalSteps} | FlowLoss={m.FlowLoss:F4} | LR={m.LearningRate:F5} | {m.StepTimeMs:F1}ms");
        });
        Console.WriteLine(JsonSerializer.Serialize(summary, PrettyJson));
        return 0;
    }

    private static int RunInstallNeural()
    {
        var st = NeuralKokoroEngine.EnsureInstalledAsync(msg => Console.WriteLine($"[neural] {msg}")).GetAwaiter().GetResult();
        Console.WriteLine(JsonSerializer.Serialize(st, PrettyJson));
        return 0;
    }

    private static int RunSynth(string[] args)
    {
        if (args.Length < 2) throw new ArgumentException("Usage: synth <ckpt.vfckpt|neural> \"<text>\" <out.wav> [--speaker ash|daniel|af_heart|0.6*af_heart+0.4*af_bella] [--speed 1.0] [--pitch 0] [--formant 0] [--vocoder neural|articulatory|hnm|gl]");
        string ckpt = args[0], text = args[1], outWav = args.Length >= 3 && !args[2].StartsWith("--") ? args[2] : "speech.wav";
        int optStart = args.Length >= 3 && !args[2].StartsWith("--") ? 3 : 2;
        var opts = new VocalSynthOptions();

        for (int i = optStart; i < args.Length - 1; i++)
        {
            if (args[i] == "--frames" && int.TryParse(args[i + 1], out int f)) { opts.Frames = Math.Clamp(f, 0, 1536); i++; }
            else if (args[i] == "--speaker" || args[i] == "--voice") { opts.SpeakerId = args[++i]; }
            else if (args[i] == "--speed" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float sp)) { opts.Speed = Math.Clamp(sp, 0.4f, 2.5f); i++; }
            else if (args[i] == "--pitch" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float ps)) { opts.PitchShiftSemitones = Math.Clamp(ps, -12f, 12f); i++; }
            else if (args[i] == "--formant" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float fm)) { opts.FormantShiftSemitones = Math.Clamp(fm, -6f, 6f); i++; }
            else if (args[i] == "--vibrato" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float vb)) { opts.VibratoDepthSemitones = Math.Clamp(vb, 0f, 1.5f); i++; }
            else if (args[i] == "--cfg" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float cg)) { opts.CfgScale = Math.Clamp(cg, 1f, 4f); i++; }
            else if (args[i] == "--melody") { opts.MelodyScore = args[++i]; }
            else if (args[i] == "--ref") { opts.ReferenceWavPath = args[++i]; }
            else if (args[i] == "--f0" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float f0)) { opts.TargetF0Hz = Math.Clamp(f0, 0f, 700f); i++; }
            else if (args[i] == "--ode-steps" && int.TryParse(args[i + 1], out int ode)) { opts.OdeSteps = Math.Clamp(ode, 2, 48); i++; }
            else if (args[i] == "--vocoder")
            {
                string v = args[++i].ToLowerInvariant();
                opts.Vocoder = v switch
                {
                    "gl" or "griffin-lim" or "fastgriffinlim" => VocoderMode.FastGriffinLim,
                    "hnm" or "harmonic" or "harmonicplusnoise" => VocoderMode.HarmonicPlusNoise,
                    "articulatory" or "klatt" or "formant" => VocoderMode.ArticulatoryHybrid,
                    _ => VocoderMode.NeuralKokoro
                };
            }
        }

        NativeVocalTrainer model = !ckpt.Equals("neural", StringComparison.OrdinalIgnoreCase) && File.Exists(ckpt)
            ? NativeVocalTrainer.LoadCheckpoint(ckpt)
            : new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, 24, 64, 80);

        var (audio, _, _, phonemes) = model.SynthesizeAudio(text, opts);
        NativeWavCodec.WriteWavPcm16(outWav, audio, 24000);
        Console.WriteLine($"Synthesized {audio.Length / 24000.0:F2}s ({opts.Vocoder}, voice={opts.SpeakerId}, pitch={opts.PitchShiftSemitones:+0.#;-0.#;0}st, formant={opts.FormantShiftSemitones:+0.#;-0.#;0}st) -> {outWav}");
        Console.WriteLine($"Phonemes/IPA: {phonemes}");
        return 0;
    }

    private static int RunDemoTrain(string[] args)
    {
        string outRoot = args.Length > 0 && !args[0].StartsWith("--") ? args[0] : Path.Combine(Directory.GetCurrentDirectory(), "demo_voice_run");
        int steps = 90;
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i] == "--steps" && int.TryParse(args[i + 1], out int s)) steps = Math.Clamp(s, 20, 2000);

        string rawDir = Path.Combine(outRoot, "raw");
        string curDir = Path.Combine(outRoot, "curated_24k");
        string modelDir = Path.Combine(outRoot, "model");

        var (_, clips, speakers) = VocalDspProfiler.GenerateSyntheticDemoCorpus(rawDir);
        Console.WriteLine($"[demo-train] Generated {clips} synthetic formant clips for speakers: {string.Join(", ", speakers)}");
        var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
        cfg.MinClipSec = 0.8f;
        var rep = VoiceDatasetFoundry.BuildDataset(rawDir, curDir, cfg, true, new DatasetCurateOptions { PackTarShard = true, SilenceThresholdDbfs = -40f });
        Console.WriteLine($"[demo-train] Curated {rep.SegmentsExported} segments -> {rep.ManifestJsonlPath}");

        var samples = VocalForgeApiServer.LoadTrainingSamplesFromManifest(curDir, rep.ManifestJsonlPath);
        var trainer = new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, 24, 96, 80);
        var summary = trainer.TrainOnSamples(samples, modelDir, steps, 3e-3f, m =>
        {
            if (m.Step == 1 || m.Step % 15 == 0 || m.Step == m.TotalSteps)
                Console.WriteLine($"Step {m.Step}/{m.TotalSteps} | FlowLoss={m.FlowLoss:F4} | LR={m.LearningRate:F5} | {m.StepTimeMs:F1}ms");
        });
        Console.WriteLine(JsonSerializer.Serialize(summary, PrettyJson));
        return 0;
    }

    private static int RunConvert(string[] args)
    {
        if (args.Length < 2) throw new ArgumentException("Usage: convert <in.wav> <out.wav> [--pitch 0] [--formant 0] [--vibrato 0] [--ref <speaker.wav>] [--blend 0.55]");
        string inPath = args[0], outPath = args[1];
        var opts = new VoiceConversionOptions();
        string? refPath = null;

        for (int i = 2; i < args.Length - 1; i++)
        {
            if (args[i] == "--pitch" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float ps)) { opts.PitchShiftSemitones = Math.Clamp(ps, -12f, 12f); i++; }
            else if (args[i] == "--formant" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float fm)) { opts.FormantShiftSemitones = Math.Clamp(fm, -6f, 6f); i++; }
            else if (args[i] == "--vibrato" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float vb)) { opts.VibratoDepthSemitones = Math.Clamp(vb, 0f, 1.5f); i++; }
            else if (args[i] == "--blend" && float.TryParse(args[i + 1], CultureInfo.InvariantCulture, out float bl)) { opts.TimbreBlend = Math.Clamp(bl, 0f, 1f); i++; }
            else if (args[i] == "--ref") { refPath = args[++i]; }
        }

        WavAudioData src = NativeWavCodec.ReadWav(inPath);
        WavAudioData? refWav = !string.IsNullOrWhiteSpace(refPath) && File.Exists(refPath) ? NativeWavCodec.ReadWav(refPath) : null;
        VoiceConversionResult res = VocalDspProfiler.ConvertVoice(src, opts, refWav);
        NativeWavCodec.WriteWavPcm16(outPath, res.Audio, 24000);
        Console.WriteLine($"Converted {res.DurationSeconds:F2}s | F0 {res.SourceMedianF0Hz:F1}Hz -> {res.OutputMedianF0Hz:F1}Hz (pitch={opts.PitchShiftSemitones:+0.#;-0.#;0}st, formant={opts.FormantShiftSemitones:+0.#;-0.#;0}st) -> {outPath}");
        return 0;
    }

    private static int RunHavenCheck(string[] args)
    {
        string url = args.Length > 0 ? args[0] : "http://127.0.0.1:18799";
        HavenProbeResult res = VocalForgeApiServer.ProbeHavenServer(url);
        Console.WriteLine(JsonSerializer.Serialize(res, PrettyJson));
        return res.Reachable ? 0 : 1;
    }

    private static int RunInspect(string[] args)
    {
        if (args.Length == 0) throw new ArgumentException("Usage: inspect <model.vfckpt | model.safetensors>");
        var info = VocalCheckpointInspector.Inspect(args[0]);
        Console.WriteLine(JsonSerializer.Serialize(info, PrettyJson));
        return 0;
    }

    private static int RunEmitKernel(string[] args)
    {
        if (args.Length < 2) throw new ArgumentException("Usage: emit-kernel <data_dir> <out_dir> [--arch TinyFlow|HavenVoice|SingingTimbreLora]");
        VocalModelArchitecture arch = VocalModelArchitecture.HavenVoice;
        for (int i = 2; i < args.Length - 1; i++)
            if (args[i] == "--arch" && Enum.TryParse<VocalModelArchitecture>(args[i + 1], true, out var parsed)) arch = parsed;

        var cfg = VocalBlueprint.CreatePreset(arch);
        string path = VocalBlueprint.EmitTrainingKernel(cfg, args[0], args[1]);
        Console.WriteLine($"Emitted CUDA/TPU kernel ({arch}): {path}");
        return 0;
    }

    private static async Task<int> RunServeAsync(string[] args)
    {
        string host = "127.0.0.1";
        int port = 18940;
        string? workspace = null;
        string? apiKey = null;
        string? modelPath = null;
        bool openBrowser = false;

        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--host" && i + 1 < args.Length) host = args[++i];
            else if (args[i] == "--port" && i + 1 < args.Length && int.TryParse(args[++i], out int p)) port = p;
            else if (args[i] == "--workspace" && i + 1 < args.Length) workspace = args[++i];
            else if (args[i] == "--api-key" && i + 1 < args.Length) apiKey = args[++i];
            else if (args[i] == "--model" && i + 1 < args.Length) modelPath = args[++i];
            else if (args[i] == "--open") openBrowser = true;
        }

        if (host != "127.0.0.1" && host != "::1" && string.IsNullOrWhiteSpace(apiKey))
            Console.WriteLine("[VocalForge] WARNING: Binding non-loopback address without --api-key. Pass --api-key <secret> for network deployments.");

        await using var server = new VocalForgeApiServer(host, port, workspace, apiKey, modelPath);
        server.Start();
        string url = $"http://{server.BindAddress}:{server.Port}/";
        Console.WriteLine($"Vocal Forge Headless Studio & OpenAI TTS (/v1/audio/speech) listening on {url} (Ctrl+C to stop)");

        if (openBrowser)
        {
            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); } catch { }
        }

        using var stop = new ManualResetEventSlim(false);
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; stop.Set(); };
        stop.Wait();
        return 0;
    }
}
