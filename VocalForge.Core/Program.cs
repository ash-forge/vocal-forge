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
                "init" => RunInitProject(rest),
                "blueprint" => RunBlueprint(rest),
                "g2p" => RunG2p(rest),
                "audit" => RunAudit(rest),
                "curate" or "slice" => RunCurate(rest),
                "train-cpu" or "train" => RunTrainCpu(rest),
                "demo-train" => RunDemoTrain(rest),
                "package" => RunPackage(rest),
                "export-gguf" => RunExportGguf(rest),
                "install-neural" => RunInstallNeural(),
                "synth" or "speak" or "audition" => RunSynth(rest),
                "convert" or "vc" => RunConvert(rest),
                "haven-check" => RunHavenCheck(rest),
                "inspect" => RunInspect(rest),
                "verify" => RunVerify(rest),
                "repack" => RunRepack(rest),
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
Vocal Forge (vocal-forge) v0.3.1 — Zero-NuGet .NET 10 From-Scratch Voice Model Creation Studio
Copyright (C) 2026 Daniel Elliott / Barrer Software (AGPLv3 | Commercial)

5-Step Voice Model Creation Workflow:
  1. init <dir> [--name <n>] [--arch <a]   Create a new Clean-Room voice model project (.vfproj.json + folders + CUDA/TPU kernel)
     blueprint [--arch <name>] [--save <f>] Compute parameter/VRAM/GFLOPs estimates (TinyFlow|HavenVoice|SingingTimbreLora)
     doctor                                Verify .NET 10 runtime, SIMD lanes, ffmpeg, G2P & workspace readiness
  2. audit <audio_or_dir> [--min-snr 15]   Analyze WAV/M4A/MP3/FLAC/OGG hygiene, SNR, F0 pitch & Musical Vocal Range (YIN)
     curate <src_dir> <out_dir> [options]  VAD-slice, anti-aliased 24 kHz resample, normalize, multi-speaker tag & pack .tar
       [--no-tar] [--min-snr 12] [--enforce-snr] [--speaker <name>] [--transcribe-url <url>]
       [--whisper-cli <bin> --whisper-model <model.bin>]
  3. train <manifest_dir> <out_dir>        Train VFMEL003 residual Flow-Matching + CFG model natively on CPU (SIMD)
       [--steps 120] [--lr 0.003] [--hidden 128] [--resume <ckpt.vfckpt>]
     emit-kernel <data_dir> <out_dir>      Emit CUDA / Cloud TPU (torch_xla) Acoustic DiT + Neural Vocoder training script
     demo-train [out_dir] [--steps 90]     1-click smoke pipeline (synthetic 2-speaker corpus -> curate -> train VFMEL003)
  4. audition <ckpt.vfckpt> "<text>" <out> Audition your trained voice checkpoint (plus optional Kokoro/Klatt reference preview)
     convert <in> <out.wav> [options]      Voice-to-Voice pitch, formant shift & reference speaker timbre transfer
  5. package <in.vfckpt|.safetensors> <out.safetensors> [options]
       Package trained voice weights + G2P vocab (+ optional neural vocoder) into portable HavenVoiceBundle .safetensors & GGUF v3
       [--vocoder <voc.safetensors>] [--precision BF16|F16|F32] [--gguf <out.gguf>] [--quant Q8_0|BF16|F16|F32] [--name <n>]
     export-gguf <in.safetensors> <out.gguf> [--quant Q8_0|BF16|F16|F32] [--name <n>]
     inspect <file.vfckpt|.safetensors|.gguf> Inspect checkpoint headers, tensor shapes, speakers & SHA-256
     verify <file.vfckpt|.safetensors|.gguf>  Deep binary & numerical zero-NaN/Inf verification across all tensors
     repack <dataset_dir>                     Rebuild POSIX ustar .tar shard & vocab.json from edited manifest.jsonl

Utilities:
  g2p "<text>" [--speed 1.0]               Normalize text & encode to ARPAbet phonemes, token IDs & duration
  serve [options]                          Launch Headless Web Model Creation Workbench (--host, --port, --workspace, --open)
  test                                     Execute full Vocal Forge verification suite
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
        Console.WriteLine($"Vocal Forge v0.3.1 | Runtime={Environment.Version} | Cores={Environment.ProcessorCount} | {simd} | Zero-NuGet Native BCL");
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

    private static int RunInitProject(string[] args)
    {
        if (args.Length == 0) throw new ArgumentException("Usage: init <project_dir> [--name <model_name>] [--arch TinyFlow|HavenVoice|SingingTimbreLora]");
        string dir = args[0];
        string? name = null;
        var arch = VocalModelArchitecture.HavenVoice;
        for (int i = 1; i < args.Length - 1; i++)
        {
            if (args[i] == "--name") { name = args[++i]; }
            else if (args[i] == "--arch" && Enum.TryParse<VocalModelArchitecture>(args[++i], true, out var parsed)) { arch = parsed; }
        }
        var res = VocalBlueprint.InitProject(dir, name, arch);
        Console.WriteLine(JsonSerializer.Serialize(res, PrettyJson));
        return 0;
    }

    private static int RunPackage(string[] args)
    {
        if (args.Length < 2) throw new ArgumentException("Usage: package <in.vfckpt|in.safetensors> <out_bundle.safetensors> [--vocoder <voc.safetensors>] [--precision BF16|F16|F32] [--gguf <out.gguf>] [--quant Q8_0|BF16|F16|F32] [--name <model_name>]");
        var opts = new VoicePackageOptions
        {
            InputCheckpointPath = args[0],
            OutputSafeTensorsPath = args[1]
        };
        for (int i = 2; i < args.Length - 1; i++)
        {
            if (args[i] == "--vocoder") opts.VocoderCheckpointPath = args[++i];
            else if (args[i] == "--precision") opts.TargetPrecision = args[++i];
            else if (args[i] == "--gguf") opts.OutputGgufPath = args[++i];
            else if (args[i] == "--name") opts.ModelName = args[++i];
            else if (args[i] == "--project") opts.ProjectConfigPath = args[++i];
            else if (args[i] == "--quant" && Enum.TryParse<GgufQuantType>(args[++i], true, out var q)) opts.GgufQuant = q;
        }
        var sum = VoiceModelPackager.PackageModel(opts, msg => Console.WriteLine($"[package] {msg}"));
        Console.WriteLine(JsonSerializer.Serialize(sum, PrettyJson));
        return 0;
    }

    private static int RunExportGguf(string[] args)
    {
        if (args.Length < 2) throw new ArgumentException("Usage: export-gguf <in.safetensors> <out.gguf> [--quant Q8_0|BF16|F16|F32] [--name <model_name>]");
        string inSt = args[0], outGguf = args[1];
        string? name = null;
        var quant = GgufQuantType.Q8_0;
        for (int i = 2; i < args.Length - 1; i++)
        {
            if (args[i] == "--name") name = args[++i];
            else if (args[i] == "--quant" && Enum.TryParse<GgufQuantType>(args[++i], true, out var q)) quant = q;
        }
        var res = VoiceModelPackager.ExportGguf(inSt, outGguf, name, quant, msg => Console.WriteLine($"[gguf] {msg}"));
        Console.WriteLine(JsonSerializer.Serialize(new { gguf_path = res.GgufPath, bytes = res.GgufBytes, tensors = res.ExportedTensors, quantized = res.QuantizedTensors, quant = quant.ToString() }, PrettyJson));
        return 0;
    }

    private static int RunVerify(string[] args)
    {
        if (args.Length == 0) throw new ArgumentException("Usage: verify <file.vfckpt|file.safetensors|file.gguf>");
        var report = VocalCheckpointInspector.VerifyBundle(args[0]);
        Console.WriteLine(JsonSerializer.Serialize(report, PrettyJson));
        return report.Passed ? 0 : 2;
    }

    private static int RunRepack(string[] args)
    {
        if (args.Length == 0) throw new ArgumentException("Usage: repack <curated_dataset_dir>");
        var report = VoiceDatasetFoundry.RepackDatasetTar(args[0], msg => Console.WriteLine($"[repack] {msg}"));
        Console.WriteLine(JsonSerializer.Serialize(report, PrettyJson));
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
            ? Directory.EnumerateFiles(target, "*.*", SearchOption.AllDirectories).Where(NativeWavCodec.IsSupportedAudioExtension)
            : [target];

        foreach (string f in files)
        {
            WavAudioData wav = NativeWavCodec.ReadAudioFile(f);
            VocalAudioProfile p = VocalDspProfiler.Analyze(wav, f, minSnr);
            VocalRangeProfile? r = VocalDspProfiler.AnalyzeVocalRange(wav);
            string rangeTxt = r != null ? $" | Range={r.LowestNote}->{r.HighestNote} ({r.SpanOctaves:F2} oct, {r.VoiceClassification})" : "";
            Console.WriteLine($"{Path.GetFileName(f)} | {p.SampleRate}Hz {p.OriginalChannels}ch {p.BitsPerSample}bit | {p.DurationSeconds:F2}s | RMS={p.RmsDbfs:F1}dBFS | Peak={p.PeakDbfs:F1}dBFS | SNR={p.EstimatedSnrDb:F1}dB | F0={p.MedianF0Hz:F1}Hz ({p.VoicedRatio:P0}){rangeTxt} | Pass={p.PassesHygiene}");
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

        if (!string.IsNullOrWhiteSpace(resumePath) && !File.Exists(resumePath))
            throw new FileNotFoundException("Resume checkpoint not found.", resumePath);

        var corpus = VocalForgeApiServer.LoadTrainingSamplesFromManifest(dataDir, manifestPath);
        NativeVocalTrainer trainer = !string.IsNullOrWhiteSpace(resumePath)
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

        bool explicitVocoder = false;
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
                explicitVocoder = true;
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

        if (!string.IsNullOrWhiteSpace(opts.ReferenceWavPath) && !File.Exists(opts.ReferenceWavPath))
            throw new FileNotFoundException("Reference audio file not found.", opts.ReferenceWavPath);

        bool isNeuralTarget = ckpt.Equals("neural", StringComparison.OrdinalIgnoreCase);
        if (!isNeuralTarget && !File.Exists(ckpt))
            throw new FileNotFoundException("Checkpoint file not found (pass 'neural' to use Studio Kokoro preview).", ckpt);

        // When auditioning an actual trained .vfckpt without overriding --vocoder, use HarmonicPlusNoise so the trained flow weights are heard!
        if (!isNeuralTarget && !explicitVocoder)
            opts.Vocoder = VocoderMode.HarmonicPlusNoise;

        NativeVocalTrainer model = !isNeuralTarget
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

        WavAudioData src = NativeWavCodec.ReadAudioFile(inPath);
        WavAudioData? refWav = !string.IsNullOrWhiteSpace(refPath) && File.Exists(refPath) ? NativeWavCodec.ReadAudioFile(refPath) : null;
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

        if (host.Equals("localhost", StringComparison.OrdinalIgnoreCase)) host = "127.0.0.1";
        bool isLoopback = host is "127.0.0.1" or "::1";
        if (!isLoopback && string.IsNullOrWhiteSpace(apiKey))
            throw new InvalidOperationException("Security policy: binding a non-loopback address requires --api-key <secret>.");

        await using var server = new VocalForgeApiServer(host, port, workspace, apiKey, modelPath);
        server.Start();
        string displayHost = server.BindAddress.Contains(':') ? $"[{server.BindAddress}]" : server.BindAddress;
        string url = $"http://{displayHost}:{server.Port}/";
        string browserUrl = server.BindAddress is "0.0.0.0" or "::" ? $"http://127.0.0.1:{server.Port}/" : url;
        Console.WriteLine($"Vocal Forge Headless Studio & OpenAI TTS (/v1/audio/speech) listening on {url} (Ctrl+C to stop)");

        if (openBrowser)
        {
            try { Process.Start(new ProcessStartInfo(browserUrl) { UseShellExecute = true }); } catch { }
        }

        using var stop = new ManualResetEventSlim(false);
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; stop.Set(); };
        stop.Wait();
        return 0;
    }
}
