// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;
using VocalForge.Core;

namespace VocalForge.App;

public partial class MainWindow : Window
{
    private static readonly JsonSerializerOptions PrettyJson = new() { WriteIndented = true };
    private VocalForgeApiServer? _server;
    private CancellationTokenSource? _trainCts;
    private readonly MediaPlayer _player = new();
    private readonly NativeMicRecorder _micRecorder = new();
    private readonly List<float> _lossHistory = new();
    private readonly Dictionary<VocalModelArchitecture, Border> _bpCards = new();
    private VocalModelArchitecture _selectedArch = VocalModelArchitecture.HavenVoice;
    private string? _lastSynthWavPath;
    private string? _lastVcWavPath;
    private string? _lastMicCorpusRoot;
    private int _micPromptIndex;

    private static readonly string[] MicPrompts =
    [
        "Hello Daniel, Haven Vocal Forge is online at twenty-four kilohertz.",
        "Sovereign voice synthesis runs cleanly on local hardware with zero cloud fees.",
        "The birch canoe slid smoothly over the bright silver planks at dawn.",
        "She sells seashells and shimmering glass chimes beside the quiet ocean shore.",
        "Pack my box with five dozen crisp copper cables and quartz clocks.",
        "Warm autumn winds sweep across the golden valley while crickets sing softly.",
        "Rectified flow matching captures natural cadence, breath, and harmonic warmth.",
        "Two hundred fifty-six samples per frame give crisp vocal clarity and speed.",
        "Can you hear the rising inflection when I ask a curious question?",
        "Hold that steady singing note high and clear, then glide smoothly downward.",
        "Zero NuGet dot net ten builds fast, deterministic binaries on every workstation.",
        "Good night everyone, systems are green and ready for tomorrow's launch."
    ];

    // Taskbar-safe maximize interop (never covers the Windows taskbar on frameless WindowChrome)
    private const int WM_GETMINMAXINFO = 0x0024;
    private const uint MONITOR_DEFAULTTONEAREST = 0x00000002;

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT { public int X; public int Y; }

    [StructLayout(LayoutKind.Sequential)]
    private struct MINMAXINFO
    {
        public POINT ptReserved;
        public POINT ptMaxSize;
        public POINT ptMaxPosition;
        public POINT ptMinTrackSize;
        public POINT ptMaxTrackSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct RECT { public int Left, Top, Right, Bottom; }

    [StructLayout(LayoutKind.Sequential)]
    private struct MONITORINFO
    {
        public int cbSize;
        public RECT rcMonitor;
        public RECT rcWork;
        public uint dwFlags;
    }

    [DllImport("user32.dll")]
    private static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint dwFlags);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetMonitorInfo(IntPtr hMonitor, ref MONITORINFO lpmi);

    public MainWindow()
    {
        InitializeComponent();
        SourceInitialized += (_, _) =>
        {
            if (PresentationSource.FromVisual(this) is HwndSource src)
                src.AddHook(WndProc);
        };
        Closing += async (_, _) =>
        {
            _trainCts?.Cancel();
            _micRecorder.Dispose();
            _player.Close();
            if (_server != null) await _server.DisposeAsync();
        };
        _micRecorder.LevelChanged += lvl =>
        {
            Dispatcher.BeginInvoke(() => { MicVuBar.Value = Math.Clamp(lvl * 100.0, 0.0, 100.0); });
        };
    }

    private IntPtr WndProc(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam, ref bool handled)
    {
        if (msg == WM_GETMINMAXINFO)
        {
            IntPtr monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            if (monitor != IntPtr.Zero)
            {
                MONITORINFO mi = new() { cbSize = Marshal.SizeOf<MONITORINFO>() };
                if (GetMonitorInfo(monitor, ref mi))
                {
                    MINMAXINFO mmi = Marshal.PtrToStructure<MINMAXINFO>(lParam);
                    mmi.ptMaxPosition.X = Math.Abs(mi.rcWork.Left - mi.rcMonitor.Left);
                    mmi.ptMaxPosition.Y = Math.Abs(mi.rcWork.Top - mi.rcMonitor.Top);
                    mmi.ptMaxSize.X = Math.Abs(mi.rcWork.Right - mi.rcWork.Left);
                    mmi.ptMaxSize.Y = Math.Abs(mi.rcWork.Bottom - mi.rcWork.Top);
                    Marshal.StructureToPtr(mmi, lParam, true);
                }
            }
            handled = true;
        }
        return IntPtr.Zero;
    }

    private void Window_Loaded(object sender, RoutedEventArgs e)
    {
        var work = SystemParameters.WorkArea;
        if (Width > work.Width - 24) Width = Math.Max(MinWidth, work.Width - 24);
        if (Height > work.Height - 24) Height = Math.Max(MinHeight, work.Height - 24);
        Left = work.Left + Math.Max(0, (work.Width - Width) / 2);
        Top = work.Top + Math.Max(0, (work.Height - Height) / 2);

        string simd = ScalarMath.IsHardwareAccelerated ? $"SIMD {ScalarMath.SimdWidth}x f32" : "Scalar";
        RuntimeSubtitle.Text = $".NET {Environment.Version}\n{Environment.ProcessorCount} CPU Threads · {simd}\n{CleanRoomG2p.Inventory.Length} ARPAbet Phones · 24 kHz";

        SelectNav("train");
        RenderMicPrompt();
        BuildBlueprintCards();
        StartEmbeddedServer();
        RescanCheckpoints();
        UpdateSynthDemoBadge();
        RefreshVoiceBlenderData();
        Activate();
    }

    private void Window_StateChanged(object? sender, EventArgs e)
    {
        if (WindowState == WindowState.Maximized)
        {
            OuterFrame.CornerRadius = new CornerRadius(0);
            OuterFrame.BorderThickness = new Thickness(0);
            BtnMaxRestore.Content = "❐";
        }
        else
        {
            OuterFrame.CornerRadius = new CornerRadius(10);
            OuterFrame.BorderThickness = new Thickness(1);
            BtnMaxRestore.Content = "☐";
        }
    }

    private void OnMinimizeClick(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;
    private void OnMaxRestoreClick(object sender, RoutedEventArgs e) =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
    private void OnCloseClick(object sender, RoutedEventArgs e) => Close();

    private void OnNavClick(object sender, RoutedEventArgs e)
    {
        if (sender is Button b && b.Tag is string key)
            SelectNav(key);
    }

    private void SelectNav(string key)
    {
        PanelAudio.Visibility = key == "audio" ? Visibility.Visible : Visibility.Collapsed;
        PanelMic.Visibility = key == "mic" ? Visibility.Visible : Visibility.Collapsed;
        PanelFoundry.Visibility = key == "foundry" ? Visibility.Visible : Visibility.Collapsed;
        PanelTrain.Visibility = key == "train" ? Visibility.Visible : Visibility.Collapsed;
        PanelSynth.Visibility = key == "synth" ? Visibility.Visible : Visibility.Collapsed;
        PanelServer.Visibility = key == "server" ? Visibility.Visible : Visibility.Collapsed;

        StyleNavButton(NavAudio, key == "audio");
        StyleNavButton(NavMic, key == "mic");
        StyleNavButton(NavFoundry, key == "foundry");
        StyleNavButton(NavTrain, key == "train");
        StyleNavButton(NavSynth, key == "synth");
        StyleNavButton(NavServer, key == "server");

        if (key == "server") RescanCheckpoints();
    }

    private static void StyleNavButton(Button btn, bool active)
    {
        if (active)
        {
            btn.Background = new LinearGradientBrush(
                Color.FromArgb(46, 56, 189, 248),
                Color.FromArgb(40, 139, 92, 246),
                new Point(0, 0), new Point(1, 1));
            btn.BorderBrush = new SolidColorBrush(Color.FromArgb(110, 56, 189, 248));
            btn.Foreground = Brushes.White;
        }
        else
        {
            btn.Background = Brushes.Transparent;
            btn.BorderBrush = Brushes.Transparent;
            btn.Foreground = new SolidColorBrush(Color.FromRgb(148, 163, 184));
        }
    }

    private async void Window_Drop(object sender, DragEventArgs e)
    {
        if (!e.Data.GetDataPresent(DataFormats.FileDrop)) return;
        if (e.Data.GetData(DataFormats.FileDrop) is not string[] files || files.Length == 0) return;

        string first = files[0];
        if (NativeWavCodec.IsSupportedAudioExtension(first))
        {
            SelectNav("audio");
            AuditPathBox.Text = first;
            await RunAuditAsync(first);
        }
        else if (first.EndsWith(".vfckpt", StringComparison.OrdinalIgnoreCase) || first.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            SelectNav("synth");
            SynthCkptBox.Text = first;
        }
    }

    private static string ResolveDefaultWorkspaceDir()
    {
        string cwd = Directory.GetCurrentDirectory();
        string progFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        string progFiles86 = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86);
        bool inProgramFiles =
            (!string.IsNullOrEmpty(progFiles) && cwd.StartsWith(progFiles, StringComparison.OrdinalIgnoreCase)) ||
            (!string.IsNullOrEmpty(progFiles86) && cwd.StartsWith(progFiles86, StringComparison.OrdinalIgnoreCase));

        if (!inProgramFiles)
            return cwd;

        string docs = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "VocalForge");
        Directory.CreateDirectory(docs);
        return docs;
    }

    private readonly string _workspaceDir = ResolveDefaultWorkspaceDir();

    private void StartEmbeddedServer()
    {
        try
        {
            _server = new VocalForgeApiServer("127.0.0.1", 18940, _workspaceDir);
            _server.Start();
            UpdateServerUi();
        }
        catch
        {
            try
            {
                _server = new VocalForgeApiServer("127.0.0.1", 0, _workspaceDir);
                _server.Start();
                UpdateServerUi();
            }
            catch (Exception ex)
            {
                ServerStatusText.Text = $"Server error: {ex.Message}";
                ServerStatusText.Foreground = new SolidColorBrush(Color.FromRgb(248, 113, 113));
            }
        }
    }

    private void UpdateServerUi()
    {
        if (_server == null) return;
        string origin = $"http://{_server.BindAddress}:{_server.Port}";
        ServerStatusText.Text = $"Studio API: {origin}/";
        ServerStatusText.Foreground = new SolidColorBrush(Color.FromRgb(52, 211, 153));
        ApiSnippetsBox.Text =
            $"# 1. Initialize a From-Scratch Voice Model Project\n" +
            $"vocal-forge init ./my_voice --name my_voice --arch HavenVoice\n\n" +
            $"# 2. Curate raw audio (.wav/.m4a/.mp3/.flac) into 24 kHz shards\n" +
            $"vocal-forge curate ./my_voice/raw_audio ./my_voice/dataset_24k\n\n" +
            $"# 3. Train Acoustic DiT + Neural Vocoder (CPU SIMD or CUDA/TPU)\n" +
            $"vocal-forge train ./my_voice/dataset_24k ./my_voice/out --steps 200\n" +
            $"python ./my_voice/out/train_vocal_kernel.py --phase all --steps 2000 --vocoder-steps 1000 --tpu\n\n" +
            $"# 4. Package portable HavenVoiceBundle .safetensors + GGUF v3 (Q8_0)\n" +
            $"vocal-forge package ./my_voice/out/vocal_model.vfckpt ./my_voice/out/my_voice_bundle.safetensors --gguf ./my_voice/out/my_voice_q8_0.gguf --quant Q8_0";
    }

    private void OnOpenWebClick(object sender, RoutedEventArgs e)
    {
        if (_server == null) return;
        string url = $"http://{_server.BindAddress}:{_server.Port}/";
        try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); } catch { }
    }

    private async void OnRestartServerClick(object sender, RoutedEventArgs e)
    {
        if (_server != null)
        {
            await _server.DisposeAsync();
            _server = null;
        }
        StartEmbeddedServer();
    }

    private void OnCopyApiSnippetsClick(object sender, RoutedEventArgs e)
    {
        try { Clipboard.SetText(ApiSnippetsBox.Text); } catch { }
    }

    private async void OnProbeHavenClick(object sender, RoutedEventArgs e)
    {
        string url = HavenUrlBox.Text.Trim();
        HavenProbeStatusText.Text = $"Probing {url}...";
        HavenProbeStatusText.Foreground = new SolidColorBrush(Color.FromRgb(148, 163, 184));
        var res = await Task.Run(() => VocalForgeApiServer.ProbeHavenServer(url));
        HavenProbeStatusText.Text = $"{(res.Reachable ? "✓ ONLINE" : "⚠ UNREACHABLE")} | HTTP {res.StatusCode} | {res.LatencyMs:F1} ms | {res.Summary}";
        HavenProbeStatusText.Foreground = new SolidColorBrush(res.Reachable ? Color.FromRgb(52, 211, 153) : Color.FromRgb(251, 191, 36));
    }

    // ────────────────────────── MIC CAPTURE & VOICE CONVERT ──────────────────────────

    private void RenderMicPrompt()
    {
        MicPromptBadge.Text = $"Prompt {_micPromptIndex + 1} / {MicPrompts.Length}";
        MicTranscriptBox.Text = MicPrompts[_micPromptIndex];
    }

    private void OnMicPrevPromptClick(object sender, RoutedEventArgs e)
    {
        _micPromptIndex = (_micPromptIndex + MicPrompts.Length - 1) % MicPrompts.Length;
        RenderMicPrompt();
    }

    private void OnMicNextPromptClick(object sender, RoutedEventArgs e)
    {
        _micPromptIndex = (_micPromptIndex + 1) % MicPrompts.Length;
        RenderMicPrompt();
    }

    private void OnBrowseMicDirClick(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Voice Recordings Output Folder" };
        if (dlg.ShowDialog() == true) MicDirBox.Text = dlg.FolderName;
    }

    private void OnMicStartClick(object sender, RoutedEventArgs e)
    {
        try
        {
            _micRecorder.Start();
            BtnMicStart.IsEnabled = false;
            BtnMicStop.IsEnabled = true;
            MicStatusLabel.Text = "● Recording live at 24 kHz PCM16...";
            MicStatusLabel.Foreground = new SolidColorBrush(Color.FromRgb(248, 113, 113));
        }
        catch (Exception ex)
        {
            MicStatusLabel.Text = $"Mic error: {ex.Message}";
            MicStatusLabel.Foreground = new SolidColorBrush(Color.FromRgb(251, 191, 36));
        }
    }

    private async void OnMicStopSaveClick(object sender, RoutedEventArgs e)
    {
        BtnMicStart.IsEnabled = true;
        BtnMicStop.IsEnabled = false;
        float[] raw = _micRecorder.Stop();
        if (raw.Length < 2400)
        {
            MicStatusLabel.Text = "Recording too short (< 0.1s).";
            MicStatusLabel.Foreground = new SolidColorBrush(Color.FromRgb(251, 191, 36));
            return;
        }

        string speaker = string.IsNullOrWhiteSpace(MicSpeakerBox.Text) ? "default" : new string(MicSpeakerBox.Text.Trim().Where(c => char.IsLetterOrDigit(c) || c == '_' || c == '-').ToArray());
        if (string.IsNullOrEmpty(speaker)) speaker = "default";
        string rootDir = string.IsNullOrWhiteSpace(MicDirBox.Text) ? Path.Combine(_workspaceDir, "recordings") : MicDirBox.Text.Trim();
        string transcript = MicTranscriptBox.Text.Trim();

        MicStatusLabel.Text = "Mastering & saving clip...";
        try
        {
            var saved = await Task.Run(() =>
            {
                float[] mastered = VocalDspProfiler.ApplyBroadcastMastering(raw, 24000, 70f, -19.0f);
                string spkDir = Path.Combine(rootDir, speaker);
                Directory.CreateDirectory(spkDir);
                string stem = $"{speaker}_{DateTime.Now:yyyyMMdd_HHmmss}";
                string wavPath = Path.Combine(spkDir, stem + ".wav");
                NativeWavCodec.WriteWavPcm16(wavPath, mastered, 24000);
                if (!string.IsNullOrWhiteSpace(transcript))
                    File.WriteAllText(Path.Combine(spkDir, stem + ".txt"), transcript, Encoding.UTF8);
                var viz = VocalDspProfiler.AnalyzeWithVisualization(NativeWavCodec.ReadWav(wavPath), wavPath);
                return (WavPath: wavPath, Viz: viz);
            });

            _lastMicCorpusRoot = rootDir;
            MicMelImg.Source = RenderMelBitmap(saved.Viz.MelHeatmapRows, saved.Viz.MelHeatmapCols, saved.Viz.MelHeatmapBytes, saved.Viz.F0ContourHz, 760, 105);
            MicStatusLabel.Text = $"Saved {saved.Viz.Profile.DurationSeconds:F2}s (SNR {saved.Viz.Profile.EstimatedSnrDb:F1} dB, F0 {saved.Viz.Profile.MedianF0Hz:F1} Hz) -> {Path.GetFileName(saved.WavPath)}";
            MicStatusLabel.Foreground = new SolidColorBrush(Color.FromRgb(52, 211, 153));
            _player.Open(new Uri(Path.GetFullPath(saved.WavPath)));
            _player.Play();

            _micPromptIndex = (_micPromptIndex + 1) % MicPrompts.Length;
            RenderMicPrompt();
        }
        catch (Exception ex)
        {
            MicStatusLabel.Text = $"Save error: {ex.Message}";
            MicStatusLabel.Foreground = new SolidColorBrush(Color.FromRgb(248, 113, 113));
        }
    }

    private void OnMicSendFoundryClick(object sender, RoutedEventArgs e)
    {
        string dir = _lastMicCorpusRoot ?? (string.IsNullOrWhiteSpace(MicDirBox.Text) ? Path.Combine(_workspaceDir, "recordings") : MicDirBox.Text.Trim());
        FoundrySrcBox.Text = dir;
        FoundryDstBox.Text = dir.TrimEnd('\\', '/') + "_curated_24k";
        SelectNav("foundry");
    }

    private void OnBrowseVcSrcClick(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Audio Files (*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.opus;*.aac)|*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.opus;*.aac|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() == true) VcSrcBox.Text = dlg.FileName;
    }

    private void OnBrowseVcRefClick(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Audio Files (*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.opus;*.aac)|*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.opus;*.aac|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() == true) VcRefBox.Text = dlg.FileName;
    }

    private void OnVcSliderChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (VcPitchLabel != null && VcPitchSlider != null)
        {
            int p = (int)Math.Round(VcPitchSlider.Value);
            VcPitchLabel.Text = $"Pitch: {(p > 0 ? "+" : "")}{p} st";
        }
        if (VcFormantLabel != null && VcFormantSlider != null)
            VcFormantLabel.Text = $"Formant: {(VcFormantSlider.Value > 0 ? "+" : "")}{VcFormantSlider.Value:F1} st";
        if (VcVibLabel != null && VcVibSlider != null)
            VcVibLabel.Text = $"Vibrato: {VcVibSlider.Value:F2} st";
        if (VcBlendLabel != null && VcBlendSlider != null)
            VcBlendLabel.Text = $"Timbre Blend: {Math.Round(VcBlendSlider.Value * 100)}%";
    }

    private async void OnVcRunClick(object sender, RoutedEventArgs e)
    {
        string src = VcSrcBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(src) || !File.Exists(src))
        {
            VcStatusLabel.Text = "Select an existing source .wav file first.";
            return;
        }
        string refPath = VcRefBox.Text.Trim();
        var opts = new VoiceConversionOptions
        {
            PitchShiftSemitones = (float)VcPitchSlider.Value,
            FormantShiftSemitones = (float)VcFormantSlider.Value,
            VibratoDepthSemitones = (float)VcVibSlider.Value,
            TimbreBlend = (float)VcBlendSlider.Value,
            ApplyMastering = true
        };

        BtnVcRun.IsEnabled = false;
        VcStatusLabel.Text = "Converting voice via HNM vocoder...";
        try
        {
            string outWav = Path.Combine(Path.GetTempPath(), $"vocal_forge_vc_{Guid.NewGuid():N}.wav");
            var res = await Task.Run(() =>
            {
                WavAudioData srcWav = NativeWavCodec.ReadAudioFile(src);
                WavAudioData? refWav = !string.IsNullOrWhiteSpace(refPath) && File.Exists(refPath) ? NativeWavCodec.ReadAudioFile(refPath) : null;
                var conv = VocalDspProfiler.ConvertVoice(srcWav, opts, refWav);
                NativeWavCodec.WriteWavPcm16(outWav, conv.Audio, 24000);
                var (rows, cols, heat) = VocalDspProfiler.ComputeMelHeatmap(conv.LogMel, 200, 40);
                return (Conv: conv, Rows: rows, Cols: cols, Heat: heat);
            });

            _lastVcWavPath = outWav;
            BtnVcSave.IsEnabled = true;
            VcMelImg.Source = RenderMelBitmap(res.Rows, res.Cols, res.Heat, res.Conv.F0ContourHz, 760, 115);
            VcStatusLabel.Text = $"Converted {res.Conv.DurationSeconds:F2}s | F0 {res.Conv.SourceMedianF0Hz:F1} Hz → {res.Conv.OutputMedianF0Hz:F1} Hz";
            VcStatusLabel.Foreground = new SolidColorBrush(Color.FromRgb(52, 211, 153));
            _player.Open(new Uri(outWav));
            _player.Play();
        }
        catch (Exception ex)
        {
            VcStatusLabel.Text = $"Convert error: {ex.Message}";
            VcStatusLabel.Foreground = new SolidColorBrush(Color.FromRgb(248, 113, 113));
        }
        finally
        {
            BtnVcRun.IsEnabled = true;
        }
    }

    private void OnVcSaveClick(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_lastVcWavPath) || !File.Exists(_lastVcWavPath)) return;
        var dlg = new SaveFileDialog { Filter = "WAV Audio (*.wav)|*.wav", FileName = "vocal_forge_converted.wav" };
        if (dlg.ShowDialog() == true)
        {
            File.Copy(_lastVcWavPath, dlg.FileName, overwrite: true);
            VcStatusLabel.Text = $"Saved -> {Path.GetFileName(dlg.FileName)}";
        }
    }

    private void OnRescanCheckpointsClick(object sender, RoutedEventArgs e) => RescanCheckpoints();

    private async void RescanCheckpoints()
    {
        string workspace = _workspaceDir;
        CheckpointsBox.Text = $"Scanning {workspace} for .vfckpt, .safetensors & .gguf artifacts...";
        try
        {
            var list = await Task.Run(() => VocalCheckpointInspector.DiscoverCheckpoints(workspace, 48));
            if (list.Count == 0)
            {
                CheckpointsBox.Text = $"Workspace: {workspace}\nNo .vfckpt, .safetensors, or .gguf artifacts found yet. Create & train a model in '1. New Model & Train'!";
                return;
            }
            var sb = new StringBuilder();
            sb.AppendLine($"Workspace: {workspace} ({list.Count} artifacts)\n");
            foreach (var c in list)
                sb.AppendLine($"• {Path.GetFileName(c.FilePath)}  [{c.Format}]  {c.TotalParameters:N0} params  speakers=[{string.Join(", ", c.Speakers)}]  sha256={c.Sha256[..Math.Min(12, c.Sha256.Length)]}");
            CheckpointsBox.Text = sb.ToString();
        }
        catch (Exception ex)
        {
            CheckpointsBox.Text = $"Scan error: {ex.Message}";
        }
    }

    // ────────────────────────── AUDIO LAB & MEL ──────────────────────────

    private async void OnBrowseAuditWavClick(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Audio Files (*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.opus;*.aac)|*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.opus;*.aac|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() == true)
        {
            AuditPathBox.Text = dlg.FileName;
            await RunAuditAsync(dlg.FileName);
        }
    }

    private async void OnAuditWavClick(object sender, RoutedEventArgs e)
    {
        await RunAuditAsync(AuditPathBox.Text.Trim());
    }

    private async Task RunAuditAsync(string path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            AuditOutputBox.Text = "Select an existing audio file (.wav, .m4a, .mp3, .flac, .ogg) first.";
            return;
        }

        AuditOutputBox.Text = "Analyzing audio DSP, waveform peaks, 80-bin log-mel & musical vocal range...";
        try
        {
            var viz = await Task.Run(() =>
            {
                WavAudioData wav = NativeWavCodec.ReadAudioFile(path);
                return VocalDspProfiler.AnalyzeWithVisualization(wav, path);
            });

            var p = viz.Profile;
            AuditOutputBox.Text = JsonSerializer.Serialize(viz.VocalRange != null ? new { profile = p, vocal_range = viz.VocalRange } : (object)p, PrettyJson);
            RenderAuditBadges(p, viz.VocalRange);
            AuditWaveformImg.Source = RenderWaveformBitmap(viz.WaveformMin, viz.WaveformMax, 520, 150);
            AuditMelImg.Source = RenderMelBitmap(viz.MelHeatmapRows, viz.MelHeatmapCols, viz.MelHeatmapBytes, viz.F0ContourHz, 520, 150);
        }
        catch (Exception ex)
        {
            AuditOutputBox.Text = $"Error: {ex.Message}";
        }
    }

    private void OnPlayAuditWavClick(object sender, RoutedEventArgs e)
    {
        string path = AuditPathBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return;
        try
        {
            _player.Open(new Uri(Path.GetFullPath(path)));
            _player.Play();
        }
        catch { }
    }

    private void RenderAuditBadges(VocalAudioProfile p, VocalRangeProfile? range = null)
    {
        AuditBadgesPanel.Children.Clear();
        AddBadge(AuditBadgesPanel, p.PassesHygiene ? "✓ Hygiene Pass" : $"⚠ Warnings: {p.Warnings.Count}",
            p.PassesHygiene ? "#103A2E" : "#3B2B0C", p.PassesHygiene ? "#34D399" : "#FBBF24");
        AddBadge(AuditBadgesPanel, $"{p.SampleRate} Hz · {p.OriginalChannels}ch · {p.BitsPerSample}-bit", "#0F2A42", "#38BDF8");
        AddBadge(AuditBadgesPanel, $"Duration {p.DurationSeconds:F2}s", "#0F2A42", "#38BDF8");
        AddBadge(AuditBadgesPanel, $"SNR {p.EstimatedSnrDb:F1} dB", "#0F2A42", "#38BDF8");
        AddBadge(AuditBadgesPanel, $"F0 {p.MedianF0Hz:F1} Hz ({Math.Round(p.VoicedRatio * 100)}% voiced)", "#0F2A42", "#38BDF8");
        AddBadge(AuditBadgesPanel, $"Clipped: {p.ClippedSamples}",
            p.ClippedSamples > 0 ? "#3F151A" : "#103A2E", p.ClippedSamples > 0 ? "#F87171" : "#34D399");
        if (range != null && range.SustainedFrames > 0)
            AddBadge(AuditBadgesPanel, $"🎵 {range.LowestNote}→{range.HighestNote} ({range.SpanOctaves:F2} oct · {range.VoiceClassification})", "#103A2E", "#34D399");
    }

    private static void AddBadge(Panel panel, string text, string bgHex, string fgHex)
    {
        panel.Children.Add(new Border
        {
            Background = new SolidColorBrush((Color)ColorConverter.ConvertFromString(bgHex)),
            CornerRadius = new CornerRadius(10),
            Padding = new Thickness(9, 3, 9, 3),
            Margin = new Thickness(0, 0, 8, 6),
            Child = new TextBlock
            {
                Text = text,
                FontFamily = new FontFamily("Consolas"),
                FontSize = 11,
                Foreground = new SolidColorBrush((Color)ColorConverter.ConvertFromString(fgHex))
            }
        });
    }

    private static WriteableBitmap RenderWaveformBitmap(float[] mins, float[] maxs, int width, int height)
    {
        var wb = new WriteableBitmap(width, height, 96, 96, PixelFormats.Bgra32, null);
        byte[] buf = new byte[width * height * 4];
        FillBg(buf, width, height, 6, 9, 17);

        int midY = height / 2;
        for (int x = 0; x < width; x++)
            SetPixel(buf, width, height, x, midY, 55, 68, 88);

        if (mins.Length > 0 && maxs.Length == mins.Length)
        {
            for (int x = 0; x < width; x++)
            {
                int idx = Math.Clamp((int)((double)x * mins.Length / width), 0, mins.Length - 1);
                int y1 = Math.Clamp((int)((1f - maxs[idx]) * 0.5f * height), 0, height - 1);
                int y2 = Math.Clamp((int)((1f - mins[idx]) * 0.5f * height), 0, height - 1);
                if (y2 < y1) (y1, y2) = (y2, y1);
                for (int y = y1; y <= y2; y++)
                    SetPixel(buf, width, height, x, y, 56, 189, 248);
            }
        }

        wb.WritePixels(new Int32Rect(0, 0, width, height), buf, width * 4, 0);
        return wb;
    }

    private static WriteableBitmap RenderMelBitmap(int rows, int cols, byte[] heat, float[]? f0Contour, int width, int height)
    {
        var wb = new WriteableBitmap(width, height, 96, 96, PixelFormats.Bgra32, null);
        byte[] buf = new byte[width * height * 4];
        FillBg(buf, width, height, 6, 9, 17);

        if (rows > 0 && cols > 0 && heat.Length >= rows * cols)
        {
            for (int y = 0; y < height; y++)
            {
                int r = Math.Clamp(rows - 1 - (int)((double)y * rows / height), 0, rows - 1);
                for (int x = 0; x < width; x++)
                {
                    int c = Math.Clamp((int)((double)x * cols / width), 0, cols - 1);
                    float v = heat[r * cols + c] / 255f;
                    byte rr = (byte)Math.Clamp((int)(v * 290f), 0, 255);
                    byte gg = (byte)Math.Clamp((int)(MathF.Pow(v, 1.8f) * 230f), 0, 255);
                    byte bb = (byte)Math.Clamp((int)(60f + v * 195f), 0, 255);
                    SetPixel(buf, width, height, x, y, rr, gg, bb);
                }
            }
        }

        if (f0Contour != null && f0Contour.Length > 1)
        {
            for (int i = 0; i < f0Contour.Length; i++)
            {
                float hz = f0Contour[i];
                if (hz <= 50f) continue;
                int x = Math.Clamp((int)((double)i / (f0Contour.Length - 1) * (width - 1)), 0, width - 1);
                int y = Math.Clamp(height - 1 - (int)(Math.Clamp((hz - 60f) / 500f, 0f, 1f) * (height - 1)), 0, height - 1);
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++)
                        SetPixel(buf, width, height, x + dx, y + dy, 52, 211, 153);
            }
        }

        wb.WritePixels(new Int32Rect(0, 0, width, height), buf, width * 4, 0);
        return wb;
    }

    private static void FillBg(byte[] buf, int w, int h, byte r, byte g, byte b)
    {
        for (int i = 0; i < w * h * 4; i += 4)
        {
            buf[i] = b;
            buf[i + 1] = g;
            buf[i + 2] = r;
            buf[i + 3] = 255;
        }
    }

    private static void SetPixel(byte[] buf, int w, int h, int x, int y, byte r, byte g, byte b)
    {
        if ((uint)x >= (uint)w || (uint)y >= (uint)h) return;
        int off = (y * w + x) * 4;
        buf[off] = b;
        buf[off + 1] = g;
        buf[off + 2] = r;
        buf[off + 3] = 255;
    }

    private void OnEncodeG2pClick(object sender, RoutedEventArgs e)
    {
        string txt = G2pInputBox.Text ?? "";
        string norm = CleanRoomG2p.NormalizeText(txt);
        var (phones, ids) = CleanRoomG2p.Encode(txt);
        int estFrames = CleanRoomG2p.EstimateNaturalFrameCount(ids);
        G2pOutputBox.Text = $"Normalized: {norm}\nPhonemes: {phones}\nTokens ({ids.Length}, ~{estFrames * 256.0 / 24000.0:F2}s): [{string.Join(", ", ids)}]";
    }

    // ────────────────────────── DATASET FOUNDRY ──────────────────────────

    private void OnBrowseFoundrySrc(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Raw Audio Source Folder" };
        if (dlg.ShowDialog() == true) FoundrySrcBox.Text = dlg.FolderName;
    }

    private void OnBrowseFoundryDst(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Curated Dataset Output Folder" };
        if (dlg.ShowDialog() == true) FoundryDstBox.Text = dlg.FolderName;
    }

    private async void OnCurateDatasetClick(object sender, RoutedEventArgs e)
    {
        string src = FoundrySrcBox.Text.Trim();
        string dst = FoundryDstBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(src) || string.IsNullOrWhiteSpace(dst))
        {
            FoundryLogBox.Text = "Specify both source and output directories.";
            return;
        }

        BtnCurate.IsEnabled = false;
        FoundryLogBox.Text = "Starting Dataset Foundry curation...\n";
        bool packTar = ChkPackTar.IsChecked == true;
        bool enforceSnr = ChkEnforceSnr.IsChecked == true;
        float minClip = float.TryParse(FoundryMinBox.Text, CultureInfo.InvariantCulture, out float mc) ? mc : 1.2f;
        float maxClip = float.TryParse(FoundryMaxBox.Text, CultureInfo.InvariantCulture, out float xc) ? xc : 12.0f;
        float silDb = float.TryParse(FoundrySilBox.Text, CultureInfo.InvariantCulture, out float sd) ? sd : -38f;
        float minSnr = float.TryParse(FoundrySnrBox.Text, CultureInfo.InvariantCulture, out float sn) ? sn : 12f;
        string? asrUrl = string.IsNullOrWhiteSpace(FoundryAsrUrlBox.Text) ? null : FoundryAsrUrlBox.Text.Trim();
        string? defSpk = string.IsNullOrWhiteSpace(FoundrySpkBox.Text) ? null : FoundrySpkBox.Text.Trim();

        try
        {
            var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
            cfg.MinClipSec = minClip;
            cfg.MaxClipSec = maxClip;
            var opts = new DatasetCurateOptions
            {
                PackTarShard = packTar,
                EnforceMinSnr = enforceSnr,
                MinSnrDb = minSnr,
                SilenceThresholdDbfs = silDb,
                DefaultSpeaker = defSpk,
                TranscribeEndpointUrl = asrUrl
            };
            var report = await Task.Run(() => VoiceDatasetFoundry.BuildDataset(src, dst, cfg, packTar, opts, line =>
                Dispatcher.Invoke(() => { FoundryLogBox.AppendText(line + "\n"); FoundryLogBox.ScrollToEnd(); })));

            FoundryLogBox.AppendText("\n" + JsonSerializer.Serialize(report, PrettyJson) + "\n");
            if (string.IsNullOrWhiteSpace(TrainDataBox.Text)) TrainDataBox.Text = dst;
        }
        catch (Exception ex)
        {
            FoundryLogBox.AppendText($"ERROR: {ex.Message}\n");
        }
        finally
        {
            BtnCurate.IsEnabled = true;
        }
    }

    // ────────────────────────── TRAIN & BLUEPRINTS ──────────────────────────

    private void BuildBlueprintCards()
    {
        BlueprintGrid.Children.Clear();
        _bpCards.Clear();

        foreach (VocalModelArchitecture arch in Enum.GetValues<VocalModelArchitecture>())
        {
            var cfg = VocalBlueprint.CreatePreset(arch);
            var est = VocalBlueprint.Estimate(cfg);
            string title = FormatArchTitle(arch);

            var stack = new StackPanel();
            stack.Children.Add(new TextBlock { Text = title.ToUpperInvariant(), FontSize = 10.5, FontWeight = FontWeights.Bold, Foreground = new SolidColorBrush(Color.FromRgb(148, 163, 184)) });
            stack.Children.Add(new TextBlock { Text = $"{est.TotalParameters / 1e6:F1}M", FontSize = 20, FontWeight = FontWeights.Bold, FontFamily = new FontFamily("Consolas"), Foreground = Brushes.White, Margin = new Thickness(0, 2, 0, 4) });
            stack.Children.Add(new TextBlock { Text = $"BF16: {est.WeightsBf16Mb:F1} MB · Q8: {est.WeightsQ8Mb:F1} MB\nTrain VRAM: ~{est.EstimatedTrainVramGb:F1} GB · {cfg.Layers}L / d={cfg.HiddenDim}", FontSize = 11, Foreground = new SolidColorBrush(Color.FromRgb(148, 163, 184)), TextWrapping = TextWrapping.Wrap });
            stack.Children.Add(new Border
            {
                Background = new SolidColorBrush(Color.FromRgb(15, 42, 66)),
                CornerRadius = new CornerRadius(9),
                Padding = new Thickness(8, 2, 8, 2),
                Margin = new Thickness(0, 7, 0, 0),
                HorizontalAlignment = HorizontalAlignment.Left,
                Child = new TextBlock { Text = est.RecommendedTargetHardware, FontSize = 10.5, FontFamily = new FontFamily("Consolas"), Foreground = new SolidColorBrush(Color.FromRgb(56, 189, 248)) }
            });

            var card = new Border
            {
                Background = new SolidColorBrush(Color.FromRgb(21, 30, 48)),
                BorderBrush = new SolidColorBrush(Color.FromRgb(36, 49, 71)),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(10),
                Padding = new Thickness(13, 11, 13, 11),
                Margin = new Thickness(4),
                Cursor = System.Windows.Input.Cursors.Hand,
                Child = stack
            };
            card.MouseLeftButtonUp += (_, _) => SelectBlueprint(arch);
            _bpCards[arch] = card;
            BlueprintGrid.Children.Add(card);
        }

        SelectBlueprint(VocalModelArchitecture.HavenVoice);
    }

    private void SelectBlueprint(VocalModelArchitecture arch)
    {
        _selectedArch = arch;
        foreach (var (k, border) in _bpCards)
        {
            bool sel = k == arch;
            border.BorderBrush = new SolidColorBrush(sel ? Color.FromRgb(56, 189, 248) : Color.FromRgb(36, 49, 71));
            border.BorderThickness = new Thickness(sel ? 1.5 : 1);
        }
        BtnEmitKernel.Content = $"🐍 Emit CUDA / TPU Kernel ({FormatArchTitle(arch)})";
    }

    private static string FormatArchTitle(VocalModelArchitecture arch) => arch switch
    {
        VocalModelArchitecture.TinyFlow => "Tiny Flow",
        VocalModelArchitecture.HavenVoice => "Haven Voice",
        VocalModelArchitecture.SingingTimbreLora => "Singing Timbre LoRA",
        _ => arch.ToString()
    };

    private void OnBrowseProjectDir(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select New Voice Model Project Folder" };
        if (dlg.ShowDialog() == true) ProjDirBox.Text = dlg.FolderName;
    }

    private void OnInitProjectClick(object sender, RoutedEventArgs e)
    {
        string dir = string.IsNullOrWhiteSpace(ProjDirBox.Text)
            ? Path.Combine(_workspaceDir, string.IsNullOrWhiteSpace(ProjNameBox.Text) ? "my_voice_model" : ProjNameBox.Text.Trim())
            : ProjDirBox.Text.Trim();
        string name = string.IsNullOrWhiteSpace(ProjNameBox.Text) ? Path.GetFileName(dir) : ProjNameBox.Text.Trim();
        try
        {
            var res = VocalBlueprint.InitProject(dir, name, _selectedArch);
            ProjDirBox.Text = res.ProjectDir;
            MicDirBox.Text = res.RawAudioDir;
            FoundrySrcBox.Text = res.RawAudioDir;
            FoundryDstBox.Text = res.CuratedDatasetDir;
            TrainDataBox.Text = res.CuratedDatasetDir;
            TrainOutBox.Text = res.ModelOutputDir;
            PkgModelNameBox.Text = res.Config.ProjectName;
            PkgOutStBox.Text = Path.Combine(res.ModelOutputDir, $"{res.Config.ProjectName}_bundle.safetensors");
            PkgOutGgufBox.Text = Path.Combine(res.ModelOutputDir, $"{res.Config.ProjectName}-q8_0.gguf");
            ProjInitStatusText.Text = $"✓ Initialized '{res.Config.ProjectName}' ({FormatArchTitle(res.Config.Architecture)}) -> {res.ProjectDir} | Kernel: {Path.GetFileName(res.KernelScriptPath)}";
            ProjInitStatusText.Foreground = new SolidColorBrush(Color.FromRgb(52, 211, 153));
            TrainLogBox.AppendText($"[Init] Project scaffold ready at {res.ProjectDir}\n  raw_audio: {res.RawAudioDir}\n  dataset:   {res.CuratedDatasetDir}\n  output:    {res.ModelOutputDir}\n  kernel:    {res.KernelScriptPath}\n");
        }
        catch (Exception ex)
        {
            ProjInitStatusText.Text = $"Init error: {ex.Message}";
            ProjInitStatusText.Foreground = new SolidColorBrush(Color.FromRgb(248, 113, 113));
        }
    }

    private void OnBrowsePkgInput(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Voice Checkpoints (*.vfckpt;*.safetensors)|*.vfckpt;*.safetensors|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() == true)
        {
            PkgInputBox.Text = dlg.FileName;
            if (string.IsNullOrWhiteSpace(PkgOutStBox.Text))
                PkgOutStBox.Text = Path.Combine(Path.GetDirectoryName(dlg.FileName) ?? ".", Path.GetFileNameWithoutExtension(dlg.FileName) + "_bundle.safetensors");
            if (string.IsNullOrWhiteSpace(PkgOutGgufBox.Text))
                PkgOutGgufBox.Text = Path.ChangeExtension(PkgOutStBox.Text, ".gguf");
        }
    }

    private void OnBrowsePkgVocoder(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "SafeTensors Vocoder (*.safetensors)|*.safetensors|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() == true) PkgVocoderBox.Text = dlg.FileName;
    }

    private void OnBrowsePkgOutSt(object sender, RoutedEventArgs e)
    {
        var dlg = new SaveFileDialog { Filter = "SafeTensors Voice Bundle (*.safetensors)|*.safetensors", FileName = $"{(string.IsNullOrWhiteSpace(PkgModelNameBox.Text) ? "haven_voice" : PkgModelNameBox.Text.Trim())}_bundle.safetensors" };
        if (dlg.ShowDialog() == true)
        {
            PkgOutStBox.Text = dlg.FileName;
            if (string.IsNullOrWhiteSpace(PkgOutGgufBox.Text))
                PkgOutGgufBox.Text = Path.ChangeExtension(dlg.FileName, ".gguf");
        }
    }

    private async void OnPackageModelClick(object sender, RoutedEventArgs e)
    {
        string inPath = PkgInputBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(inPath) || !File.Exists(inPath))
        {
            PkgOutputBox.Text = "Select an existing .vfckpt or .safetensors checkpoint first.";
            return;
        }
        string outSt = string.IsNullOrWhiteSpace(PkgOutStBox.Text)
            ? Path.Combine(Path.GetDirectoryName(inPath) ?? ".", Path.GetFileNameWithoutExtension(inPath) + "_bundle.safetensors")
            : PkgOutStBox.Text.Trim();
        string outGguf = string.IsNullOrWhiteSpace(PkgOutGgufBox.Text)
            ? Path.ChangeExtension(outSt, ".gguf")
            : PkgOutGgufBox.Text.Trim();
        string precision = (PkgPrecisionCombo.SelectedItem as ComboBoxItem)?.Tag as string ?? "BF16";
        string quantStr = (PkgGgufQuantCombo.SelectedItem as ComboBoxItem)?.Tag as string ?? "Q8_0";
        var quant = Enum.TryParse<GgufQuantType>(quantStr, true, out var q) ? q : GgufQuantType.Q8_0;
        string vocPath = PkgVocoderBox.Text.Trim();
        string modelName = PkgModelNameBox.Text.Trim();

        BtnPackageModel.IsEnabled = false;
        PkgOutputBox.Text = $"Packaging HavenVoiceBundle ({precision}) + GGUF v3 ({quant})...\n";
        try
        {
            var opts = new VoicePackageOptions
            {
                InputCheckpointPath = inPath,
                OutputSafeTensorsPath = outSt,
                VocoderCheckpointPath = string.IsNullOrWhiteSpace(vocPath) ? null : vocPath,
                ModelName = string.IsNullOrWhiteSpace(modelName) ? null : modelName,
                TargetPrecision = precision,
                OutputGgufPath = outGguf,
                GgufQuant = quant
            };
            var sum = await Task.Run(() => VoiceModelPackager.PackageModel(opts, line =>
                Dispatcher.Invoke(() => { PkgOutputBox.AppendText(line + "\n"); PkgOutputBox.ScrollToEnd(); })));
            PkgOutStBox.Text = sum.SafeTensorsPath;
            if (!string.IsNullOrWhiteSpace(sum.GgufPath)) PkgOutGgufBox.Text = sum.GgufPath;
            PkgOutputBox.AppendText("\n" + JsonSerializer.Serialize(sum, PrettyJson));
            RescanCheckpoints();
        }
        catch (Exception ex)
        {
            PkgOutputBox.AppendText($"ERROR: {ex.Message}\n");
        }
        finally
        {
            BtnPackageModel.IsEnabled = true;
        }
    }

    private async void OnInspectPackagedClick(object sender, RoutedEventArgs e)
    {
        string target = !string.IsNullOrWhiteSpace(PkgOutGgufBox.Text) && File.Exists(PkgOutGgufBox.Text.Trim())
            ? PkgOutGgufBox.Text.Trim()
            : PkgOutStBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(target) || !File.Exists(target))
        {
            PkgOutputBox.Text = "Package a model first (or enter a valid .safetensors / .gguf path).";
            return;
        }
        PkgOutputBox.Text = $"Inspecting '{Path.GetFileName(target)}'...";
        try
        {
            var info = await Task.Run(() => VocalCheckpointInspector.Inspect(target));
            PkgOutputBox.Text = JsonSerializer.Serialize(info, PrettyJson);
        }
        catch (Exception ex)
        {
            PkgOutputBox.Text = $"Inspect error: {ex.Message}";
        }
    }

    private async void OnVerifyPackagedClick(object sender, RoutedEventArgs e)
    {
        string target = !string.IsNullOrWhiteSpace(PkgOutGgufBox.Text) && File.Exists(PkgOutGgufBox.Text.Trim())
            ? PkgOutGgufBox.Text.Trim()
            : (!string.IsNullOrWhiteSpace(PkgOutStBox.Text) && File.Exists(PkgOutStBox.Text.Trim())
                ? PkgOutStBox.Text.Trim()
                : PkgInputBox.Text.Trim());

        if (string.IsNullOrWhiteSpace(target) || !File.Exists(target))
        {
            PkgOutputBox.Text = "Select or package a valid .gguf, .safetensors, or .vfckpt model first.";
            return;
        }

        BtnVerifyPackaged.IsEnabled = false;
        PkgOutputBox.Text = $"Running deep binary & zero-NaN weight scan on '{Path.GetFileName(target)}'...";
        try
        {
            var report = await Task.Run(() => VocalCheckpointInspector.VerifyBundle(target));
            PkgOutputBox.Text = JsonSerializer.Serialize(report, PrettyJson);
        }
        catch (Exception ex)
        {
            PkgOutputBox.Text = $"Verify error: {ex.Message}";
        }
        finally
        {
            BtnVerifyPackaged.IsEnabled = true;
        }
    }

    private void OnBrowseTrainData(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Curated Dataset Folder (manifest.jsonl)" };
        if (dlg.ShowDialog() == true) TrainDataBox.Text = dlg.FolderName;
    }

    private void OnBrowseTrainOut(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Output Checkpoint Folder" };
        if (dlg.ShowDialog() == true) TrainOutBox.Text = dlg.FolderName;
    }

    private void OnBrowseTrainResume(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Vocal Forge Checkpoint (*.vfckpt)|*.vfckpt|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() == true) TrainResumeBox.Text = dlg.FileName;
    }

    private void OnLossCanvasSizeChanged(object sender, SizeChangedEventArgs e) => RedrawLossCurve();

    private void RedrawLossCurve()
    {
        LossPolyline.Points.Clear();
        double w = LossCanvas.ActualWidth;
        double h = LossCanvas.ActualHeight;
        if (_lossHistory.Count < 2 || w < 40 || h < 40) return;

        float minL = _lossHistory.Min();
        float maxL = _lossHistory.Max();
        float range = MathF.Max(maxL - minL, 1e-4f);
        var pts = new PointCollection(_lossHistory.Count);
        for (int i = 0; i < _lossHistory.Count; i++)
        {
            double x = 10 + (double)i / (_lossHistory.Count - 1) * (w - 20);
            double y = h - 14 - (_lossHistory[i] - minL) / range * (h - 34);
            pts.Add(new Point(x, y));
        }
        LossPolyline.Points = pts;
        LossRangeLabel.Text = $"min {minL:F4} · latest {_lossHistory[^1]:F4} · max {maxL:F4}";
    }

    private async void OnStartTrainClick(object sender, RoutedEventArgs e)
    {
        string dataDir = TrainDataBox.Text.Trim();
        string outDir = TrainOutBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(dataDir) || string.IsNullOrWhiteSpace(outDir))
        {
            TrainLogBox.Text = "Specify both curated dataset directory and output checkpoint directory.";
            return;
        }

        int steps = int.TryParse(TrainStepsBox.Text, out int s) ? Math.Clamp(s, 1, 20000) : 120;
        float lr = float.TryParse(TrainLrBox.Text, CultureInfo.InvariantCulture, out float parsedLr) ? Math.Clamp(parsedLr, 1e-6f, 0.1f) : 3e-3f;
        int hid = int.TryParse(TrainHiddenBox.Text, out int h) ? Math.Clamp(h, 32, 512) : 128;
        string resume = TrainResumeBox.Text.Trim();

        _trainCts = new CancellationTokenSource();
        _lossHistory.Clear();
        LossPolyline.Points.Clear();
        BtnStartTrain.IsEnabled = false;
        BtnDemoTrain.IsEnabled = false;
        BtnCancelTrain.IsEnabled = true;
        TrainProgress.Value = 0;
        TrainStatusLabel.Text = "Loading dataset & initializing SIMD Rectified Flow...";
        TrainLogBox.Text = $"Starting native SIMD Rectified Flow training ({steps} steps, hidden={hid})...\n";

        try
        {
            var summary = await Task.Run(() =>
            {
                string manifest = Path.Combine(dataDir, "manifest.jsonl");
                var corpus = VocalForgeApiServer.LoadTrainingSamplesFromManifest(dataDir, manifest, _trainCts.Token);
                NativeVocalTrainer trainer = !string.IsNullOrWhiteSpace(resume) && File.Exists(resume)
                    ? NativeVocalTrainer.LoadCheckpoint(resume)
                    : new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, 24, hid, 80);

                return trainer.TrainOnSamples(corpus, outDir, steps, lr, m =>
                {
                    Dispatcher.Invoke(() =>
                    {
                        _lossHistory.Add(float.IsFinite(m.FlowLoss) ? m.FlowLoss : 0f);
                        if (m.Step == 1 || m.Step % 5 == 0 || m.Step == m.TotalSteps)
                        {
                            TrainProgress.Value = 100.0 * m.Step / m.TotalSteps;
                            TrainStatusLabel.Text = $"Step {m.Step}/{m.TotalSteps} · FlowLoss={m.FlowLoss:F4} · LR={m.LearningRate:F5}";
                            RedrawLossCurve();
                        }
                        if (m.Step == 1 || m.Step % 10 == 0 || m.Step == m.TotalSteps)
                        {
                            TrainLogBox.AppendText($"Step {m.Step}/{m.TotalSteps} | FlowLoss={m.FlowLoss:F4} | LR={m.LearningRate:F5} | {m.StepTimeMs:F1}ms\n");
                            TrainLogBox.ScrollToEnd();
                        }
                    });
                }, _trainCts.Token);
            });

            SynthCkptBox.Text = summary.CheckpointPath;
            PkgInputBox.Text = summary.CheckpointPath;
            if (_server != null) _server.DefaultCheckpointPath = summary.CheckpointPath;
            TrainStatusLabel.Text = $"Completed {summary.StepsCompleted} steps · BestLoss={summary.BestLoss:F4}";
            TrainLogBox.AppendText("\n" + JsonSerializer.Serialize(summary, PrettyJson) + "\n");
            RescanCheckpoints();
        }
        catch (OperationCanceledException)
        {
            TrainStatusLabel.Text = "Cancelled.";
            TrainLogBox.AppendText("Training cancelled.\n");
        }
        catch (Exception ex)
        {
            TrainStatusLabel.Text = "Failed.";
            TrainLogBox.AppendText($"ERROR: {ex.Message}\n");
        }
        finally
        {
            BtnStartTrain.IsEnabled = true;
            BtnDemoTrain.IsEnabled = true;
            BtnCancelTrain.IsEnabled = false;
            _trainCts?.Dispose();
            _trainCts = null;
        }
    }

    private void OnCancelTrainClick(object sender, RoutedEventArgs e) => _trainCts?.Cancel();

    private async void OnDemoTrainClick(object sender, RoutedEventArgs e)
    {
        string runRoot = Path.Combine(_workspaceDir, "demo_voice_run");
        string rawDir = Path.Combine(runRoot, "raw");
        string curDir = Path.Combine(runRoot, "curated_24k");
        string modelDir = Path.Combine(runRoot, "model");

        _trainCts = new CancellationTokenSource();
        _lossHistory.Clear();
        LossPolyline.Points.Clear();
        BtnStartTrain.IsEnabled = false;
        BtnDemoTrain.IsEnabled = false;
        BtnCancelTrain.IsEnabled = true;
        TrainProgress.Value = 0;
        TrainLogBox.Text = "Generating synthetic 2-speaker formant corpus (ash & daniel)...\n";

        try
        {
            var summary = await Task.Run(() =>
            {
                var (_, clips, speakers) = VocalDspProfiler.GenerateSyntheticDemoCorpus(rawDir);
                Dispatcher.Invoke(() => TrainLogBox.AppendText($"Generated {clips} 24 kHz clips ({string.Join(", ", speakers)}). Curating...\n"));
                var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
                cfg.MinClipSec = 0.8f;
                var rep = VoiceDatasetFoundry.BuildDataset(rawDir, curDir, cfg, true, new DatasetCurateOptions { PackTarShard = true, SilenceThresholdDbfs = -40f }, ct: _trainCts.Token);
                Dispatcher.Invoke(() => TrainLogBox.AppendText($"Curated {rep.SegmentsExported} segments. Training VFMEL003 residual + CFG model...\n"));

                var corpus = VocalForgeApiServer.LoadTrainingSamplesFromManifest(curDir, rep.ManifestJsonlPath, _trainCts.Token);
                var trainer = new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, 24, 96, 80);
                return trainer.TrainOnSamples(corpus, modelDir, 80, 3e-3f, m =>
                {
                    Dispatcher.Invoke(() =>
                    {
                        _lossHistory.Add(float.IsFinite(m.FlowLoss) ? m.FlowLoss : 0f);
                        if (m.Step == 1 || m.Step % 4 == 0 || m.Step == m.TotalSteps)
                        {
                            TrainProgress.Value = 100.0 * m.Step / m.TotalSteps;
                            TrainStatusLabel.Text = $"Demo Step {m.Step}/{m.TotalSteps} · FlowLoss={m.FlowLoss:F4}";
                            RedrawLossCurve();
                        }
                        if (m.Step == 1 || m.Step % 10 == 0 || m.Step == m.TotalSteps)
                        {
                            TrainLogBox.AppendText($"Step {m.Step}/{m.TotalSteps} | FlowLoss={m.FlowLoss:F4} | LR={m.LearningRate:F5}\n");
                            TrainLogBox.ScrollToEnd();
                        }
                    });
                }, _trainCts.Token);
            });

            TrainDataBox.Text = curDir;
            TrainOutBox.Text = modelDir;
            SynthCkptBox.Text = summary.CheckpointPath;
            SynthSpeakerBox.Text = "ash";
            if (_server != null) _server.DefaultCheckpointPath = summary.CheckpointPath;
            TrainStatusLabel.Text = $"Demo VFMEL003 trained! BestLoss={summary.BestLoss:F4}";
            TrainLogBox.AppendText($"\nReady! Loaded checkpoint into Voice Synth Lab -> {summary.CheckpointPath}\n");
            RescanCheckpoints();
        }
        catch (OperationCanceledException)
        {
            TrainStatusLabel.Text = "Demo training cancelled.";
        }
        catch (Exception ex)
        {
            TrainStatusLabel.Text = "Demo failed.";
            TrainLogBox.AppendText($"ERROR: {ex.Message}\n");
        }
        finally
        {
            BtnStartTrain.IsEnabled = true;
            BtnDemoTrain.IsEnabled = true;
            BtnCancelTrain.IsEnabled = false;
            _trainCts?.Dispose();
            _trainCts = null;
        }
    }

    private void OnEmitKernelClick(object sender, RoutedEventArgs e)
    {
        string dataDir = string.IsNullOrWhiteSpace(TrainDataBox.Text) ? Path.Combine(_workspaceDir, "dataset") : TrainDataBox.Text.Trim();
        string outDir = string.IsNullOrWhiteSpace(TrainOutBox.Text) ? Path.Combine(_workspaceDir, "kernel_out") : TrainOutBox.Text.Trim();
        try
        {
            var cfg = VocalBlueprint.CreatePreset(_selectedArch);
            string kernel = VocalBlueprint.EmitTrainingKernel(cfg, dataDir, outDir);
            TrainLogBox.AppendText($"Emitted CUDA / Cloud TPU PyTorch DiT kernel ({FormatArchTitle(_selectedArch)}) -> {kernel}\n");
            TrainLogBox.ScrollToEnd();
        }
        catch (Exception ex)
        {
            TrainLogBox.AppendText($"Kernel emit error: {ex.Message}\n");
        }
    }

    // ────────────────────────── VOICE SYNTH LAB ──────────────────────────

    private void UpdateSynthDemoBadge()
    {
        if (SynthDemoBadge == null || SynthEngineBadgeText == null) return;
        var st = NeuralKokoroEngine.GetStatus();
        if (st.Installed)
        {
            SynthDemoBadge.Background = new SolidColorBrush(Color.FromRgb(16, 58, 46));
            SynthDemoBadge.BorderBrush = new SolidColorBrush(Color.FromRgb(16, 185, 129));
            SynthEngineBadgeText.Foreground = new SolidColorBrush(Color.FromRgb(52, 211, 153));
            SynthEngineBadgeText.Text = $"✓ Kokoro-82M Human Neural Voice Ready ({st.Voices.Count} voices + blends)";
            if (BtnInstallNeural != null) BtnInstallNeural.Visibility = Visibility.Collapsed;
        }
        else
        {
            SynthDemoBadge.Background = new SolidColorBrush(Color.FromRgb(51, 37, 10));
            SynthDemoBadge.BorderBrush = new SolidColorBrush(Color.FromRgb(120, 82, 18));
            SynthEngineBadgeText.Foreground = new SolidColorBrush(Color.FromRgb(251, 191, 36));
            SynthEngineBadgeText.Text = "Neural Voice Pack not installed (click Install for studio human voices)";
            if (BtnInstallNeural != null) BtnInstallNeural.Visibility = Visibility.Visible;
        }
        SynthDemoBadge.Visibility = Visibility.Visible;
    }

    private async void OnInstallNeuralClick(object sender, RoutedEventArgs e)
    {
        BtnInstallNeural.IsEnabled = false;
        SynthLogBox.Text = "Installing official ONNX Runtime + Apache-2.0 Kokoro-82M Neural Voice Pack (~125 MB)...\n";
        try
        {
            await NeuralKokoroEngine.EnsureInstalledAsync(line =>
                Dispatcher.Invoke(() => { SynthLogBox.AppendText(line + "\n"); SynthLogBox.ScrollToEnd(); }));
            UpdateSynthDemoBadge();
            RefreshVoiceBlenderData();
        }
        catch (Exception ex)
        {
            SynthLogBox.AppendText($"Install error: {ex.Message}\n");
        }
        finally
        {
            BtnInstallNeural.IsEnabled = true;
        }
    }

    private void OnSynthSliderChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (SynthSpeedLabel != null && SynthSpeedSlider != null)
            SynthSpeedLabel.Text = $"Speed: {SynthSpeedSlider.Value:F2}x";
        if (SynthPitchLabel != null && SynthPitchSlider != null)
        {
            int st = (int)Math.Round(SynthPitchSlider.Value);
            SynthPitchLabel.Text = $"Pitch Shift: {(st > 0 ? "+" : "")}{st} st";
        }
        if (SynthFormantLabel != null && SynthFormantSlider != null)
            SynthFormantLabel.Text = $"Formant: {(SynthFormantSlider.Value > 0 ? "+" : "")}{SynthFormantSlider.Value:F1} st";
        if (SynthCfgLabel != null && SynthCfgSlider != null)
            SynthCfgLabel.Text = $"CFG Scale: {SynthCfgSlider.Value:F1}x";
    }

    private void OnSynthMelodyPresetClick(object sender, RoutedEventArgs e)
    {
        SynthMelodyBox.Text = string.IsNullOrWhiteSpace(SynthMelodyBox.Text)
            ? "C4:0.4 E4:0.4 G4:0.5 C5:0.7 G4:0.5 E4:0.6"
            : "";
    }

    private void OnBrowseSynthRefClick(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Audio Files (*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.opus;*.aac)|*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.opus;*.aac|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() == true) SynthRefBox.Text = dlg.FileName;
    }

    private void OnBrowseSynthCkpt(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Vocal Forge Checkpoint (*.vfckpt;*.safetensors)|*.vfckpt;*.safetensors|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() == true) SynthCkptBox.Text = dlg.FileName;
    }

    private async void OnSynthPlayClick(object sender, RoutedEventArgs e)
    {
        string text = SynthTextBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(text)) return;

        string ckpt = SynthCkptBox.Text.Trim();
        string vocTag = (SynthVocoderCombo.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "NeuralKokoro";
        var opts = new VocalSynthOptions
        {
            SpeakerId = string.IsNullOrWhiteSpace(SynthSpeakerBox.Text) ? "ash" : SynthSpeakerBox.Text.Trim(),
            Speed = (float)SynthSpeedSlider.Value,
            PitchShiftSemitones = (float)SynthPitchSlider.Value,
            FormantShiftSemitones = (float)SynthFormantSlider.Value,
            CfgScale = (float)SynthCfgSlider.Value,
            UseHeunOde = true,
            ApplyMastering = true,
            MelodyScore = string.IsNullOrWhiteSpace(SynthMelodyBox.Text) ? null : SynthMelodyBox.Text.Trim(),
            ReferenceWavPath = string.IsNullOrWhiteSpace(SynthRefBox.Text) ? null : SynthRefBox.Text.Trim(),
            OdeSteps = int.TryParse(SynthOdeBox.Text, out int ode) ? Math.Clamp(ode, 4, 48) : 14,
            TargetF0Hz = float.TryParse(SynthF0Box.Text, CultureInfo.InvariantCulture, out float f0) ? Math.Clamp(f0, 0f, 600f) : 0f,
            Vocoder = vocTag switch
            {
                "FastGriffinLim" => VocoderMode.FastGriffinLim,
                "HarmonicPlusNoise" => VocoderMode.HarmonicPlusNoise,
                "ArticulatoryHybrid" => VocoderMode.ArticulatoryHybrid,
                _ => VocoderMode.NeuralKokoro
            }
        };

        BtnSynthPlay.IsEnabled = false;
        SynthLogBox.Text = $"Synthesizing audio via Rectified Flow ODE ({opts.Vocoder})...\n";
        try
        {
            string outWav = Path.Combine(Path.GetTempPath(), $"vocal_forge_play_{Guid.NewGuid():N}.wav");
            var res = await Task.Run(() =>
            {
                NativeVocalTrainer model = !string.IsNullOrWhiteSpace(ckpt) && ckpt.EndsWith(".vfckpt", StringComparison.OrdinalIgnoreCase) && File.Exists(ckpt)
                    ? NativeVocalTrainer.LoadCheckpoint(ckpt)
                    : new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, 24, 64, 80);
                var (audio, mel, f0Curve, ph) = model.SynthesizeAudio(text, opts);
                NativeWavCodec.WriteWavPcm16(outWav, audio, 24000);
                var (rows, cols, heat) = VocalDspProfiler.ComputeMelHeatmap(mel, maxCols: 200, targetRows: 40);
                return (Dur: audio.Length / 24000.0, Phonemes: ph, Rows: rows, Cols: cols, Heat: heat, F0: f0Curve);
            });

            _lastSynthWavPath = outWav;
            BtnSynthSave.IsEnabled = true;
            SynthMelImg.Source = RenderMelBitmap(res.Rows, res.Cols, res.Heat, res.F0, 780, 130);
            SynthLogBox.Text = $"Synthesized {res.Dur:F2}s · Vocoder: {opts.Vocoder} · Speaker: {opts.SpeakerId}\nWAV: {outWav}\nPhonemes: {res.Phonemes}";
            _player.Open(new Uri(outWav));
            _player.Play();
        }
        catch (Exception ex)
        {
            SynthLogBox.Text = $"Synth error: {ex.Message}";
        }
        finally
        {
            BtnSynthPlay.IsEnabled = true;
        }
    }

    private void OnSynthSaveAsClick(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_lastSynthWavPath) || !File.Exists(_lastSynthWavPath)) return;
        var dlg = new SaveFileDialog { Filter = "WAV Audio (*.wav)|*.wav", FileName = "vocal_forge_synth.wav" };
        if (dlg.ShowDialog() == true)
        {
            File.Copy(_lastSynthWavPath, dlg.FileName, overwrite: true);
            SynthLogBox.AppendText($"\nSaved WAV -> {dlg.FileName}");
        }
    }

    private async void OnInspectCkptClick(object sender, RoutedEventArgs e)
    {
        string ckpt = SynthCkptBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(ckpt) || !File.Exists(ckpt))
        {
            SynthLogBox.Text = "Select an existing .vfckpt, .safetensors, or .gguf file to inspect.";
            return;
        }
        SynthLogBox.Text = $"Inspecting '{Path.GetFileName(ckpt)}'...";
        try
        {
            var info = await Task.Run(() => VocalCheckpointInspector.Inspect(ckpt));
            SynthLogBox.Text = JsonSerializer.Serialize(info, PrettyJson);
        }
        catch (Exception ex)
        {
            SynthLogBox.Text = $"Inspect error: {ex.Message}";
        }
    }

    // ────────────────────────── VISUAL VOICE BLENDER & PRESETS ──────────────────────────

    private bool _suppressBlendEvents;
    private IReadOnlyList<CustomVoicePreset> _savedPresets = Array.Empty<CustomVoicePreset>();

    private void RefreshVoiceBlenderData()
    {
        if (BlendVoiceACombo == null || BlendVoiceBCombo == null || BlendVoiceCCombo == null || SavedPresetsCombo == null) return;
        _suppressBlendEvents = true;
        try
        {
            var st = NeuralKokoroEngine.GetStatus();
            var voices = st.Voices.Count > 0
                ? st.Voices
                : new[] { "af_heart", "af_bella", "af_nova", "af_sky", "af_aoede", "am_michael", "am_adam", "bf_emma", "bm_george" };

            PopulateVoiceCombo(BlendVoiceACombo, voices, "af_heart", includeNone: false);
            PopulateVoiceCombo(BlendVoiceBCombo, voices, "af_bella", includeNone: false);
            PopulateVoiceCombo(BlendVoiceCCombo, voices, "", includeNone: true);

            _savedPresets = NeuralKokoroEngine.ListCustomVoicePresets();
            string? prevPreset = (SavedPresetsCombo.SelectedItem as ComboBoxItem)?.Tag as string;
            SavedPresetsCombo.Items.Clear();
            foreach (var p in _savedPresets)
            {
                SavedPresetsCombo.Items.Add(new ComboBoxItem
                {
                    Content = $"{p.Name}  —  {p.Recipe}  ({p.Speed:F2}x)",
                    Tag = p.Name
                });
            }
            if (SavedPresetsCombo.Items.Count > 0)
            {
                int idx = 0;
                if (!string.IsNullOrEmpty(prevPreset))
                {
                    for (int i = 0; i < SavedPresetsCombo.Items.Count; i++)
                        if ((SavedPresetsCombo.Items[i] as ComboBoxItem)?.Tag as string == prevPreset) { idx = i; break; }
                }
                SavedPresetsCombo.SelectedIndex = idx;
            }
            RenderQuickPresetChips();
        }
        finally
        {
            _suppressBlendEvents = false;
        }
        ComputeWpfBlendRecipe();
    }

    private void RenderQuickPresetChips()
    {
        if (SynthQuickPresetsPanel == null) return;
        SynthQuickPresetsPanel.Children.Clear();
        SynthQuickPresetsPanel.Children.Add(new TextBlock
        {
            Text = "Saved Companion Voices:",
            Foreground = new SolidColorBrush(Color.FromRgb(148, 163, 184)),
            FontSize = 11.5,
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(0, 0, 8, 4)
        });
        foreach (var preset in _savedPresets)
        {
            var p = preset;
            var btn = new Button
            {
                Content = $"✨ {p.Name}",
                ToolTip = $"{p.Recipe} ({p.Notes})",
                Padding = new Thickness(9, 4, 9, 4),
                FontSize = 11.5,
                Margin = new Thickness(0, 0, 6, 4)
            };
            btn.Click += (_, _) => ApplyPresetToWpfUi(p);
            SynthQuickPresetsPanel.Children.Add(btn);
        }
    }

    private void ApplyPresetToWpfUi(CustomVoicePreset preset)
    {
        _suppressBlendEvents = true;
        try
        {
            SynthSpeakerBox.Text = preset.Name;
            BlendPresetNameBox.Text = preset.Name;
            BlendPresetNotesBox.Text = preset.Notes;
            SynthSpeedSlider.Value = Math.Clamp(preset.Speed, 0.5, 2.0);
            SynthPitchSlider.Value = Math.Clamp(preset.PitchSemitones, -12, 12);
            SynthFormantSlider.Value = Math.Clamp(preset.FormantSemitones, -6, 6);

            var parts = preset.Recipe.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            var parsed = new List<(string Voice, float Weight)>();
            foreach (string part in parts.Take(3))
            {
                int star = part.IndexOf('*');
                if (star > 0 && float.TryParse(part[..star].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out float w))
                    parsed.Add((part[(star + 1)..].Trim(), MathF.Max(0.05f, w)));
                else
                    parsed.Add((part.Trim(), 1f));
            }
            float sum = MathF.Max(0.01f, parsed.Sum(x => x.Weight));
            SetSlot(BlendVoiceACombo, BlendWeightASlider, parsed.Count > 0 ? parsed[0].Voice : "af_heart", parsed.Count > 0 ? parsed[0].Weight / sum * 100f : 100f);
            SetSlot(BlendVoiceBCombo, BlendWeightBSlider, parsed.Count > 1 ? parsed[1].Voice : "af_bella", parsed.Count > 1 ? parsed[1].Weight / sum * 100f : 0f);
            SetSlot(BlendVoiceCCombo, BlendWeightCSlider, parsed.Count > 2 ? parsed[2].Voice : "", parsed.Count > 2 ? parsed[2].Weight / sum * 100f : 0f);
        }
        finally
        {
            _suppressBlendEvents = false;
        }
        ComputeWpfBlendRecipe();
        SynthLogBox.Text = $"Loaded companion preset '{preset.Name}': {preset.Recipe}";
    }

    private static void PopulateVoiceCombo(ComboBox combo, IReadOnlyList<string> voices, string defaultVoice, bool includeNone)
    {
        string? prev = (combo.SelectedItem as ComboBoxItem)?.Tag as string;
        combo.Items.Clear();
        if (includeNone)
            combo.Items.Add(new ComboBoxItem { Content = "(none)", Tag = "" });
        foreach (string v in voices)
            combo.Items.Add(new ComboBoxItem { Content = v, Tag = v });

        string target = prev ?? defaultVoice;
        for (int i = 0; i < combo.Items.Count; i++)
        {
            if (((combo.Items[i] as ComboBoxItem)?.Tag as string) == target)
            {
                combo.SelectedIndex = i;
                return;
            }
        }
        if (combo.Items.Count > 0) combo.SelectedIndex = 0;
    }

    private string ComputeWpfBlendRecipe()
    {
        if (BlendVoiceACombo == null || BlendVoiceBCombo == null || BlendVoiceCCombo == null ||
            BlendWeightASlider == null || BlendWeightBSlider == null || BlendWeightCSlider == null)
            return "af_heart";
        string vA = (BlendVoiceACombo.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
        string vB = (BlendVoiceBCombo.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
        string vC = (BlendVoiceCCombo.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
        int wA = (int)Math.Round(BlendWeightASlider.Value);
        int wB = (int)Math.Round(BlendWeightBSlider.Value);
        int wC = (int)Math.Round(BlendWeightCSlider.Value);

        if (BlendWeightALabel != null) BlendWeightALabel.Text = $"Voice A · {wA}%";
        if (BlendWeightBLabel != null) BlendWeightBLabel.Text = $"Voice B · {wB}%";
        if (BlendWeightCLabel != null) BlendWeightCLabel.Text = $"Voice C (Opt) · {wC}%";

        var active = new List<(string Voice, int Weight)>();
        if (!string.IsNullOrWhiteSpace(vA) && wA > 0) active.Add((vA, wA));
        if (!string.IsNullOrWhiteSpace(vB) && wB > 0) active.Add((vB, wB));
        if (!string.IsNullOrWhiteSpace(vC) && wC > 0) active.Add((vC, wC));

        string recipe;
        if (active.Count == 0) recipe = string.IsNullOrWhiteSpace(vA) ? "af_heart" : vA;
        else if (active.Count == 1) recipe = active[0].Voice;
        else
        {
            float sum = active.Sum(x => x.Weight);
            recipe = string.Join("+", active.Select(x => $"{(x.Weight / sum).ToString("F2", CultureInfo.InvariantCulture)}*{x.Voice}"));
        }

        if (BlendRecipeBox != null) BlendRecipeBox.Text = recipe;
        return recipe;
    }

    private void OnBlendSelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_suppressBlendEvents) ComputeWpfBlendRecipe();
    }

    private void OnBlendSliderChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!_suppressBlendEvents) ComputeWpfBlendRecipe();
    }

    private void OnBlendUseClick(object sender, RoutedEventArgs e)
    {
        string recipe = ComputeWpfBlendRecipe();
        SynthSpeakerBox.Text = recipe;
        SynthLogBox.Text = $"Loaded blend recipe into Synth speaker: {recipe}";
    }

    private void OnBlendAuditionClick(object sender, RoutedEventArgs e)
    {
        SynthSpeakerBox.Text = ComputeWpfBlendRecipe();
        OnSynthPlayClick(sender, e);
    }

    private async void OnBlendMatchReferenceClick(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Audio Files (*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.opus;*.aac)|*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.opus;*.aac|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() != true) return;

        SynthLogBox.Text = $"Analyzing {Path.GetFileName(dlg.FileName)} & matching against Kokoro studio voices...\n";
        try
        {
            var match = await Task.Run(() =>
            {
                WavAudioData wav = NativeWavCodec.ReadAudioFile(dlg.FileName);
                return NeuralKokoroEngine.MatchReferenceVoice(wav, Path.GetFileName(dlg.FileName), "auto");
            });

            _suppressBlendEvents = true;
            try
            {
                SynthSpeakerBox.Text = match.RecommendedRecipe;
                BlendRecipeBox.Text = match.RecommendedRecipe;
                SynthPitchSlider.Value = Math.Clamp(match.RecommendedPitchSemitones, -12, 12);

                var parts = match.RecommendedRecipe.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
                var parsed = new List<(string Voice, float Weight)>();
                foreach (string part in parts.Take(3))
                {
                    int star = part.IndexOf('*');
                    if (star > 0 && float.TryParse(part[..star].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out float w))
                        parsed.Add((part[(star + 1)..].Trim(), MathF.Max(0.05f, w)));
                    else
                        parsed.Add((part.Trim(), 1f));
                }
                float sum = MathF.Max(0.01f, parsed.Sum(x => x.Weight));
                SetSlot(BlendVoiceACombo, BlendWeightASlider, parsed.Count > 0 ? parsed[0].Voice : "af_heart", parsed.Count > 0 ? parsed[0].Weight / sum * 100f : 100f);
                SetSlot(BlendVoiceBCombo, BlendWeightBSlider, parsed.Count > 1 ? parsed[1].Voice : "af_bella", parsed.Count > 1 ? parsed[1].Weight / sum * 100f : 0f);
                SetSlot(BlendVoiceCCombo, BlendWeightCSlider, parsed.Count > 2 ? parsed[2].Voice : "", parsed.Count > 2 ? parsed[2].Weight / sum * 100f : 0f);
            }
            finally
            {
                _suppressBlendEvents = false;
            }
            ComputeWpfBlendRecipe();

            string rangeStr = match.VocalRange != null
                ? $"Vocal Range: {match.VocalRange.LowestNote} -> {match.VocalRange.HighestNote} ({match.VocalRange.SpanOctaves:F2} oct, {match.VocalRange.VoiceClassification})\n"
                : "";
            string topStr = string.Join(", ", match.TopMatches.Take(4).Select(m => $"{m.Voice} ({m.Similarity:F1}%)"));
            SynthLogBox.Text = $"Matched '{match.ReferenceName}' (F0={match.ReferenceF0Hz:F1} Hz, Centroid={match.ReferenceCentroidHz:F0} Hz)\n{rangeStr}Recommended Blend: {match.RecommendedRecipe}\nTop Matches: {topStr}";
        }
        catch (Exception ex)
        {
            SynthLogBox.Text = $"Voice match error: {ex.Message}";
        }
    }

    private void OnBlendSavePresetClick(object sender, RoutedEventArgs e)
    {
        string name = BlendPresetNameBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(name))
        {
            SynthLogBox.Text = "Enter a companion preset name first (e.g. ash or lyra).";
            return;
        }
        try
        {
            string recipe = ComputeWpfBlendRecipe();
            var saved = NeuralKokoroEngine.SaveCustomVoicePreset(new CustomVoicePreset(
                Name: name,
                Recipe: recipe,
                Speed: (float)SynthSpeedSlider.Value,
                PitchSemitones: (float)SynthPitchSlider.Value,
                FormantSemitones: (float)SynthFormantSlider.Value,
                Notes: BlendPresetNotesBox.Text.Trim()));
            SynthSpeakerBox.Text = saved.Name;
            RefreshVoiceBlenderData();
            SynthLogBox.Text = $"Saved companion voice preset '{saved.Name}' ({saved.Recipe}) -> {NeuralKokoroEngine.GetCustomPresetsPath()}";
        }
        catch (Exception ex)
        {
            SynthLogBox.Text = $"Save preset error: {ex.Message}";
        }
    }

    private void OnBlendLoadPresetClick(object sender, RoutedEventArgs e)
    {
        string? name = (SavedPresetsCombo.SelectedItem as ComboBoxItem)?.Tag as string;
        var preset = _savedPresets.FirstOrDefault(p => p.Name.Equals(name, StringComparison.OrdinalIgnoreCase));
        if (preset == null) return;

        _suppressBlendEvents = true;
        try
        {
            SynthSpeakerBox.Text = preset.Name;
            BlendPresetNameBox.Text = preset.Name;
            BlendPresetNotesBox.Text = preset.Notes;
            SynthSpeedSlider.Value = Math.Clamp(preset.Speed, 0.5, 2.0);
            SynthPitchSlider.Value = Math.Clamp(preset.PitchSemitones, -12, 12);
            SynthFormantSlider.Value = Math.Clamp(preset.FormantSemitones, -6, 6);

            var parts = preset.Recipe.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            var parsed = new List<(string Voice, float Weight)>();
            foreach (string part in parts.Take(3))
            {
                int star = part.IndexOf('*');
                if (star > 0 && float.TryParse(part[..star].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out float w))
                    parsed.Add((part[(star + 1)..].Trim(), MathF.Max(0.05f, w)));
                else
                    parsed.Add((part.Trim(), 1f));
            }
            float sum = MathF.Max(0.01f, parsed.Sum(x => x.Weight));

            SetSlot(BlendVoiceACombo, BlendWeightASlider, parsed.Count > 0 ? parsed[0].Voice : "af_heart", parsed.Count > 0 ? parsed[0].Weight / sum * 100f : 100f);
            SetSlot(BlendVoiceBCombo, BlendWeightBSlider, parsed.Count > 1 ? parsed[1].Voice : "af_bella", parsed.Count > 1 ? parsed[1].Weight / sum * 100f : 0f);
            SetSlot(BlendVoiceCCombo, BlendWeightCSlider, parsed.Count > 2 ? parsed[2].Voice : "", parsed.Count > 2 ? parsed[2].Weight / sum * 100f : 0f);
        }
        finally
        {
            _suppressBlendEvents = false;
        }
        ComputeWpfBlendRecipe();
        SynthLogBox.Text = $"Loaded companion preset '{preset.Name}': {preset.Recipe}";
    }

    private static void SetSlot(ComboBox combo, Slider slider, string voice, float pct)
    {
        for (int i = 0; i < combo.Items.Count; i++)
        {
            if (((combo.Items[i] as ComboBoxItem)?.Tag as string) == voice)
            {
                combo.SelectedIndex = i;
                break;
            }
        }
        slider.Value = Math.Clamp(Math.Round(pct / 5.0) * 5.0, 0, 100);
    }

    private void OnBlendDeletePresetClick(object sender, RoutedEventArgs e)
    {
        string? name = (SavedPresetsCombo.SelectedItem as ComboBoxItem)?.Tag as string;
        if (string.IsNullOrWhiteSpace(name)) return;
        if (NeuralKokoroEngine.DeleteCustomVoicePreset(name))
        {
            RefreshVoiceBlenderData();
            SynthLogBox.Text = $"Deleted companion voice preset '{name}'.";
        }
    }
}
