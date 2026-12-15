// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace VocalForge.Core;

public sealed class VocalForgeJob
{
    private readonly object _sync = new();
    private readonly List<string> _logs = new();
    private readonly List<float> _lossHistory = new();

    public required string Id { get; init; }
    public required string Kind { get; init; }
    public DateTime StartedUtc { get; init; } = DateTime.UtcNow;
    public DateTime? CompletedUtc { get; private set; }
    public string Status { get; private set; } = "running"; // running | completed | failed | cancelled
    public string? Error { get; private set; }
    public object? Result { get; private set; }
    public VocalTrainMetrics? LatestMetrics { get; private set; }
    public string? PreviewAudioUrl { get; private set; }
    internal CancellationTokenSource Cts { get; } = new();

    public void AppendLog(string line)
    {
        lock (_sync)
        {
            _logs.Add($"[{DateTime.UtcNow:HH:mm:ss}] {line}");
            if (_logs.Count > 250) _logs.RemoveAt(0);
        }
    }

    public void RecordMetrics(VocalTrainMetrics m)
    {
        lock (_sync)
        {
            LatestMetrics = m;
            _lossHistory.Add(float.IsFinite(m.FlowLoss) ? m.FlowLoss : 0f);
            if (_lossHistory.Count > 500) _lossHistory.RemoveAt(0);
        }
    }

    public void SetPreviewAudioUrl(string? url)
    {
        lock (_sync) { PreviewAudioUrl = url; }
    }

    public void MarkCompleted(object? result)
    {
        lock (_sync)
        {
            Status = "completed";
            Result = result;
            CompletedUtc = DateTime.UtcNow;
        }
    }

    public void MarkFailed(string error)
    {
        lock (_sync)
        {
            Status = "failed";
            Error = error;
            CompletedUtc = DateTime.UtcNow;
        }
    }

    public void MarkCancelled()
    {
        lock (_sync)
        {
            Status = "cancelled";
            CompletedUtc = DateTime.UtcNow;
        }
    }

    public object ToSnapshot()
    {
        lock (_sync)
        {
            return new
            {
                id = Id,
                kind = Kind,
                status = Status,
                started_utc = StartedUtc,
                completed_utc = CompletedUtc,
                error = Error,
                latest_metrics = LatestMetrics,
                loss_history = _lossHistory.ToArray(),
                preview_audio_url = PreviewAudioUrl,
                logs = _logs.ToArray(),
                result = Result
            };
        }
    }
}

/// <summary>
/// Zero-NuGet embedded TcpListener HTTP/1.1 REST, OpenAI-compatible /v1/audio/speech TTS server,
/// async job orchestrator, and dark-mode Headless Web Workbench for Vocal Forge.
/// Binds loopback by default with fail-closed security headers and optional Bearer/X-API-Key auth.
/// </summary>
public sealed class VocalForgeApiServer : IAsyncDisposable
{
    private const int MaxHeaderBytes = 64 * 1024;
    private const int MaxBodyBytes = 32 * 1024 * 1024; // 32 MB for WAV uploads
    private const int MaxCachedAudioClips = 48;
    private static readonly HttpClient ProbeHttp = new(new HttpClientHandler { AllowAutoRedirect = false }) { Timeout = TimeSpan.FromSeconds(2.5) };

    private readonly TcpListener _listener;
    private readonly CancellationTokenSource _cts = new();
    private readonly ConcurrentDictionary<string, VocalForgeJob> _jobs = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, byte[]> _audioCache = new(StringComparer.Ordinal);
    private readonly ConcurrentQueue<string> _audioCacheOrder = new();
    private readonly ConcurrentDictionary<string, (DateTime LastWriteUtc, NativeVocalTrainer Model)> _modelCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly Lazy<string> _studioHtml;
    private readonly byte[]? _apiKeyUtf8;
    private Task? _acceptLoop;

    public int Port { get; private set; }
    public string BindAddress { get; }
    public string WorkspaceDir { get; }
    public string? DefaultCheckpointPath { get; set; }

    public VocalForgeApiServer(
        string host = "127.0.0.1",
        int port = 18940,
        string? workspaceDir = null,
        string? apiKey = null,
        string? defaultCheckpointPath = null)
    {
        string normalizedHost = string.IsNullOrWhiteSpace(host) || host.Equals("localhost", StringComparison.OrdinalIgnoreCase)
            ? "127.0.0.1"
            : host.Trim();
        BindAddress = normalizedHost;
        Port = port;
        WorkspaceDir = string.IsNullOrWhiteSpace(workspaceDir) ? Directory.GetCurrentDirectory() : Path.GetFullPath(workspaceDir);
        DefaultCheckpointPath = defaultCheckpointPath;
        _apiKeyUtf8 = !string.IsNullOrWhiteSpace(apiKey) ? Encoding.UTF8.GetBytes(apiKey.Trim()) : null;
        _studioHtml = new Lazy<string>(LoadEmbeddedStudioHtml);

        IPAddress ip = IPAddress.Parse(normalizedHost);
        _listener = new TcpListener(ip, port);
    }

    public void Start()
    {
        _listener.Start();
        Port = ((IPEndPoint)_listener.LocalEndpoint).Port;
        _acceptLoop = Task.Run(() => AcceptLoopAsync(_cts.Token));
    }

    private async Task AcceptLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                TcpClient client = await _listener.AcceptTcpClientAsync(ct);
                // Do not pass ct to Task.Run so an accepted client socket is always disposed inside HandleClientAsync
                _ = Task.Run(() => HandleClientAsync(client, ct));
            }
            catch (OperationCanceledException) { break; }
            catch (ObjectDisposedException) { break; }
            catch { }
        }
    }

    private async Task HandleClientAsync(TcpClient client, CancellationToken ct)
    {
        using (client)
        await using (NetworkStream stream = client.GetStream())
        {
            using var reqCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            reqCts.CancelAfter(TimeSpan.FromSeconds(120));
            string? corsOrigin = null;

            try
            {
                var (method, path, headers, bodyBytes) = await ReadHttpRequestAsync(stream, reqCts.Token);
                if (method == null || path == null) return;
                corsOrigin = GetAllowedCorsOrigin(headers);

                if (method == "OPTIONS")
                {
                    await WriteResponseAsync(stream, "204 No Content", "text/plain", [], reqCts.Token, corsOrigin);
                    return;
                }

                // Auth check for API routes when ApiKey is configured
                if (_apiKeyUtf8 != null && (path.StartsWith("/api/", StringComparison.Ordinal) || path.StartsWith("/v1/", StringComparison.Ordinal)))
                {
                    if (!path.Equals("/api/health", StringComparison.Ordinal) && !IsAuthorized(headers, path))
                    {
                        await WriteJsonAsync(stream, "401 Unauthorized", new { error = "Missing or invalid API key." }, reqCts.Token, corsOrigin);
                        return;
                    }
                }

                var (status, contentType, respBytes) = RouteRequest(method, path, headers, bodyBytes);
                await WriteResponseAsync(stream, status, contentType, respBytes, reqCts.Token, corsOrigin);
            }
            catch (PayloadTooLargeException)
            {
                try { await WriteJsonAsync(stream, "413 Content Too Large", new { error = "Request payload exceeds 32 MB limit." }, CancellationToken.None, corsOrigin); } catch { }
            }
            catch (BadHttpRequestException brex)
            {
                try { await WriteJsonAsync(stream, "400 Bad Request", new { error = brex.Message }, CancellationToken.None, corsOrigin); } catch { }
            }
            catch (JsonException jex)
            {
                try { await WriteJsonAsync(stream, "400 Bad Request", new { error = $"Invalid JSON body: {jex.Message}" }, CancellationToken.None, corsOrigin); } catch { }
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                try { await WriteJsonAsync(stream, "500 Internal Server Error", new { error = ex.Message }, CancellationToken.None, corsOrigin); } catch { }
            }
        }
    }

    private sealed class PayloadTooLargeException : Exception;
    private sealed class BadHttpRequestException(string message) : Exception(message);

    private static async Task<(string? Method, string? Path, Dictionary<string, string> Headers, byte[] Body)> ReadHttpRequestAsync(
        NetworkStream stream,
        CancellationToken ct)
    {
        using var headerMs = new MemoryStream();
        byte[] tmp = new byte[4096];
        int headerEndOffset = -1;

        while (headerEndOffset < 0)
        {
            int n = await stream.ReadAsync(tmp, ct);
            if (n <= 0) return (null, null, new(), []);
            headerMs.Write(tmp, 0, n);

            byte[] buf = headerMs.GetBuffer();
            int len = (int)headerMs.Length;
            for (int i = Math.Max(0, len - n - 3); i <= len - 4; i++)
            {
                if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n')
                {
                    headerEndOffset = i;
                    break;
                }
            }
            if (headerEndOffset < 0 && len > MaxHeaderBytes)
                throw new PayloadTooLargeException();
        }

        byte[] allInitial = headerMs.ToArray();
        string headText = Encoding.UTF8.GetString(allInitial, 0, headerEndOffset);
        string[] lines = headText.Split("\r\n", StringSplitOptions.RemoveEmptyEntries);
        if (lines.Length == 0) return (null, null, new(), []);
        string[] reqParts = lines[0].Split(' ');
        if (reqParts.Length < 2) return (null, null, new(), []);

        string method = reqParts[0].ToUpperInvariant();
        string rawTarget = reqParts[1];
        int qIdx = rawTarget.IndexOf('?');
        string path = qIdx >= 0 ? rawTarget[..qIdx] : rawTarget;
        string rawQuery = qIdx >= 0 ? rawTarget[(qIdx + 1)..] : "";

        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        for (int i = 1; i < lines.Length; i++)
        {
            int colon = lines[i].IndexOf(':');
            if (colon > 0)
                headers[lines[i][..colon].Trim()] = lines[i][(colon + 1)..].Trim();
        }
        headers["X-Internal-Query"] = rawQuery;

        if (headers.TryGetValue("Expect", out string? expect) && expect.Contains("100-continue", StringComparison.OrdinalIgnoreCase))
        {
            byte[] cont = "HTTP/1.1 100 Continue\r\n\r\n"u8.ToArray();
            await stream.WriteAsync(cont, ct);
        }

        int bodyStart = headerEndOffset + 4;
        int alreadyHave = Math.Max(0, allInitial.Length - bodyStart);

        bool isChunked = headers.TryGetValue("Transfer-Encoding", out string? te)
            && te.Contains("chunked", StringComparison.OrdinalIgnoreCase);
        if (isChunked)
        {
            byte[] chunkedBody = await ReadChunkedBodyAsync(stream, allInitial, bodyStart, alreadyHave, ct);
            return (method, path, headers, chunkedBody);
        }

        long contentLength = 0;
        if (headers.TryGetValue("Content-Length", out string? clStr))
        {
            if (!long.TryParse(clStr.Trim(), out long parsedCl) || parsedCl < 0)
                throw new BadHttpRequestException("Invalid Content-Length header.");
            if (parsedCl > MaxBodyBytes)
                throw new PayloadTooLargeException();
            contentLength = parsedCl;
        }

        if (contentLength == 0)
        {
            if (alreadyHave == 0) return (method, path, headers, []);
            if (alreadyHave > MaxBodyBytes) throw new PayloadTooLargeException();
            byte[] slice = new byte[alreadyHave];
            Buffer.BlockCopy(allInitial, bodyStart, slice, 0, alreadyHave);
            return (method, path, headers, slice);
        }

        int targetLen = (int)contentLength;
        byte[] body = new byte[targetLen];
        int copyNow = Math.Min(alreadyHave, targetLen);
        if (copyNow > 0)
            Buffer.BlockCopy(allInitial, bodyStart, body, 0, copyNow);

        int got = copyNow;
        while (got < targetLen)
        {
            int n = await stream.ReadAsync(body.AsMemory(got, targetLen - got), ct);
            if (n <= 0) break;
            got += n;
        }

        if (got < targetLen)
            throw new BadHttpRequestException($"Truncated request body: received {got} of {targetLen} bytes.");

        return (method, path, headers, body);
    }

    private static async Task<byte[]> ReadChunkedBodyAsync(NetworkStream stream, byte[] initialBuf, int offset, int count, CancellationToken ct)
    {
        using var rawBuf = new MemoryStream();
        if (count > 0) rawBuf.Write(initialBuf, offset, count);
        using var decoded = new MemoryStream();
        byte[] readTmp = new byte[8192];
        int pos = 0;

        async Task EnsureBytesAsync(int needed)
        {
            while (rawBuf.Length - pos < needed)
            {
                int n = await stream.ReadAsync(readTmp, ct);
                if (n <= 0) throw new BadHttpRequestException("Unexpected EOF in chunked request body.");
                long curPos = rawBuf.Position;
                rawBuf.Position = rawBuf.Length;
                rawBuf.Write(readTmp, 0, n);
                rawBuf.Position = curPos;
            }
        }

        async Task<string> ReadLineAsync()
        {
            while (true)
            {
                byte[] buf = rawBuf.GetBuffer();
                int len = (int)rawBuf.Length;
                for (int i = pos; i <= len - 2; i++)
                {
                    if (buf[i] == '\r' && buf[i + 1] == '\n')
                    {
                        string line = Encoding.ASCII.GetString(buf, pos, i - pos);
                        pos = i + 2;
                        return line;
                    }
                }
                if (len - pos > 4096) throw new BadHttpRequestException("Chunk header line too long.");
                int n = await stream.ReadAsync(readTmp, ct);
                if (n <= 0) throw new BadHttpRequestException("Unexpected EOF reading chunk header.");
                rawBuf.Position = rawBuf.Length;
                rawBuf.Write(readTmp, 0, n);
            }
        }

        while (true)
        {
            string sizeLine = (await ReadLineAsync()).Split(';')[0].Trim();
            if (!int.TryParse(sizeLine, System.Globalization.NumberStyles.HexNumber, System.Globalization.CultureInfo.InvariantCulture, out int chunkSize) || chunkSize < 0)
                throw new BadHttpRequestException($"Invalid chunk size '{sizeLine}'.");
            if (chunkSize == 0) break;
            if (decoded.Length + chunkSize > MaxBodyBytes)
                throw new PayloadTooLargeException();

            await EnsureBytesAsync(chunkSize + 2);
            byte[] buf = rawBuf.GetBuffer();
            decoded.Write(buf, pos, chunkSize);
            pos += chunkSize + 2;
        }

        return decoded.ToArray();
    }

    private bool IsAuthorized(Dictionary<string, string> headers, string path)
    {
        if (_apiKeyUtf8 == null) return true;
        string? supplied = null;
        if (headers.TryGetValue("Authorization", out string? auth) && auth.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
            supplied = auth["Bearer ".Length..].Trim();
        else if (headers.TryGetValue("X-API-Key", out string? xk))
            supplied = xk.Trim();
        else if ((path.StartsWith("/api/audio/", StringComparison.Ordinal) || path == "/api/dataset/clip") &&
                 headers.TryGetValue("X-Internal-Query", out string? rq) &&
                 ParseQueryParams(rq).TryGetValue("api_key", out string? qk))
            supplied = qk.Trim();

        if (string.IsNullOrEmpty(supplied)) return false;
        byte[] suppliedBytes = Encoding.UTF8.GetBytes(supplied);
        return suppliedBytes.Length == _apiKeyUtf8.Length && CryptographicOperations.FixedTimeEquals(suppliedBytes, _apiKeyUtf8);
    }

    private string? GetAllowedCorsOrigin(Dictionary<string, string> headers)
    {
        if (!headers.TryGetValue("Origin", out string? origin) || string.IsNullOrWhiteSpace(origin))
            return null;
        if (!Uri.TryCreate(origin.Trim(), UriKind.Absolute, out Uri? uri))
            return null;
        if (uri.Scheme is not ("http" or "https"))
            return null;
        // Never allow arbitrary internet origins to hit local studio APIs (prevents drive-by localhost attacks)
        bool isLoopback = uri.IsLoopback || uri.Host.Equals("localhost", StringComparison.OrdinalIgnoreCase);
        bool matchesBind = !string.IsNullOrWhiteSpace(BindAddress) && uri.Host.Equals(BindAddress, StringComparison.OrdinalIgnoreCase);
        return (isLoopback || matchesBind) ? origin.Trim() : null;
    }

    public static bool IsAllowedLocalEndpointUrl(string url, out string reason)
    {
        reason = "";
        if (!Uri.TryCreate(url, UriKind.Absolute, out Uri? uri) || (uri.Scheme != "http" && uri.Scheme != "https"))
        {
            reason = "Only http/https URLs are supported.";
            return false;
        }
        string host = uri.Host.Trim().ToLowerInvariant();
        if (host is "metadata.google.internal" or "metadata" or "169.254.169.254")
        {
            reason = "Cloud metadata endpoints are blocked.";
            return false;
        }
        if (uri.IsLoopback || host == "localhost")
            return true;

        if (IPAddress.TryParse(host, out IPAddress? ip))
        {
            if (IPAddress.IsLoopback(ip)) return true;
            if (ip.AddressFamily == System.Net.Sockets.AddressFamily.InterNetwork)
            {
                byte[] b = ip.GetAddressBytes();
                // Allow RFC1918 private LAN & CGNAT (100.64.0.0/10) only; block link-local 169.254.x.x & public internet SSRF
                if (b[0] == 169 && b[1] == 254) { reason = "Link-local metadata addresses are blocked."; return false; }
                bool isPrivate = b[0] == 10 || (b[0] == 172 && b[1] >= 16 && b[1] <= 31) || (b[0] == 192 && b[1] == 168) || (b[0] == 100 && b[1] >= 64 && b[1] <= 127);
                if (isPrivate) return true;
            }
            if (ip.AddressFamily == System.Net.Sockets.AddressFamily.InterNetworkV6 && ip.IsIPv6LinkLocal)
            {
                reason = "IPv6 link-local addresses are blocked.";
                return false;
            }
        }
        reason = "SSRF guard: only localhost or private LAN endpoints are permitted.";
        return false;
    }

    private (string Status, string ContentType, byte[] Body) RouteRequest(
        string method,
        string path,
        Dictionary<string, string> headers,
        byte[] bodyBytes)
    {
        if (method == "GET" && (path == "/" || path == "/index.html"))
            return ("200 OK", "text/html; charset=utf-8", Encoding.UTF8.GetBytes(_studioHtml.Value));

        if (method == "GET" && path == "/favicon.ico")
            return ("204 No Content", "image/x-icon", []);

        if (method == "GET" && path == "/api/health")
        {
            return JsonOk(new
            {
                ok = true,
                service = "vocal-forge",
                version = "0.3.0",
                target_framework = ".NET 10",
                simd = ScalarMath.IsHardwareAccelerated,
                simd_width = ScalarMath.SimdWidth,
                workspace = WorkspaceDir,
                active_jobs = _jobs.Values.Count(j => j.Status == "running")
            });
        }

        if (method == "GET" && path == "/api/license")
        {
            return JsonOk(new
            {
                spdx = "AGPL-3.0-only OR LicenseRef-VocalForge-Commercial",
                owner = "Daniel Elliott / Barrer Software"
            });
        }

        if (method == "GET" && path == "/api/doctor")
        {
            var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
            var est = VocalBlueprint.Estimate(cfg);
            var ckpts = VocalCheckpointInspector.DiscoverCheckpoints(WorkspaceDir, 32);
            return JsonOk(new
            {
                version = "0.3.0",
                runtime = Environment.Version.ToString(),
                cores = Environment.ProcessorCount,
                os = Environment.OSVersion.ToString(),
                simd_accelerated = ScalarMath.IsHardwareAccelerated,
                simd_lanes = ScalarMath.SimdWidth,
                g2p_tokens = CleanRoomG2p.Inventory.Length,
                workspace = WorkspaceDir,
                default_checkpoint = DefaultCheckpointPath,
                checkpoints_found = ckpts.Count,
                default_preset = est
            });
        }

        if (method == "GET" && path == "/api/blueprint")
        {
            var presets = Enum.GetValues<VocalModelArchitecture>().Select(a =>
            {
                var cfg = VocalBlueprint.CreatePreset(a);
                var est = VocalBlueprint.Estimate(cfg);
                return new { config = cfg, estimate = est };
            });
            return JsonOk(presets);
        }

        if (method == "GET" && path == "/api/checkpoints")
        {
            var list = VocalCheckpointInspector.DiscoverCheckpoints(WorkspaceDir, 64);
            return JsonOk(new { workspace = WorkspaceDir, checkpoints = list });
        }

        if (method == "GET" && path == "/v1/models")
        {
            var ckpts = VocalCheckpointInspector.DiscoverCheckpoints(WorkspaceDir, 32)
                .Where(c => c.FilePath.EndsWith(".vfckpt", StringComparison.OrdinalIgnoreCase))
                .ToList();
            var data = new List<object>
            {
                new { id = "vocal-forge-default", @object = "model", owned_by = "barrer-software", speakers = new[] { "default" } }
            };
            foreach (var c in ckpts)
            {
                data.Add(new
                {
                    id = Path.GetFileNameWithoutExtension(c.FilePath),
                    @object = "model",
                    owned_by = "vocal-forge",
                    path = c.FilePath,
                    speakers = c.Speakers
                });
            }
            return JsonOk(new { @object = "list", data });
        }

        if (method == "GET" && path == "/v1/audio/voices")
        {
            var presets = NeuralKokoroEngine.ListCustomVoicePresets();
            var neural = NeuralKokoroEngine.GetStatus();
            var voices = new List<string>();
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            void AddVoice(string v)
            {
                if (!string.IsNullOrWhiteSpace(v) && seen.Add(v))
                    voices.Add(v);
            }

            foreach (var p in presets) AddVoice(p.Name);
            AddVoice("default");
            foreach (var v in neural.Voices) AddVoice(v);
            foreach (var c in VocalCheckpointInspector.DiscoverCheckpoints(WorkspaceDir, 32))
                foreach (var spk in c.Speakers)
                    AddVoice(spk);

            return JsonOk(new
            {
                neural_installed = neural.Installed,
                voices,
                presets,
                kokoro_voices = neural.Voices
            });
        }

        if (method == "GET" && path == "/api/voices/presets")
        {
            var neural = NeuralKokoroEngine.GetStatus();
            return JsonOk(new
            {
                ok = true,
                neural_installed = neural.Installed,
                presets = NeuralKokoroEngine.ListCustomVoicePresets(),
                kokoro_voices = neural.Voices
            });
        }

        if (method == "POST" && path == "/api/voices/presets")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string name = GetStr(doc.RootElement, "name") ?? GetStr(doc.RootElement, "Name") ?? "";
            string recipe = GetStr(doc.RootElement, "recipe") ?? GetStr(doc.RootElement, "Recipe") ?? "";
            float speed = GetFloat(doc.RootElement, "speed", GetFloat(doc.RootElement, "Speed", 1.0f));
            float pitch = GetFloat(doc.RootElement, "pitch_semitones", GetFloat(doc.RootElement, "PitchSemitones", 0f));
            float formant = GetFloat(doc.RootElement, "formant_semitones", GetFloat(doc.RootElement, "FormantSemitones", 0f));
            string notes = GetStr(doc.RootElement, "notes") ?? GetStr(doc.RootElement, "Notes") ?? "";

            try
            {
                var saved = NeuralKokoroEngine.SaveCustomVoicePreset(new CustomVoicePreset(name, recipe, speed, pitch, formant, notes));
                return JsonOk(new { ok = true, preset = saved, presets = NeuralKokoroEngine.ListCustomVoicePresets() });
            }
            catch (ArgumentException aex)
            {
                return JsonError("400 Bad Request", aex.Message);
            }
        }

        if (method == "DELETE" && path.StartsWith("/api/voices/presets/", StringComparison.Ordinal))
        {
            string rawName = Uri.UnescapeDataString(path["/api/voices/presets/".Length..]).Trim();
            bool deleted = NeuralKokoroEngine.DeleteCustomVoicePreset(rawName);
            return JsonOk(new { ok = true, deleted, name = rawName, presets = NeuralKokoroEngine.ListCustomVoicePresets() });
        }

        if (method == "POST" && path == "/api/voices/match-reference")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string refPath = GetStr(doc.RootElement, "path") ?? "";
            string gender = GetStr(doc.RootElement, "gender") ?? "auto";
            string? saveAs = GetStr(doc.RootElement, "save_as");
            if (string.IsNullOrWhiteSpace(refPath) || !File.Exists(refPath) || !NativeWavCodec.IsSupportedAudioExtension(refPath))
                return JsonError("400 Bad Request", "Valid existing audio file path (.wav, .m4a, .mp3, .flac, .ogg) required.");

            WavAudioData wav = NativeWavCodec.ReadAudioFile(refPath);
            VoiceMatchResult match = NeuralKokoroEngine.MatchReferenceVoice(wav, Path.GetFileName(refPath), gender);
            CustomVoicePreset? saved = null;
            if (!string.IsNullOrWhiteSpace(saveAs))
            {
                saved = NeuralKokoroEngine.SaveCustomVoicePreset(new CustomVoicePreset(
                    saveAs, match.RecommendedRecipe, 1.0f, match.RecommendedPitchSemitones, match.RecommendedFormantSemitones,
                    $"Matched from {match.ReferenceName} ({match.VocalRange?.LowestNote ?? "?"}-{match.VocalRange?.HighestNote ?? "?"})"));
            }
            return JsonOk(new { ok = true, match, saved_preset = saved, presets = NeuralKokoroEngine.ListCustomVoicePresets() });
        }

        if (method == "POST" && path == "/api/voices/match-reference/upload")
        {
            if (bodyBytes.Length < 44)
                return JsonError("400 Bad Request", "Upload raw binary audio bytes (.wav, .m4a, .mp3, .flac, .ogg).");

            string filename = headers.TryGetValue("X-File-Name", out string? fn) && !string.IsNullOrWhiteSpace(fn)
                ? Path.GetFileName(Uri.UnescapeDataString(fn))
                : "reference.wav";
            string gender = headers.TryGetValue("X-Gender", out string? g) && !string.IsNullOrWhiteSpace(g) ? g.Trim() : "auto";
            string? saveAs = headers.TryGetValue("X-Save-As", out string? sa) && !string.IsNullOrWhiteSpace(sa) ? Uri.UnescapeDataString(sa).Trim() : null;

            WavAudioData wav = NativeWavCodec.DecodeAudioBytes(bodyBytes, filename);
            VoiceMatchResult match = NeuralKokoroEngine.MatchReferenceVoice(wav, filename, gender);
            CustomVoicePreset? saved = null;
            if (!string.IsNullOrWhiteSpace(saveAs))
            {
                saved = NeuralKokoroEngine.SaveCustomVoicePreset(new CustomVoicePreset(
                    saveAs, match.RecommendedRecipe, 1.0f, match.RecommendedPitchSemitones, match.RecommendedFormantSemitones,
                    $"Matched from {match.ReferenceName} ({match.VocalRange?.LowestNote ?? "?"}-{match.VocalRange?.HighestNote ?? "?"})"));
            }
            return JsonOk(new { ok = true, match, saved_preset = saved, presets = NeuralKokoroEngine.ListCustomVoicePresets() });
        }

        if (method == "GET" && path == "/api/neural/status")
        {
            return JsonOk(NeuralKokoroEngine.GetStatus());
        }

        if (method == "POST" && path == "/api/neural/install")
        {
            VocalForgeJob job = StartBackgroundJob("install-neural", j =>
                NeuralKokoroEngine.EnsureInstalledAsync(j.AppendLog, j.Cts.Token).GetAwaiter().GetResult());
            return JsonOk(new { ok = true, job_id = job.Id, job = job.ToSnapshot() });
        }

        if ((method == "GET" || method == "POST") && path == "/api/haven/probe")
        {
            string url = "http://127.0.0.1:18799";
            if (method == "POST" && bodyBytes.Length > 0)
            {
                using var doc = ParseJsonBody(bodyBytes);
                string? reqUrl = GetStr(doc.RootElement, "url");
                if (!string.IsNullOrWhiteSpace(reqUrl)) url = reqUrl.Trim();
            }
            return JsonOk(ProbeHavenServer(url));
        }

        if (method == "GET" && path == "/api/jobs")
        {
            var list = _jobs.Values
                .OrderByDescending(j => j.StartedUtc)
                .Take(32)
                .Select(j => j.ToSnapshot())
                .ToArray();
            return JsonOk(new { jobs = list });
        }

        if (method == "GET" && path.StartsWith("/api/jobs/", StringComparison.Ordinal))
        {
            string id = path["/api/jobs/".Length..];
            if (_jobs.TryGetValue(id, out var job))
                return JsonOk(job.ToSnapshot());
            return JsonError("404 Not Found", "Job not found.");
        }

        if (method == "POST" && path.StartsWith("/api/jobs/", StringComparison.Ordinal) && path.EndsWith("/cancel", StringComparison.Ordinal))
        {
            string id = path["/api/jobs/".Length..^"/cancel".Length];
            if (_jobs.TryGetValue(id, out var job))
            {
                job.Cts.Cancel();
                return JsonOk(new { ok = true, id, status = "cancelling" });
            }
            return JsonError("404 Not Found", "Job not found.");
        }

        if (method == "GET" && path.StartsWith("/api/audio/", StringComparison.Ordinal))
        {
            string token = path["/api/audio/".Length..];
            if (_audioCache.TryGetValue(token, out byte[]? wav))
                return ("200 OK", "audio/wav", wav);
            return JsonError("404 Not Found", "Audio clip not found or expired.");
        }

        if (method == "POST" && path == "/api/g2p")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string text = GetStr(doc.RootElement, "text") ?? "";
            float speed = GetFloat(doc.RootElement, "speed", 1.0f);
            string normalized = CleanRoomG2p.NormalizeText(text);
            var (phonemes, ids) = CleanRoomG2p.Encode(text);
            int estFrames = CleanRoomG2p.EstimateNaturalFrameCount(ids, speed);
            return JsonOk(new
            {
                text,
                normalized,
                phonemes,
                token_ids = ids,
                token_count = ids.Length,
                estimated_frames = estFrames,
                estimated_seconds = Math.Round(estFrames * 256.0 / 24000.0, 2)
            });
        }

        if (method == "POST" && path == "/api/audit")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string targetPath = GetStr(doc.RootElement, "path") ?? "";
            float minSnr = GetFloat(doc.RootElement, "min_snr", 15.0f);
            bool visualize = GetBool(doc.RootElement, "visualize", false);

            if (string.IsNullOrWhiteSpace(targetPath) || !NativeWavCodec.IsSupportedAudioExtension(targetPath) || !File.Exists(targetPath))
                return JsonError("400 Bad Request", "Valid existing audio file path (.wav, .m4a, .mp3, .flac, .ogg) required.");

            WavAudioData wav = NativeWavCodec.ReadAudioFile(targetPath);
            if (visualize)
            {
                VocalAuditVisualization viz = VocalDspProfiler.AnalyzeWithVisualization(wav, targetPath, minSnr);
                byte[] playableWav = targetPath.EndsWith(".wav", StringComparison.OrdinalIgnoreCase)
                    ? File.ReadAllBytes(targetPath)
                    : NativeWavCodec.EncodeWavPcm16(wav.MonoSamples, wav.SampleRate);
                string audioToken = StoreAudioBytes(playableWav);
                return JsonOk(new
                {
                    profile = viz.Profile,
                    vocal_range = viz.VocalRange,
                    waveform_min = viz.WaveformMin,
                    waveform_max = viz.WaveformMax,
                    f0_contour_hz = viz.F0ContourHz,
                    energy_contour_db = viz.EnergyContourDb,
                    mel_rows = viz.MelHeatmapRows,
                    mel_cols = viz.MelHeatmapCols,
                    mel_heatmap_base64 = Convert.ToBase64String(viz.MelHeatmapBytes),
                    audio_url = $"/api/audio/{audioToken}"
                });
            }

            VocalAudioProfile profile = VocalDspProfiler.Analyze(wav, targetPath, minSnr);
            return JsonOk(profile);
        }

        if (method == "POST" && path == "/api/audit/upload")
        {
            if (bodyBytes.Length < 44)
                return JsonError("400 Bad Request", "Upload raw binary audio bytes (.wav, .m4a, .mp3, .flac, .ogg).");

            string filename = headers.TryGetValue("X-File-Name", out string? fn) && !string.IsNullOrWhiteSpace(fn)
                ? Path.GetFileName(Uri.UnescapeDataString(fn))
                : "uploaded.wav";

            WavAudioData wav = NativeWavCodec.DecodeAudioBytes(bodyBytes, filename);
            VocalAuditVisualization viz = VocalDspProfiler.AnalyzeWithVisualization(wav, filename);
            byte[] playableWav = filename.EndsWith(".wav", StringComparison.OrdinalIgnoreCase)
                ? bodyBytes
                : NativeWavCodec.EncodeWavPcm16(wav.MonoSamples, wav.SampleRate);
            string audioToken = StoreAudioBytes(playableWav);
            return JsonOk(new
            {
                profile = viz.Profile,
                vocal_range = viz.VocalRange,
                waveform_min = viz.WaveformMin,
                waveform_max = viz.WaveformMax,
                f0_contour_hz = viz.F0ContourHz,
                energy_contour_db = viz.EnergyContourDb,
                mel_rows = viz.MelHeatmapRows,
                mel_cols = viz.MelHeatmapCols,
                mel_heatmap_base64 = Convert.ToBase64String(viz.MelHeatmapBytes),
                audio_url = $"/api/audio/{audioToken}"
            });
        }

        if (method == "POST" && path == "/api/inspect")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string ckptPath = GetStr(doc.RootElement, "path") ?? "";
            if (string.IsNullOrWhiteSpace(ckptPath) || !File.Exists(ckptPath))
                return JsonError("400 Bad Request", "Valid checkpoint file path required.");
            return JsonOk(VocalCheckpointInspector.Inspect(ckptPath));
        }

        if (method == "POST" && path == "/api/curate")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string srcDir = GetStr(doc.RootElement, "source_dir") ?? "";
            string outDir = GetStr(doc.RootElement, "output_dir") ?? "";
            if (string.IsNullOrWhiteSpace(srcDir) || string.IsNullOrWhiteSpace(outDir))
                return JsonError("400 Bad Request", "Both source_dir and output_dir are required.");

            var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
            cfg.MinClipSec = Math.Clamp(GetFloat(doc.RootElement, "min_clip_sec", cfg.MinClipSec), 0.3f, 30f);
            cfg.MaxClipSec = Math.Clamp(GetFloat(doc.RootElement, "max_clip_sec", cfg.MaxClipSec), cfg.MinClipSec + 0.5f, 60f);

            string? transcribeUrl = GetStr(doc.RootElement, "transcribe_url");
            if (!string.IsNullOrWhiteSpace(transcribeUrl) && !IsAllowedLocalEndpointUrl(transcribeUrl.Trim(), out string urlErr))
                return JsonError("400 Bad Request", $"Invalid transcribe_url: {urlErr}");

            // Security: never execute arbitrary client-supplied whisper_cli_path binaries over HTTP
            var opts = new DatasetCurateOptions
            {
                PackTarShard = GetBool(doc.RootElement, "pack_tar", true),
                EnforceMinSnr = GetBool(doc.RootElement, "enforce_min_snr", false),
                MinSnrDb = GetFloat(doc.RootElement, "min_snr_db", 12.0f),
                SilenceThresholdDbfs = GetFloat(doc.RootElement, "silence_threshold_dbfs", -38.0f),
                DefaultSpeaker = GetStr(doc.RootElement, "default_speaker"),
                TranscribeEndpointUrl = string.IsNullOrWhiteSpace(transcribeUrl) ? null : transcribeUrl.Trim(),
                TranscribeApiKey = GetStr(doc.RootElement, "transcribe_api_key")
            };

            VocalForgeJob job = StartBackgroundJob("curate", j =>
            {
                var rep = VoiceDatasetFoundry.BuildDataset(srcDir, outDir, cfg, opts.PackTarShard, opts, j.AppendLog, j.Cts.Token);
                return rep;
            });

            return JsonOk(new { ok = true, job_id = job.Id, job = job.ToSnapshot() });
        }

        if (method == "POST" && path == "/api/demo-train")
        {
            using var doc = ParseJsonBody(bodyBytes);
            int steps = Math.Clamp(GetInt(doc.RootElement, "steps", 90), 20, 2000);
            int hiddenDim = Math.Clamp(GetInt(doc.RootElement, "hidden_dim", 96), 32, 256);
            string runRoot = Path.Combine(WorkspaceDir, "demo_voice_run");

            VocalForgeJob job = StartBackgroundJob("demo-train", j =>
            {
                string rawDir = Path.Combine(runRoot, "raw");
                string curDir = Path.Combine(runRoot, "curated_24k");
                string outDir = Path.Combine(runRoot, "model");

                j.AppendLog("Generating synthetic 2-speaker formant corpus (ash & daniel)...");
                var (_, clipCount, speakers) = VocalDspProfiler.GenerateSyntheticDemoCorpus(rawDir);
                j.AppendLog($"Generated {clipCount} 24 kHz WAV+TXT clips for speakers: {string.Join(", ", speakers)}.");

                var cfg = VocalBlueprint.CreatePreset(VocalModelArchitecture.HavenVoice);
                cfg.MinClipSec = 0.8f;
                var curateOpts = new DatasetCurateOptions { PackTarShard = true, EnforceMinSnr = false, SilenceThresholdDbfs = -40f };
                var rep = VoiceDatasetFoundry.BuildDataset(rawDir, curDir, cfg, true, curateOpts, j.AppendLog, j.Cts.Token);
                j.AppendLog($"Curated {rep.SegmentsExported} segments -> {rep.ManifestJsonlPath}");

                var samples = LoadTrainingSamplesFromManifest(curDir, rep.ManifestJsonlPath, j.Cts.Token);
                var trainer = new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 24, hiddenDim: hiddenDim, melBins: 80);
                var summary = trainer.TrainOnSamples(samples, outDir, steps, 3e-3f, m =>
                {
                    j.RecordMetrics(m);
                    if (m.Step == 1 || m.Step % 10 == 0 || m.Step == m.TotalSteps)
                        j.AppendLog($"Step {m.Step}/{m.TotalSteps} | FlowLoss={m.FlowLoss:F4} | LR={m.LearningRate:F5} | {m.StepTimeMs:F1}ms");
                }, j.Cts.Token);

                DefaultCheckpointPath = summary.CheckpointPath;
                if (summary.PreviewWavPath != null && File.Exists(summary.PreviewWavPath))
                {
                    string tok = StoreAudioBytes(File.ReadAllBytes(summary.PreviewWavPath));
                    j.SetPreviewAudioUrl($"/api/audio/{tok}");
                }
                j.AppendLog($"Demo VFMEL003 voice trained! BestLoss={summary.BestLoss:F4} -> {summary.CheckpointPath}");
                return new { raw_dir = rawDir, curated_dir = curDir, summary };
            });

            return JsonOk(new { ok = true, job_id = job.Id, job = job.ToSnapshot() });
        }

        if (method == "POST" && path == "/api/mic/save")
        {
            if (bodyBytes.Length < 44)
                return JsonError("400 Bad Request", "Raw binary .wav recording payload required.");

            string rawSpk = headers.TryGetValue("X-Speaker", out var sHdr) ? Uri.UnescapeDataString(sHdr) : "default";
            string speaker = SanitizeFolderToken(rawSpk, "default");
            string transcript = headers.TryGetValue("X-Transcript", out var tHdr) ? Uri.UnescapeDataString(tHdr).Trim() : "";
            string baseDir = headers.TryGetValue("X-Dataset-Dir", out var dHdr) && !string.IsNullOrWhiteSpace(dHdr)
                ? Path.GetFullPath(Uri.UnescapeDataString(dHdr).Trim())
                : Path.Combine(WorkspaceDir, "recordings");

            string spkDir = Path.Combine(baseDir, speaker);
            Directory.CreateDirectory(spkDir);

            WavAudioData wav = NativeWavCodec.DecodeWav(bodyBytes);
            float[] mono24 = wav.SampleRate == 24000 ? wav.MonoSamples : NativeWavCodec.ResampleSinc(wav.MonoSamples, wav.SampleRate, 24000);
            float[] mastered = VocalDspProfiler.ApplyBroadcastMastering(mono24, 24000, 70f, -19.0f);
            byte[] cleanWavBytes = NativeWavCodec.EncodeWavPcm16(mastered, 24000);

            string stem = $"{speaker}_{DateTime.UtcNow:yyyyMMdd_HHmmss_fff}";
            string wavPath = Path.Combine(spkDir, stem + ".wav");
            File.WriteAllBytes(wavPath, cleanWavBytes);
            if (!string.IsNullOrWhiteSpace(transcript))
                File.WriteAllText(Path.Combine(spkDir, stem + ".txt"), transcript, Encoding.UTF8);

            VocalAuditVisualization viz = VocalDspProfiler.AnalyzeWithVisualization(NativeWavCodec.DecodeWav(cleanWavBytes), wavPath);
            string token = StoreAudioBytes(cleanWavBytes);
            return JsonOk(new
            {
                ok = true,
                saved_wav = wavPath,
                dataset_root = baseDir,
                speaker,
                transcript,
                audio_url = $"/api/audio/{token}",
                profile = viz.Profile,
                waveform_min = viz.WaveformMin,
                waveform_max = viz.WaveformMax,
                f0_contour_hz = viz.F0ContourHz,
                mel_rows = viz.MelHeatmapRows,
                mel_cols = viz.MelHeatmapCols,
                mel_heatmap_base64 = Convert.ToBase64String(viz.MelHeatmapBytes)
            });
        }

        if (method == "POST" && path == "/api/convert")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string srcPath = GetStr(doc.RootElement, "source_path") ?? "";
            if (string.IsNullOrWhiteSpace(srcPath) || !File.Exists(srcPath) || !NativeWavCodec.IsSupportedAudioExtension(srcPath))
                return JsonError("400 Bad Request", "Valid existing audio source_path (.wav, .m4a, .mp3, .flac, .ogg) required.");

            string? refPath = GetStr(doc.RootElement, "reference_path");
            if (!string.IsNullOrWhiteSpace(refPath) && !NativeWavCodec.IsSupportedAudioExtension(refPath))
                return JsonError("400 Bad Request", "reference_path must be a supported audio extension.");
            WavAudioData srcWav = NativeWavCodec.ReadAudioFile(srcPath);
            WavAudioData? refWav = !string.IsNullOrWhiteSpace(refPath) && File.Exists(refPath) ? NativeWavCodec.ReadAudioFile(refPath) : null;

            var opts = new VoiceConversionOptions
            {
                PitchShiftSemitones = Math.Clamp(GetFloat(doc.RootElement, "pitch_semitones", 0f), -12f, 12f),
                FormantShiftSemitones = Math.Clamp(GetFloat(doc.RootElement, "formant_semitones", 0f), -6f, 6f),
                VibratoDepthSemitones = Math.Clamp(GetFloat(doc.RootElement, "vibrato_depth", 0f), 0f, 1.5f),
                VibratoRateHz = Math.Clamp(GetFloat(doc.RootElement, "vibrato_rate_hz", 5.5f), 2f, 10f),
                TimbreBlend = Math.Clamp(GetFloat(doc.RootElement, "timbre_blend", 0.55f), 0f, 1f),
                ApplyMastering = GetBool(doc.RootElement, "mastering", true),
                Vocoder = (GetStr(doc.RootElement, "vocoder") ?? "").Equals("FastGriffinLim", StringComparison.OrdinalIgnoreCase)
                    ? VocoderMode.FastGriffinLim
                    : VocoderMode.HarmonicPlusNoise
            };

            return BuildConvertResponse(srcWav, opts, refWav);
        }

        if (method == "POST" && path == "/api/convert/upload")
        {
            if (bodyBytes.Length < 44)
                return JsonError("400 Bad Request", "Upload raw binary .wav bytes (minimum 44 bytes).");

            string filename = headers.TryGetValue("X-File-Name", out var fn) && !string.IsNullOrWhiteSpace(fn) ? Path.GetFileName(Uri.UnescapeDataString(fn)) : "source.wav";
            WavAudioData srcWav = NativeWavCodec.DecodeAudioBytes(bodyBytes, filename);
            float pitch = headers.TryGetValue("X-Pitch", out var ph) && float.TryParse(ph, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float pv) ? Math.Clamp(pv, -12f, 12f) : 0f;
            float formant = headers.TryGetValue("X-Formant", out var fh) && float.TryParse(fh, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float fv) ? Math.Clamp(fv, -6f, 6f) : 0f;
            float vib = headers.TryGetValue("X-Vibrato", out var vh) && float.TryParse(vh, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float vv) ? Math.Clamp(vv, 0f, 1.5f) : 0f;
            float blend = headers.TryGetValue("X-Timbre-Blend", out var bh) && float.TryParse(bh, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float bv) ? Math.Clamp(bv, 0f, 1f) : 0.55f;
            string? refPath = headers.TryGetValue("X-Ref-Path", out var rh) && !string.IsNullOrWhiteSpace(rh) ? Uri.UnescapeDataString(rh).Trim() : null;
            WavAudioData? refWav = !string.IsNullOrWhiteSpace(refPath) && File.Exists(refPath) ? NativeWavCodec.ReadAudioFile(refPath) : null;

            var opts = new VoiceConversionOptions
            {
                PitchShiftSemitones = pitch,
                FormantShiftSemitones = formant,
                VibratoDepthSemitones = vib,
                TimbreBlend = blend,
                ApplyMastering = true
            };
            return BuildConvertResponse(srcWav, opts, refWav);
        }

        if (method == "POST" && path == "/api/train")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string dataDir = GetStr(doc.RootElement, "dataset_dir") ?? "";
            string outDir = GetStr(doc.RootElement, "output_dir") ?? "";
            int steps = Math.Clamp(GetInt(doc.RootElement, "steps", 80), 1, 20000);
            float lr = Math.Clamp(GetFloat(doc.RootElement, "learning_rate", 3e-3f), 1e-6f, 0.1f);
            int hiddenDim = Math.Clamp(GetInt(doc.RootElement, "hidden_dim", 128), 32, 512);
            string? resumeCkpt = GetStr(doc.RootElement, "resume_checkpoint");

            if (string.IsNullOrWhiteSpace(dataDir) || string.IsNullOrWhiteSpace(outDir))
                return JsonError("400 Bad Request", "Both dataset_dir and output_dir are required.");

            VocalForgeJob job = StartBackgroundJob("train", j =>
            {
                string manifestPath = Path.Combine(dataDir, "manifest.jsonl");
                if (!File.Exists(manifestPath))
                    throw new FileNotFoundException("manifest.jsonl not found; curate dataset first.", manifestPath);

                j.AppendLog($"Loading dataset from {manifestPath}...");
                var samples = LoadTrainingSamplesFromManifest(dataDir, manifestPath, j.Cts.Token);
                j.AppendLog($"Loaded {samples.Count} utterance(s). Initializing NativeVocalTrainer (hidden={hiddenDim})...");

                NativeVocalTrainer trainer = !string.IsNullOrWhiteSpace(resumeCkpt) && File.Exists(resumeCkpt)
                    ? NativeVocalTrainer.LoadCheckpoint(resumeCkpt)
                    : new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 24, hiddenDim: hiddenDim, melBins: 80);

                var summary = trainer.TrainOnSamples(samples, outDir, steps, lr, m =>
                {
                    j.RecordMetrics(m);
                    if (m.Step == 1 || m.Step % 10 == 0 || m.Step == m.TotalSteps)
                        j.AppendLog($"Step {m.Step}/{m.TotalSteps} | FlowLoss={m.FlowLoss:F4} | LR={m.LearningRate:F5} | {m.StepTimeMs:F1}ms");
                }, j.Cts.Token);

                DefaultCheckpointPath = summary.CheckpointPath;
                if (summary.PreviewWavPath != null && File.Exists(summary.PreviewWavPath))
                {
                    string tok = StoreAudioBytes(File.ReadAllBytes(summary.PreviewWavPath));
                    j.SetPreviewAudioUrl($"/api/audio/{tok}");
                }
                j.AppendLog($"Training complete! BestLoss={summary.BestLoss:F4} -> {summary.CheckpointPath}");
                return summary;
            });

            return JsonOk(new { ok = true, job_id = job.Id, job = job.ToSnapshot() });
        }

        if (method == "POST" && path == "/api/synth")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string text = GetStr(doc.RootElement, "text") ?? "";
            if (string.IsNullOrWhiteSpace(text))
                return JsonError("400 Bad Request", "Text is required for synthesis.");

            string? ckpt = GetStr(doc.RootElement, "checkpoint");
            var opts = ParseSynthOptions(doc.RootElement);
            var model = ResolveModelForSynthesis(ckpt);
            var (audio, mel, f0, phonemes) = model.SynthesizeAudio(text, opts);
            byte[] wavBytes = NativeWavCodec.EncodeWavPcm16(audio, 24000);
            string token = StoreAudioBytes(wavBytes);
            var (rows, cols, heat) = VocalDspProfiler.ComputeMelHeatmap(mel, 140, 40);

            return JsonOk(new
            {
                ok = true,
                audio_url = $"/api/audio/{token}",
                duration_seconds = Math.Round(audio.Length / 24000.0, 2),
                sample_rate = 24000,
                phonemes,
                speaker = opts.SpeakerId,
                vocoder = opts.Vocoder.ToString(),
                mel_rows = rows,
                mel_cols = cols,
                mel_heatmap_base64 = Convert.ToBase64String(heat),
                f0_contour_hz = f0
            });
        }

        if (method == "POST" && path == "/v1/audio/speech")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string input = GetStr(doc.RootElement, "input") ?? GetStr(doc.RootElement, "text") ?? "";
            if (string.IsNullOrWhiteSpace(input))
                return JsonError("400 Bad Request", "Field 'input' is required.");

            string? modelId = GetStr(doc.RootElement, "model");
            string voice = GetStr(doc.RootElement, "voice") ?? "default";
            var opts = ParseSynthOptions(doc.RootElement);
            opts.SpeakerId = voice;

            var model = ResolveModelForSynthesis(modelId);
            var (audio, _, _, _) = model.SynthesizeAudio(input, opts);
            string fmt = (GetStr(doc.RootElement, "response_format") ?? "wav").Trim().ToLowerInvariant();
            if (fmt == "pcm")
            {
                byte[] pcmBytes = new byte[audio.Length * 2];
                for (int i = 0; i < audio.Length; i++)
                {
                    short s = (short)Math.Clamp((int)MathF.Round(audio[i] * 32767f), short.MinValue, short.MaxValue);
                    pcmBytes[i * 2] = (byte)(s & 0xFF);
                    pcmBytes[i * 2 + 1] = (byte)((s >> 8) & 0xFF);
                }
                return ("200 OK", "audio/pcm", pcmBytes);
            }
            byte[] wavBytes = NativeWavCodec.EncodeWavPcm16(audio, 24000);
            return ("200 OK", "audio/wav", wavBytes);
        }

        if (method == "POST" && path == "/api/emit-kernel")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string archStr = GetStr(doc.RootElement, "architecture") ?? "HavenVoice";
            string dataDir = GetStr(doc.RootElement, "dataset_dir") ?? Path.Combine(WorkspaceDir, "dataset");
            string outDir = GetStr(doc.RootElement, "output_dir") ?? Path.Combine(WorkspaceDir, "kernel_out");
            var arch = Enum.TryParse<VocalModelArchitecture>(archStr, true, out var parsed) ? parsed : VocalModelArchitecture.HavenVoice;
            var cfg = VocalBlueprint.CreatePreset(arch);
            string kernelPath = VocalBlueprint.EmitTrainingKernel(cfg, dataDir, outDir);
            return JsonOk(new { ok = true, architecture = arch.ToString(), path = kernelPath });
        }

        if (method == "POST" && path == "/api/project/init")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string projDir = GetStr(doc.RootElement, "project_dir") ?? "";
            if (string.IsNullOrWhiteSpace(projDir))
                return JsonError("400 Bad Request", "project_dir is required.");
            string? name = GetStr(doc.RootElement, "name");
            string archStr = GetStr(doc.RootElement, "architecture") ?? "HavenVoice";
            var arch = Enum.TryParse<VocalModelArchitecture>(archStr, true, out var parsed) ? parsed : VocalModelArchitecture.HavenVoice;
            var res = VocalBlueprint.InitProject(projDir, name, arch);
            return JsonOk(new { ok = true, project = res });
        }

        if (method == "POST" && path == "/api/package")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string inPath = GetStr(doc.RootElement, "input_checkpoint") ?? "";
            string outSt = GetStr(doc.RootElement, "output_safetensors") ?? "";
            if (string.IsNullOrWhiteSpace(inPath) || !File.Exists(inPath))
                return JsonError("400 Bad Request", "Valid existing input_checkpoint (.vfckpt or .safetensors) required.");
            if (string.IsNullOrWhiteSpace(outSt))
                outSt = Path.Combine(Path.GetDirectoryName(inPath) ?? WorkspaceDir, Path.GetFileNameWithoutExtension(inPath) + "_bundle.safetensors");

            string quantStr = GetStr(doc.RootElement, "gguf_quant") ?? "Q8_0";
            var quant = Enum.TryParse<GgufQuantType>(quantStr, true, out var qParsed) ? qParsed : GgufQuantType.Q8_0;
            var opts = new VoicePackageOptions
            {
                InputCheckpointPath = inPath,
                OutputSafeTensorsPath = outSt,
                ModelName = GetStr(doc.RootElement, "model_name"),
                ProjectConfigPath = GetStr(doc.RootElement, "project_config"),
                VocoderCheckpointPath = GetStr(doc.RootElement, "vocoder_checkpoint"),
                TargetPrecision = GetStr(doc.RootElement, "precision") ?? "BF16",
                OutputGgufPath = GetStr(doc.RootElement, "output_gguf"),
                GgufQuant = quant
            };
            var summary = VoiceModelPackager.PackageModel(opts);
            return JsonOk(new { ok = true, summary });
        }

        if (method == "POST" && path == "/api/export-gguf")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string inSt = GetStr(doc.RootElement, "input_safetensors") ?? "";
            string outGguf = GetStr(doc.RootElement, "output_gguf") ?? "";
            if (string.IsNullOrWhiteSpace(inSt) || !File.Exists(inSt))
                return JsonError("400 Bad Request", "Valid existing input_safetensors required.");
            if (string.IsNullOrWhiteSpace(outGguf))
                outGguf = Path.ChangeExtension(inSt, ".gguf");

            string quantStr = GetStr(doc.RootElement, "quant") ?? "Q8_0";
            var quant = Enum.TryParse<GgufQuantType>(quantStr, true, out var qParsed) ? qParsed : GgufQuantType.Q8_0;
            var res = VoiceModelPackager.ExportGguf(inSt, outGguf, GetStr(doc.RootElement, "model_name"), quant);
            return JsonOk(new { ok = true, gguf_path = res.GgufPath, bytes = res.GgufBytes, tensors = res.ExportedTensors, quantized = res.QuantizedTensors, quant = quant.ToString() });
        }

        if (method == "POST" && path == "/api/verify")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string targetPath = GetStr(doc.RootElement, "path") ?? "";
            if (string.IsNullOrWhiteSpace(targetPath) || !File.Exists(targetPath))
                return JsonError("400 Bad Request", "Valid existing model file path (.vfckpt, .safetensors, .gguf) is required.");
            var report = VocalCheckpointInspector.VerifyBundle(targetPath);
            return JsonOk(new { ok = report.Passed, report });
        }

        if (method == "POST" && path == "/api/dataset/manifest")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string dir = GetStr(doc.RootElement, "dataset_dir") ?? "";
            if (string.IsNullOrWhiteSpace(dir))
                return JsonError("400 Bad Request", "dataset_dir is required.");
            string filter = (GetStr(doc.RootElement, "filter") ?? "all").Trim().ToLowerInvariant();
            int offset = Math.Max(0, GetInt(doc.RootElement, "offset", 0));
            int limit = Math.Clamp(GetInt(doc.RootElement, "limit", 40), 1, 200);

            List<DatasetManifestEntry> all;
            try { all = VoiceDatasetFoundry.LoadManifestEntries(dir); }
            catch (FileNotFoundException) { return JsonError("404 Not Found", "manifest.jsonl not found in dataset_dir."); }
            int needsReview = all.Count(e => string.Equals(e.TranscriptSource, "needs_review", StringComparison.OrdinalIgnoreCase));
            int verified = all.Count - needsReview;
            double totalMinutes = all.Sum(e => e.DurationSeconds) / 60.0;
            var speakers = all.Select(e => e.SpeakerId).Where(s => !string.IsNullOrWhiteSpace(s)).Distinct(StringComparer.OrdinalIgnoreCase).OrderBy(s => s, StringComparer.OrdinalIgnoreCase).ToArray();

            IEnumerable<DatasetManifestEntry> filtered = filter switch
            {
                "needs_review" => all.Where(e => string.Equals(e.TranscriptSource, "needs_review", StringComparison.OrdinalIgnoreCase)),
                "verified" => all.Where(e => !string.Equals(e.TranscriptSource, "needs_review", StringComparison.OrdinalIgnoreCase)),
                _ => all
            };
            var filteredList = filtered.ToList();
            var page = filteredList.Skip(offset).Take(limit).ToList();

            return JsonOk(new
            {
                ok = true,
                dataset_dir = Path.GetFullPath(dir),
                total = all.Count,
                filtered_total = filteredList.Count,
                verified,
                needs_review = needsReview,
                total_minutes = Math.Round(totalMinutes, 2),
                speakers,
                offset,
                limit,
                entries = page
            });
        }

        if (method == "GET" && path == "/api/dataset/clip")
        {
            string rawQuery = headers.TryGetValue("X-Internal-Query", out var rq) ? rq : "";
            var qParams = ParseQueryParams(rawQuery);
            qParams.TryGetValue("dir", out string? dir);
            qParams.TryGetValue("id", out string? uttId);
            if (string.IsNullOrWhiteSpace(dir) || string.IsNullOrWhiteSpace(uttId))
                return JsonError("400 Bad Request", "Query parameters 'dir' and 'id' are required.");

            string? clipPath;
            try { clipPath = VoiceDatasetFoundry.ResolveSafeClipPath(dir, uttId); }
            catch (FileNotFoundException) { return JsonError("404 Not Found", "Dataset manifest not found."); }
            if (clipPath == null)
                return JsonError("404 Not Found", "Dataset clip not found.");
            return ("200 OK", "audio/wav", File.ReadAllBytes(clipPath));
        }

        if (method == "POST" && path == "/api/dataset/entry/update")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string dir = GetStr(doc.RootElement, "dataset_dir") ?? "";
            string uttId = GetStr(doc.RootElement, "utterance_id") ?? "";
            string transcript = GetStr(doc.RootElement, "transcript") ?? "";
            string? speaker = GetStr(doc.RootElement, "speaker_id");
            if (string.IsNullOrWhiteSpace(dir) || string.IsNullOrWhiteSpace(uttId))
                return JsonError("400 Bad Request", "dataset_dir and utterance_id are required.");

            try
            {
                var updated = VoiceDatasetFoundry.UpdateManifestEntry(dir, uttId, transcript, speaker);
                return JsonOk(new { ok = true, entry = updated });
            }
            catch (Exception ex) when (ex is FileNotFoundException or KeyNotFoundException)
            {
                return JsonError("404 Not Found", ex.Message);
            }
        }

        if (method == "POST" && path == "/api/dataset/entry/delete")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string dir = GetStr(doc.RootElement, "dataset_dir") ?? "";
            string uttId = GetStr(doc.RootElement, "utterance_id") ?? "";
            if (string.IsNullOrWhiteSpace(dir) || string.IsNullOrWhiteSpace(uttId))
                return JsonError("400 Bad Request", "dataset_dir and utterance_id are required.");

            bool removed = VoiceDatasetFoundry.DeleteManifestEntry(dir, uttId, deleteAudioFile: true);
            return removed ? JsonOk(new { ok = true, utterance_id = uttId }) : JsonError("404 Not Found", "Utterance not found.");
        }

        if (method == "POST" && path == "/api/dataset/repack")
        {
            using var doc = ParseJsonBody(bodyBytes);
            string dir = GetStr(doc.RootElement, "dataset_dir") ?? "";
            if (string.IsNullOrWhiteSpace(dir))
                return JsonError("400 Bad Request", "dataset_dir is required.");

            var rep = VoiceDatasetFoundry.RepackDatasetTar(dir);
            return JsonOk(new { ok = true, report = rep });
        }

        return JsonError("404 Not Found", "Endpoint not found.");
    }

    private static Dictionary<string, string> ParseQueryParams(string query)
    {
        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrWhiteSpace(query)) return map;
        foreach (string pair in query.Split('&', StringSplitOptions.RemoveEmptyEntries))
        {
            int eq = pair.IndexOf('=');
            if (eq <= 0) continue;
            string k = Uri.UnescapeDataString(pair[..eq].Replace('+', ' '));
            string v = Uri.UnescapeDataString(pair[(eq + 1)..].Replace('+', ' '));
            map[k] = v;
        }
        return map;
    }

    private VocalSynthOptions ParseSynthOptions(JsonElement root)
    {
        string vocStr = GetStr(root, "vocoder") ?? "NeuralKokoro";
        var voc = vocStr.ToLowerInvariant() switch
        {
            "fastgriffinlim" or "griffin_lim" or "gl" => VocoderMode.FastGriffinLim,
            "harmonicplusnoise" or "hnm" => VocoderMode.HarmonicPlusNoise,
            "articulatoryhybrid" or "klatt" or "formant" => VocoderMode.ArticulatoryHybrid,
            _ => NeuralKokoroEngine.IsInstalled ? VocoderMode.NeuralKokoro : VocoderMode.ArticulatoryHybrid
        };

        return new VocalSynthOptions
        {
            SpeakerId = GetStr(root, "speaker") ?? GetStr(root, "voice") ?? "default",
            Frames = GetInt(root, "frames", 0),
            Speed = Math.Clamp(GetFloat(root, "speed", 1.0f), 0.4f, 2.5f),
            PitchShiftSemitones = Math.Clamp(GetFloat(root, "pitch_semitones", 0.0f), -12f, 12f),
            FormantShiftSemitones = Math.Clamp(GetFloat(root, "formant_semitones", 0.0f), -6f, 6f),
            VibratoDepthSemitones = Math.Clamp(GetFloat(root, "vibrato_depth", 0.14f), 0f, 1.5f),
            VibratoRateHz = Math.Clamp(GetFloat(root, "vibrato_rate_hz", 5.5f), 2f, 10f),
            TargetF0Hz = Math.Clamp(GetFloat(root, "target_f0_hz", 0.0f), 0f, 700f),
            CfgScale = Math.Clamp(GetFloat(root, "cfg_scale", 1.6f), 1.0f, 4.0f),
            UseHeunOde = GetBool(root, "use_heun", true),
            ApplyMastering = GetBool(root, "mastering", true),
            MelodyScore = GetStr(root, "melody"),
            ReferenceWavPath = GetStr(root, "reference_wav"),
            ReferenceTimbreBlend = Math.Clamp(GetFloat(root, "reference_blend", 0.55f), 0f, 1f),
            OdeSteps = Math.Clamp(GetInt(root, "ode_steps", 14), 2, 48),
            GriffinLimIterations = Math.Clamp(GetInt(root, "griffin_lim_iterations", 24), 4, 64),
            Vocoder = voc,
            Seed = GetInt(root, "seed", 777)
        };
    }

    private (string Status, string ContentType, byte[] Body) BuildConvertResponse(
        WavAudioData srcWav,
        VoiceConversionOptions opts,
        WavAudioData? refWav)
    {
        VoiceConversionResult res = VocalDspProfiler.ConvertVoice(srcWav, opts, refWav);
        byte[] wavBytes = NativeWavCodec.EncodeWavPcm16(res.Audio, 24000);
        string token = StoreAudioBytes(wavBytes);
        var (rows, cols, heat) = VocalDspProfiler.ComputeMelHeatmap(res.LogMel, 160, 40);
        var (wfMin, wfMax) = VocalDspProfiler.ComputeWaveformPeaks(res.Audio, 200);
        return JsonOk(new
        {
            ok = true,
            audio_url = $"/api/audio/{token}",
            duration_seconds = Math.Round(res.DurationSeconds, 2),
            source_median_f0_hz = Math.Round(res.SourceMedianF0Hz, 1),
            output_median_f0_hz = Math.Round(res.OutputMedianF0Hz, 1),
            pitch_semitones = opts.PitchShiftSemitones,
            formant_semitones = opts.FormantShiftSemitones,
            waveform_min = wfMin,
            waveform_max = wfMax,
            mel_rows = rows,
            mel_cols = cols,
            mel_heatmap_base64 = Convert.ToBase64String(heat),
            f0_contour_hz = res.F0ContourHz
        });
    }

    private static string SanitizeFolderToken(string raw, string fallback)
    {
        if (string.IsNullOrWhiteSpace(raw)) return fallback;
        var sb = new StringBuilder(raw.Length);
        foreach (char c in raw.Trim())
        {
            if (char.IsLetterOrDigit(c) || c == '_' || c == '-')
                sb.Append(c);
        }
        return sb.Length > 0 ? sb.ToString() : fallback;
    }

    public static HavenProbeResult ProbeHavenServer(string baseUrl)
    {
        string trimmed = string.IsNullOrWhiteSpace(baseUrl) ? "http://127.0.0.1:18799" : baseUrl.Trim().TrimEnd('/');
        if (!IsAllowedLocalEndpointUrl(trimmed, out string urlErr))
            return new HavenProbeResult(trimmed, false, 0, 0, $"Blocked URL: {urlErr}");

        string[] candidates = trimmed.EndsWith("/health", StringComparison.OrdinalIgnoreCase)
            ? [trimmed]
            : [trimmed + "/health", trimmed + "/api/health"];

        HavenProbeResult? lastResult = null;
        foreach (string probeUrl in candidates)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            try
            {
                using var resp = ProbeHttp.GetAsync(probeUrl).GetAwaiter().GetResult();
                sw.Stop();
                string ct = resp.Content.Headers.ContentType?.MediaType ?? "";
                string body = resp.Content.ReadAsStringAsync().GetAwaiter().GetResult();
                string snippet = body.Length > 320 ? body[..320] + "..." : body;
                bool looksJson = ct.Contains("json", StringComparison.OrdinalIgnoreCase) || body.TrimStart().StartsWith('{');
                lastResult = new HavenProbeResult(
                    probeUrl,
                    resp.IsSuccessStatusCode,
                    (int)resp.StatusCode,
                    Math.Round(sw.Elapsed.TotalMilliseconds, 1),
                    resp.IsSuccessStatusCode ? $"Haven online ({(int)resp.StatusCode}): {snippet}" : $"HTTP {(int)resp.StatusCode}: {snippet}");

                if (resp.IsSuccessStatusCode && looksJson)
                    return lastResult;
            }
            catch (Exception ex)
            {
                sw.Stop();
                lastResult = new HavenProbeResult(probeUrl, false, 0, Math.Round(sw.Elapsed.TotalMilliseconds, 1), ex.Message);
            }
        }

        return lastResult ?? new HavenProbeResult(trimmed, false, 0, 0, "Unreachable.");
    }

    private NativeVocalTrainer ResolveModelForSynthesis(string? checkpointOrModelId)
    {
        string? targetPath = null;
        if (!string.IsNullOrWhiteSpace(checkpointOrModelId))
        {
            if (File.Exists(checkpointOrModelId))
            {
                targetPath = Path.GetFullPath(checkpointOrModelId);
            }
            else if (!checkpointOrModelId.Equals("vocal-forge-default", StringComparison.OrdinalIgnoreCase))
            {
                var found = VocalCheckpointInspector.DiscoverCheckpoints(WorkspaceDir, 32)
                    .FirstOrDefault(c =>
                        c.FilePath.EndsWith(".vfckpt", StringComparison.OrdinalIgnoreCase) &&
                        Path.GetFileNameWithoutExtension(c.FilePath).Equals(checkpointOrModelId, StringComparison.OrdinalIgnoreCase));
                targetPath = found?.FilePath;
            }
        }

        if (targetPath == null && !string.IsNullOrWhiteSpace(DefaultCheckpointPath) && File.Exists(DefaultCheckpointPath))
            targetPath = Path.GetFullPath(DefaultCheckpointPath);

        if (targetPath == null)
        {
            var first = VocalCheckpointInspector.DiscoverCheckpoints(WorkspaceDir, 16)
                .FirstOrDefault(c => c.FilePath.EndsWith(".vfckpt", StringComparison.OrdinalIgnoreCase));
            targetPath = first?.FilePath;
        }

        if (targetPath != null && targetPath.EndsWith(".vfckpt", StringComparison.OrdinalIgnoreCase) && File.Exists(targetPath))
        {
            DateTime mtime = File.GetLastWriteTimeUtc(targetPath);
            if (_modelCache.TryGetValue(targetPath, out var cached) && cached.LastWriteUtc == mtime)
                return cached.Model;

            var loaded = NativeVocalTrainer.LoadCheckpoint(targetPath);
            _modelCache[targetPath] = (mtime, loaded);
            return loaded;
        }

        // Fallback untrained baseline model so smoke tests / fresh installs respond cleanly
        return new NativeVocalTrainer(CleanRoomG2p.Inventory.Length, condDim: 24, hiddenDim: 64, melBins: 80, seed: 2026);
    }

    public static List<VocalTrainSample> LoadTrainingSamplesFromManifest(string dataDir, string manifestPath, CancellationToken ct = default)
    {
        var samples = new List<VocalTrainSample>();
        foreach (string line in File.ReadLines(manifestPath))
        {
            ct.ThrowIfCancellationRequested();
            if (string.IsNullOrWhiteSpace(line)) continue;
            var entry = JsonSerializer.Deserialize<DatasetManifestEntry>(line);
            if (entry == null) continue;
            string wavPath = Path.Combine(dataDir, entry.AudioRelativePath.Replace('/', Path.DirectorySeparatorChar));
            if (!File.Exists(wavPath)) continue;

            WavAudioData wav = NativeWavCodec.ReadWav(wavPath);
            float[] mono = wav.SampleRate == 24000 ? wav.MonoSamples : NativeWavCodec.ResampleSinc(wav.MonoSamples, wav.SampleRate, 24000);
            float[][] mel = VocalDspProfiler.ComputeLogMelSpectrogram(mono, 24000);
            var (f0, _, energy) = VocalDspProfiler.ExtractFramePitchAndEnergy(mono, 24000, 256, mel.Length);
            samples.Add(new VocalTrainSample(entry.TokenIds, mel, entry.SpeakerId, f0, energy));
        }
        return samples;
    }

    private VocalForgeJob StartBackgroundJob(string kind, Func<VocalForgeJob, object?> work)
    {
        var job = new VocalForgeJob
        {
            Id = $"{kind}_{Guid.NewGuid():N}",
            Kind = kind
        };
        _jobs[job.Id] = job;
        job.AppendLog($"Job '{job.Id}' ({kind}) started.");

        _ = Task.Run(() =>
        {
            try
            {
                object? res = work(job);
                job.MarkCompleted(res);
            }
            catch (OperationCanceledException)
            {
                job.AppendLog("Job cancelled.");
                job.MarkCancelled();
            }
            catch (Exception ex)
            {
                job.AppendLog($"ERROR: {ex.Message}");
                job.MarkFailed(ex.Message);
            }
        });

        return job;
    }

    private string StoreAudioBytes(byte[] wavBytes)
    {
        string token = Guid.NewGuid().ToString("N")[..16];
        _audioCache[token] = wavBytes;
        _audioCacheOrder.Enqueue(token);
        while (_audioCacheOrder.Count > MaxCachedAudioClips && _audioCacheOrder.TryDequeue(out string? oldest))
            _audioCache.TryRemove(oldest, out _);
        return token;
    }

    private static JsonDocument ParseJsonBody(byte[] bodyBytes)
    {
        if (bodyBytes.Length == 0) return JsonDocument.Parse("{}");
        return JsonDocument.Parse(bodyBytes);
    }

    private static string? GetStr(JsonElement root, string key) =>
        root.ValueKind == JsonValueKind.Object && root.TryGetProperty(key, out var el) && el.ValueKind == JsonValueKind.String
            ? el.GetString()
            : null;

    private static int GetInt(JsonElement root, string key, int fallback) =>
        root.ValueKind == JsonValueKind.Object && root.TryGetProperty(key, out var el) && el.ValueKind == JsonValueKind.Number && el.TryGetInt32(out int v)
            ? v
            : fallback;

    private static float GetFloat(JsonElement root, string key, float fallback) =>
        root.ValueKind == JsonValueKind.Object && root.TryGetProperty(key, out var el) && el.ValueKind == JsonValueKind.Number && el.TryGetSingle(out float v)
            ? v
            : fallback;

    private static bool GetBool(JsonElement root, string key, bool fallback) =>
        root.ValueKind == JsonValueKind.Object && root.TryGetProperty(key, out var el) && el.ValueKind is JsonValueKind.True or JsonValueKind.False
            ? el.GetBoolean()
            : fallback;

    private static (string Status, string ContentType, byte[] Body) JsonOk(object payload) =>
        ("200 OK", "application/json; charset=utf-8", Encoding.UTF8.GetBytes(JsonSerializer.Serialize(payload)));

    private static (string Status, string ContentType, byte[] Body) JsonError(string status, string message) =>
        (status, "application/json; charset=utf-8", Encoding.UTF8.GetBytes(JsonSerializer.Serialize(new { error = message })));

    private static Task WriteJsonAsync(NetworkStream stream, string status, object payload, CancellationToken ct, string? corsOrigin = null) =>
        WriteResponseAsync(stream, status, "application/json; charset=utf-8", Encoding.UTF8.GetBytes(JsonSerializer.Serialize(payload)), ct, corsOrigin);

    private static async Task WriteResponseAsync(NetworkStream stream, string status, string contentType, byte[] bodyBytes, CancellationToken ct, string? corsOrigin = null)
    {
        string corsLines = !string.IsNullOrEmpty(corsOrigin)
            ? $"Access-Control-Allow-Origin: {corsOrigin}\r\nVary: Origin\r\n"
            : "Vary: Origin\r\n";
        string respHeaders =
            $"HTTP/1.1 {status}\r\n" +
            $"Content-Type: {contentType}\r\n" +
            $"Content-Length: {bodyBytes.Length}\r\n" +
            corsLines +
            $"Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n" +
            $"Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, X-File-Name, X-Gender, X-Save-As, X-Speaker, X-Transcript, X-Dataset-Dir, X-Pitch, X-Formant, X-Vibrato, X-Timbre-Blend, X-Ref-Path\r\n" +
            $"X-Content-Type-Options: nosniff\r\n" +
            $"X-Frame-Options: DENY\r\n" +
            $"Cache-Control: no-store\r\n" +
            $"Connection: close\r\n\r\n";

        byte[] hdrBytes = Encoding.ASCII.GetBytes(respHeaders);
        await stream.WriteAsync(hdrBytes, ct);
        if (bodyBytes.Length > 0)
            await stream.WriteAsync(bodyBytes, ct);
    }

    private static string LoadEmbeddedStudioHtml()
    {
        Assembly asm = typeof(VocalForgeApiServer).Assembly;
        using Stream? s = asm.GetManifestResourceStream("VocalForge.Core.WebUi.index.html");
        if (s != null)
        {
            using var sr = new StreamReader(s, Encoding.UTF8);
            return sr.ReadToEnd();
        }
        return "<!doctype html><html><body><h1>Vocal Forge Studio</h1><p>Embedded UI resource missing.</p></body></html>";
    }

    public async ValueTask DisposeAsync()
    {
        _cts.Cancel();
        foreach (var job in _jobs.Values)
        {
            try { job.Cts.Cancel(); } catch { }
        }
        try { _listener.Stop(); } catch { }
        if (_acceptLoop != null)
        {
            try { await _acceptLoop; } catch { }
        }
        _cts.Dispose();
    }
}
