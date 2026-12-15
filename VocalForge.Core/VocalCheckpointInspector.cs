// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace VocalForge.Core;

/// <summary>
/// Streaming header-only inspector for Vocal Forge native checkpoints (.vfckpt VFMEL001/VFMEL002)
/// and Hugging Face SafeTensors (.safetensors) files. Zero external dependencies.
/// </summary>
public static class VocalCheckpointInspector
{
    public static VocalCheckpointInfo Inspect(string filePath, bool computeFullHash = true)
    {
        if (!File.Exists(filePath))
            throw new FileNotFoundException("Checkpoint file not found.", filePath);

        var fi = new FileInfo(filePath);
        string sha256 = (computeFullHash && fi.Length <= 128L * 1024L * 1024L)
            ? ComputeSha256Streaming(filePath)
            : ComputeFastHeaderHash(filePath, fi.Length);
        string ext = fi.Extension.ToLowerInvariant();

        if (ext == ".safetensors")
            return InspectSafeTensors(filePath, fi.Length, sha256);
        if (ext == ".gguf")
            return InspectGguf(filePath, fi.Length, sha256);

        return InspectVfCkpt(filePath, fi.Length, sha256);
    }

    private static readonly HashSet<string> SkippedScanDirs = new(StringComparer.OrdinalIgnoreCase)
    {
        ".git", "bin", "obj", "node_modules", "AppData", ".cache", ".gemini",
        ".ollama", ".lmstudio", ".venv", "venv", "dist", "packages", ".vs", "__pycache__"
    };

    public static List<VocalCheckpointInfo> DiscoverCheckpoints(string workspaceDir, int maxResults = 64, int maxDepth = 4)
    {
        var results = new List<VocalCheckpointInfo>();
        if (string.IsNullOrWhiteSpace(workspaceDir) || !Directory.Exists(workspaceDir))
            return results;

        var queue = new Queue<(string Dir, int Depth)>();
        queue.Enqueue((workspaceDir, 0));
        int dirsVisited = 0;
        const int maxDirsVisited = 300;

        while (queue.Count > 0 && results.Count < maxResults && dirsVisited < maxDirsVisited)
        {
            var (dir, depth) = queue.Dequeue();
            dirsVisited++;
            try
            {
                foreach (string f in Directory.EnumerateFiles(dir))
                {
                    if (results.Count >= maxResults) break;
                    string ext = Path.GetExtension(f).ToLowerInvariant();
                    if (ext is ".vfckpt" or ".safetensors" or ".gguf")
                    {
                        try { results.Add(Inspect(f, computeFullHash: false)); }
                        catch { /* skip corrupt or foreign files */ }
                    }
                }
                if (depth < maxDepth)
                {
                    foreach (string sub in Directory.EnumerateDirectories(dir))
                    {
                        string name = Path.GetFileName(sub);
                        if (SkippedScanDirs.Contains(name)) continue;
                        queue.Enqueue((sub, depth + 1));
                    }
                }
            }
            catch { }
        }

        return results.OrderByDescending(c => File.GetLastWriteTimeUtc(c.FilePath)).ToList();
    }

    private static VocalCheckpointInfo InspectVfCkpt(string path, long fileSize, string sha256)
    {
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs, Encoding.UTF8);

        byte[] magicBytes = br.ReadBytes(8);
        if (magicBytes.Length < 8)
            throw new InvalidDataException("Truncated .vfckpt file.");
        string magic = Encoding.ASCII.GetString(magicBytes);
        if (magic != NativeVocalTrainer.MagicHeaderV1 && magic != NativeVocalTrainer.MagicHeaderV2 && magic != NativeVocalTrainer.MagicHeaderV3)
            throw new InvalidDataException($"Unknown checkpoint magic: '{magic}'.");

        int vocab = br.ReadInt32();
        int cond = br.ReadInt32();
        int hid = br.ReadInt32();
        int mel = br.ReadInt32();
        int spkDim = 0;
        int maxSpk = 1;
        var speakers = new List<string>();
        var meta = new Dictionary<string, string>
        {
            ["engine"] = "VocalForge",
            ["magic"] = magic,
            ["sample_rate"] = "24000"
        };

        if (magic == NativeVocalTrainer.MagicHeaderV2 || magic == NativeVocalTrainer.MagicHeaderV3)
        {
            spkDim = br.ReadInt32();
            maxSpk = br.ReadInt32();
            int spkCount = Math.Clamp(br.ReadInt32(), 0, Math.Max(0, maxSpk));
            for (int i = 0; i < spkCount; i++)
            {
                string name = br.ReadString();
                float f0 = br.ReadSingle();
                speakers.Add(name);
                meta[$"speaker_f0.{name}"] = $"{f0:F1} Hz";
            }
        }
        else
        {
            speakers.Add("default");
        }

        int inputDim = magic == NativeVocalTrainer.MagicHeaderV1
            ? mel + cond + 16
            : mel + cond * 3 + spkDim + 6 + 16;

        var tensors = new List<VocalCheckpointTensorInfo>
        {
            new("token_embed.weight", "F32", [vocab, cond], (long)vocab * cond * 4L),
            new("flow_mlp.fc1.weight", "F32", [hid, inputDim], (long)hid * inputDim * 4L),
            new("flow_mlp.fc1.bias", "F32", [hid], hid * 4L),
            new("flow_mlp.fc2.weight", "F32", [mel, hid], (long)mel * hid * 4L),
            new("flow_mlp.fc2.bias", "F32", [mel], mel * 4L)
        };
        if (magic == NativeVocalTrainer.MagicHeaderV2 || magic == NativeVocalTrainer.MagicHeaderV3)
        {
            tensors.Insert(1, new("speaker_embed.weight", "F32", [maxSpk, spkDim], (long)maxSpk * spkDim * 4L));
        }
        if (magic == NativeVocalTrainer.MagicHeaderV3)
        {
            int insertIdx = tensors.FindIndex(t => t.Name == "flow_mlp.fc2.weight");
            tensors.Insert(insertIdx, new("flow_mlp.res.weight", "F32", [hid, hid], (long)hid * hid * 4L));
            tensors.Insert(insertIdx + 1, new("flow_mlp.res.bias", "F32", [hid], hid * 4L));
        }

        long totalParams = tensors.Sum(t => t.ByteLength / 4L);
        return new VocalCheckpointInfo(
            path,
            magic,
            fileSize,
            sha256,
            vocab,
            cond,
            hid,
            mel,
            spkDim,
            totalParams,
            speakers,
            tensors,
            meta);
    }

    private static VocalCheckpointInfo InspectSafeTensors(string path, long fileSize, string sha256)
    {
        using var fs = File.OpenRead(path);
        Span<byte> lenBuf = stackalloc byte[8];
        if (fs.Read(lenBuf) < 8)
            throw new InvalidDataException("Truncated SafeTensors header.");
        ulong headerLen = BinaryPrimitives.ReadUInt64LittleEndian(lenBuf);
        if (headerLen == 0 || headerLen > 32UL * 1024UL * 1024UL || (long)(8 + headerLen) > fileSize)
            throw new InvalidDataException("Invalid SafeTensors header length.");

        byte[] headerBytes = new byte[headerLen];
        fs.ReadExactly(headerBytes);

        var tensors = new List<VocalCheckpointTensorInfo>();
        var meta = new Dictionary<string, string>();
        int vocab = 0, cond = 0, hid = 0, mel = 80, spkDim = 0;
        long totalParams = 0;

        using var doc = JsonDocument.Parse(headerBytes);
        foreach (var prop in doc.RootElement.EnumerateObject())
        {
            if (prop.Name == "__metadata__" && prop.Value.ValueKind == JsonValueKind.Object)
            {
                foreach (var mp in prop.Value.EnumerateObject())
                    meta[mp.Name] = mp.Value.GetString() ?? mp.Value.ToString();
                continue;
            }
            if (prop.Value.ValueKind != JsonValueKind.Object) continue;

            string dtype = prop.Value.TryGetProperty("dtype", out var dt) ? (dt.GetString() ?? "F32") : "F32";
            int[] shape = prop.Value.TryGetProperty("shape", out var sh) && sh.ValueKind == JsonValueKind.Array
                ? sh.EnumerateArray().Select(e => e.GetInt32()).ToArray()
                : [];
            long byteLen = 0;
            long dataOffset = 0;
            if (prop.Value.TryGetProperty("data_offsets", out var off) && off.ValueKind == JsonValueKind.Array && off.GetArrayLength() == 2)
            {
                dataOffset = Math.Max(0L, off[0].GetInt64());
                byteLen = Math.Max(0L, off[1].GetInt64() - dataOffset);
            }

            long elems = 1;
            foreach (int d in shape) elems *= Math.Max(1, d);
            if (shape.Length > 0) totalParams += elems;

            if (prop.Name.EndsWith("token_embed.weight", StringComparison.Ordinal) && shape.Length == 2) { vocab = shape[0]; cond = shape[1]; }
            else if (prop.Name.EndsWith("speaker_embed.weight", StringComparison.Ordinal) && shape.Length == 2) { spkDim = shape[1]; }
            else if (prop.Name.EndsWith("flow_mlp.fc1.bias", StringComparison.Ordinal) && shape.Length == 1) { hid = shape[0]; }
            else if (prop.Name.EndsWith("flow_mlp.fc2.bias", StringComparison.Ordinal) && shape.Length == 1) { mel = shape[0]; }

            tensors.Add(new VocalCheckpointTensorInfo(prop.Name, dtype, shape, byteLen, dataOffset));
        }

        List<string> speakers = meta.TryGetValue("speakers", out var spkCsv) && !string.IsNullOrWhiteSpace(spkCsv)
            ? spkCsv.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList()
            : ["default"];

        return new VocalCheckpointInfo(
            path,
            "SafeTensors",
            fileSize,
            sha256,
            vocab,
            cond,
            hid,
            mel,
            spkDim,
            totalParams,
            speakers,
            tensors,
            meta,
            TensorDataBaseOffset: 8L + (long)headerLen);
    }

    private static VocalCheckpointInfo InspectGguf(string path, long fileSize, string sha256)
    {
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs, Encoding.UTF8);

        uint magic = br.ReadUInt32();
        if (magic != 0x46554747u)
            throw new InvalidDataException("Invalid GGUF magic header.");
        uint version = br.ReadUInt32();
        if (version < 2 || version > 4)
            throw new InvalidDataException($"Unsupported GGUF version: {version}.");
        ulong tensorCount = br.ReadUInt64();
        ulong kvCount = br.ReadUInt64();
        if (tensorCount > 100_000UL || kvCount > 65_536UL)
            throw new InvalidDataException($"GGUF header counts exceed safety bounds (tensors={tensorCount}, kvs={kvCount}).");

        var meta = new Dictionary<string, string> { ["gguf.version"] = version.ToString() };
        for (ulong i = 0; i < kvCount; i++)
        {
            string key = ReadGgufString(br);
            uint valType = br.ReadUInt32();
            string valStr = ReadGgufValueAsString(br, valType, 0);
            meta[key] = valStr;
        }

        var tensors = new List<VocalCheckpointTensorInfo>((int)tensorCount);
        long totalParams = 0;
        for (ulong i = 0; i < tensorCount; i++)
        {
            string name = ReadGgufString(br);
            uint nDims = br.ReadUInt32();
            if (nDims > 16u)
                throw new InvalidDataException($"GGUF tensor '{name}' has invalid nDims={nDims}.");
            int[] revDims = new int[nDims];
            long elems = 1;
            for (int d = 0; d < nDims; d++)
            {
                ulong rawDim = br.ReadUInt64();
                if (rawDim > int.MaxValue)
                    throw new InvalidDataException($"GGUF tensor '{name}' dimension exceeds Int32.MaxValue.");
                int dim = (int)rawDim;
                revDims[nDims - 1 - d] = dim;
                elems = checked(elems * dim);
            }
            uint ggmlType = br.ReadUInt32();
            ulong dataOff = br.ReadUInt64();
            string dtName = ggmlType switch
            {
                0 => "F32",
                1 => "F16",
                8 => "Q8_0",
                30 => "BF16",
                _ => $"GGML_{ggmlType}"
            };
            long estBytes = ggmlType switch
            {
                0 => elems * 4L,
                1 or 30 => elems * 2L,
                8 => ((elems + ScalarMath.Q8BlockSize - 1) / ScalarMath.Q8BlockSize) * ScalarMath.Q8BlockBytes,
                _ => elems * 2L
            };
            totalParams += elems;
            tensors.Add(new VocalCheckpointTensorInfo(name, dtName, revDims, estBytes, (long)dataOff));
        }

        List<string> speakers = meta.TryGetValue("haven_voice.speakers", out var spkCsv) && !string.IsNullOrWhiteSpace(spkCsv)
            ? spkCsv.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList()
            : ["default"];

        int mel = meta.TryGetValue("haven_voice.mel_bins", out var mStr) && int.TryParse(mStr, out int mVal) ? mVal : 80;
        return new VocalCheckpointInfo(
            path,
            $"GGUF v{version}",
            fileSize,
            sha256,
            VocabSize: CleanRoomG2p.Inventory.Length,
            CondDim: 0,
            HiddenDim: 0,
            MelBins: mel,
            SpeakerDim: 0,
            TotalParameters: totalParams,
            Speakers: speakers,
            Tensors: tensors,
            Metadata: meta,
            TensorDataBaseOffset: fs.Position);
    }

    private static string ReadGgufString(BinaryReader br)
    {
        ulong len = br.ReadUInt64();
        if (len > 16UL * 1024UL * 1024UL) throw new InvalidDataException("GGUF string exceeds 16 MB.");
        byte[] bytes = new byte[(int)len];
        br.BaseStream.ReadExactly(bytes);
        return Encoding.UTF8.GetString(bytes);
    }

    private static string ReadGgufValueAsString(BinaryReader br, uint valType, int depth = 0) => valType switch
    {
        0 => br.ReadByte().ToString(),
        1 => br.ReadSByte().ToString(),
        2 => br.ReadUInt16().ToString(),
        3 => br.ReadInt16().ToString(),
        4 => br.ReadUInt32().ToString(),
        5 => br.ReadInt32().ToString(),
        6 => br.ReadSingle().ToString("G"),
        7 => (br.ReadByte() != 0).ToString(),
        8 => ReadGgufString(br),
        10 => br.ReadUInt64().ToString(),
        11 => br.ReadInt64().ToString(),
        12 => br.ReadDouble().ToString("G"),
        9 => SkipGgufArray(br, depth),
        _ => throw new InvalidDataException($"Unsupported GGUF metadata type {valType}.")
    };

    private static string SkipGgufArray(BinaryReader br, int depth)
    {
        if (depth >= 4) throw new InvalidDataException("GGUF array nesting exceeds safety depth.");
        uint elemType = br.ReadUInt32();
        ulong count = br.ReadUInt64();
        if (count > 1_000_000UL) throw new InvalidDataException($"GGUF array count {count} exceeds safety limit.");
        for (ulong i = 0; i < count; i++) _ = ReadGgufValueAsString(br, elemType, depth + 1);
        return $"[array:{count}]";
    }

    private static string ComputeSha256Streaming(string filePath)
    {
        using var fs = File.OpenRead(filePath);
        byte[] hash = SHA256.HashData(fs);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    private static string ComputeFastHeaderHash(string filePath, long fileLength)
    {
        using var fs = File.OpenRead(filePath);
        int toRead = (int)Math.Min(65536L, fileLength);
        byte[] buf = new byte[toRead + 8];
        BinaryPrimitives.WriteInt64LittleEndian(buf.AsSpan(0, 8), fileLength);
        int read = fs.Read(buf, 8, toRead);
        byte[] hash = SHA256.HashData(buf.AsSpan(0, 8 + read));
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    /// <summary>
    /// Deep binary and numerical weight integrity verifier for .vfckpt, .safetensors, and native GGUF v3
    /// voice models. Scans every tensor (including Q8_0 / BF16 / F16 / F32 decoding) for NaN/Inf,
    /// verifies bounds/alignment, and checks embedded Clean-Room G2P vocabulary and speaker metadata.
    /// </summary>
    public static VoiceModelVerificationReport VerifyBundle(string filePath)
    {
        var info = Inspect(filePath, computeFullHash: true);
        var checks = new List<string>();
        var warnings = new List<string>();
        var errors = new List<string>();
        var tensorStats = new List<VerifiedTensorStat>();

        checks.Add($"Header parsed cleanly ({info.Format}, {info.FileSizeBytes:N0} bytes, SHA-256={info.Sha256[..12]}...).");

        if (info.Tensors.Count == 0)
            errors.Add("Model contains zero tensors.");

        bool hasG2p = false;
        if (info.Metadata.TryGetValue("haven_voice.g2p_vocab_json", out var vocabJson) && !string.IsNullOrWhiteSpace(vocabJson))
        {
            try
            {
                using var vdoc = JsonDocument.Parse(vocabJson);
                int vSize = vdoc.RootElement.TryGetProperty("vocab_size", out var vs) ? vs.GetInt32() : 0;
                if (vSize == CleanRoomG2p.Inventory.Length)
                {
                    hasG2p = true;
                    checks.Add($"Embedded Clean-Room G2P vocabulary valid ({vSize} tokens).");
                }
                else
                {
                    warnings.Add($"Embedded G2P vocab_size={vSize} differs from current Clean-Room inventory ({CleanRoomG2p.Inventory.Length}).");
                }
            }
            catch (Exception ex)
            {
                errors.Add($"Corrupt embedded haven_voice.g2p_vocab_json: {ex.Message}");
            }
        }
        else if (info.Format.StartsWith("GGUF", StringComparison.OrdinalIgnoreCase) ||
                 (info.Metadata.TryGetValue("modelspec.architecture", out var msArch) && msArch == "haven_voice_bundle"))
        {
            warnings.Add("Packaged voice bundle does not contain embedded haven_voice.g2p_vocab_json.");
        }

        if (info.Speakers.Count > 0)
            checks.Add($"Speaker roster present ({info.Speakers.Count}: {string.Join(", ", info.Speakers.Take(8))}).");
        else
            warnings.Add("No speaker identifiers declared in model metadata.");

        int totalNans = 0;
        int totalInfs = 0;
        int zeroTensors = 0;

        if (info.Format.StartsWith("VFMEL", StringComparison.OrdinalIgnoreCase))
        {
            try
            {
                var model = NativeVocalTrainer.LoadCheckpoint(filePath);
                checks.Add($"NativeVocalTrainer.LoadCheckpoint succeeded (VFMEL v{model.FormatVersion}, hidden={model.HiddenDim}, mel={model.MelBins}).");

                var namedArrays = new List<(string Name, float[] Data, int[] Shape)>
                {
                    ("token_embed.weight", model.TokenEmbed, [model.VocabSize, model.CondDim]),
                    ("flow_mlp.fc1.weight", model.W1, [model.HiddenDim, model.InputDim]),
                    ("flow_mlp.fc1.bias", model.B1, [model.HiddenDim]),
                    ("flow_mlp.fc2.weight", model.W2, [model.MelBins, model.HiddenDim]),
                    ("flow_mlp.fc2.bias", model.B2, [model.MelBins]),
                    ("ema.token_embed.weight", model.EmaTok, [model.VocabSize, model.CondDim]),
                    ("ema.flow_mlp.fc1.weight", model.EmaW1, [model.HiddenDim, model.InputDim]),
                    ("ema.flow_mlp.fc1.bias", model.EmaB1, [model.HiddenDim]),
                    ("ema.flow_mlp.fc2.weight", model.EmaW2, [model.MelBins, model.HiddenDim]),
                    ("ema.flow_mlp.fc2.bias", model.EmaB2, [model.MelBins])
                };
                if (model.FormatVersion >= 2)
                {
                    namedArrays.Insert(1, ("speaker_embed.weight", model.SpeakerEmbed, [model.MaxSpeakers, model.SpeakerDim]));
                    namedArrays.Add(("ema.speaker_embed.weight", model.EmaSpk, [model.MaxSpeakers, model.SpeakerDim]));
                }
                if (model.FormatVersion >= 3)
                {
                    namedArrays.Add(("flow_mlp.res.weight", model.WRes, [model.HiddenDim, model.HiddenDim]));
                    namedArrays.Add(("flow_mlp.res.bias", model.BRes, [model.HiddenDim]));
                    namedArrays.Add(("ema.flow_mlp.res.weight", model.EmaWRes, [model.HiddenDim, model.HiddenDim]));
                    namedArrays.Add(("ema.flow_mlp.res.bias", model.EmaBRes, [model.HiddenDim]));
                }

                foreach (var (name, arr, shape) in namedArrays)
                {
                    var stat = ComputeFloatStats(name, "F32", shape, arr);
                    tensorStats.Add(stat);
                    totalNans += stat.NanCount;
                    totalInfs += stat.InfCount;
                    if (stat.AllZero && !name.EndsWith(".bias", StringComparison.Ordinal)) zeroTensors++;
                }
            }
            catch (Exception ex)
            {
                errors.Add($"Failed to deserialize .vfckpt weights: {ex.Message}");
            }
        }
        else if (info.Format.Equals("SafeTensors", StringComparison.OrdinalIgnoreCase))
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            foreach (var t in info.Tensors)
            {
                if (t.DataOffset < 0 || t.ByteLength < 0 || t.DataOffset > info.FileSizeBytes - info.TensorDataBaseOffset || t.ByteLength > (info.FileSizeBytes - info.TensorDataBaseOffset - t.DataOffset))
                {
                    errors.Add($"Tensor '{t.Name}' byte range exceeds file size {info.FileSizeBytes}.");
                    continue;
                }
                long absStart = info.TensorDataBaseOffset + t.DataOffset;

                if (t.DType is not ("F32" or "F16" or "BF16"))
                {
                    warnings.Add($"Skipped numeric scan on non-float SafeTensors dtype '{t.DType}' for '{t.Name}'.");
                    continue;
                }

                byte[] raw = new byte[t.ByteLength];
                fs.Position = absStart;
                fs.ReadExactly(raw);

                float[] vals = ScalarMath.DecodeToFloat32(raw, t.DType);
                var stat = ComputeFloatStats(t.Name, t.DType, t.Shape, vals);
                tensorStats.Add(stat);
                totalNans += stat.NanCount;
                totalInfs += stat.InfCount;
                if (stat.AllZero && t.Shape.Length > 1) zeroTensors++;
            }
            checks.Add($"Verified all {tensorStats.Count} SafeTensors payloads within file bounds.");
        }
        else if (info.Format.StartsWith("GGUF", StringComparison.OrdinalIgnoreCase))
        {
            long alignment = info.Metadata.TryGetValue("general.alignment", out var alStr) && long.TryParse(alStr, out long alVal) && alVal > 0
                ? alVal
                : 32L;
            long baseAligned = ((info.TensorDataBaseOffset + alignment - 1) / alignment) * alignment;

            if (info.Metadata.TryGetValue("general.architecture", out var arch) && arch == "haven_voice")
                checks.Add("GGUF architecture key 'general.architecture=haven_voice' verified.");
            else
                warnings.Add($"Unexpected GGUF general.architecture='{info.Metadata.GetValueOrDefault("general.architecture", "")}'.");

            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            int q8Count = 0;
            foreach (var t in info.Tensors)
            {
                if (t.DataOffset % alignment != 0)
                    errors.Add($"GGUF tensor '{t.Name}' offset {t.DataOffset} is not {alignment}-byte aligned.");

                if (t.DataOffset < 0 || t.ByteLength < 0 || baseAligned > info.FileSizeBytes || t.DataOffset > info.FileSizeBytes - baseAligned || t.ByteLength > (info.FileSizeBytes - baseAligned - t.DataOffset))
                {
                    errors.Add($"GGUF tensor '{t.Name}' byte range exceeds file size {info.FileSizeBytes}.");
                    continue;
                }
                if (t.DType == "Q8_0" && t.Shape.Length > 0 && t.Shape[^1] % ScalarMath.Q8BlockSize != 0)
                    errors.Add($"GGUF Q8_0 tensor '{t.Name}' innermost dimension {t.Shape[^1]} is not divisible by {ScalarMath.Q8BlockSize}.");
                if (t.DType is not ("Q8_0" or "F32" or "F16" or "BF16"))
                {
                    warnings.Add($"Skipped numeric scan on unsupported GGUF dtype '{t.DType}' for '{t.Name}'.");
                    continue;
                }

                long absStart = baseAligned + t.DataOffset;
                byte[] raw = new byte[t.ByteLength];
                fs.Position = absStart;
                fs.ReadExactly(raw);

                long elems = 1;
                foreach (int d in t.Shape) elems = checked(elems * d);
                if (elems > int.MaxValue)
                {
                    warnings.Add($"Skipped numeric scan on >2B-element tensor '{t.Name}'.");
                    continue;
                }
                float[] vals = t.DType == "Q8_0"
                    ? ScalarMath.DequantizeQ8_0(raw, (int)elems)
                    : ScalarMath.DecodeToFloat32(raw, t.DType);
                if (t.DType == "Q8_0") q8Count++;

                var stat = ComputeFloatStats(t.Name, t.DType, t.Shape, vals);
                tensorStats.Add(stat);
                totalNans += stat.NanCount;
                totalInfs += stat.InfCount;
                if (stat.AllZero && t.Shape.Length > 1) zeroTensors++;
            }
            checks.Add($"Verified all {tensorStats.Count} GGUF v3 tensors ({q8Count} Q8_0 dequantized cleanly, {alignment}-byte aligned).");
        }

        if (totalNans > 0) errors.Add($"Detected {totalNans} NaN weight value(s) — model weights are corrupted.");
        if (totalInfs > 0) errors.Add($"Detected {totalInfs} Infinite weight value(s) — model weights overflowed.");
        if (totalNans == 0 && totalInfs == 0 && tensorStats.Count > 0)
            checks.Add($"Zero NaN / Inf values across all {tensorStats.Sum(s => s.Elements):N0} scanned weight elements.");
        if (zeroTensors > 0)
            warnings.Add($"{zeroTensors} multi-dimensional weight tensor(s) are all-zero.");

        bool passed = errors.Count == 0 && tensorStats.Count > 0;
        return new VoiceModelVerificationReport(
            info.FilePath,
            info.Format,
            info.FileSizeBytes,
            info.Sha256,
            passed,
            tensorStats.Count,
            info.TotalParameters,
            totalNans,
            totalInfs,
            zeroTensors,
            hasG2p,
            info.Speakers,
            checks,
            warnings,
            errors,
            tensorStats);
    }

    private static VerifiedTensorStat ComputeFloatStats(string name, string dtype, int[] shape, ReadOnlySpan<float> vals)
    {
        float min = float.PositiveInfinity;
        float max = float.NegativeInfinity;
        double sumSq = 0.0;
        int nans = 0;
        int infs = 0;
        bool anyNonZero = false;

        for (int i = 0; i < vals.Length; i++)
        {
            float v = vals[i];
            if (float.IsNaN(v)) { nans++; continue; }
            if (float.IsInfinity(v)) { infs++; continue; }
            if (v < min) min = v;
            if (v > max) max = v;
            if (v != 0f) anyNonZero = true;
            sumSq += (double)v * v;
        }

        int finite = vals.Length - nans - infs;
        if (finite <= 0) { min = 0f; max = 0f; }
        float rms = finite > 0 ? (float)Math.Sqrt(sumSq / finite) : 0f;
        return new VerifiedTensorStat(name, dtype, shape, vals.Length, min, max, rms, nans, infs, !anyNonZero);
    }
}
