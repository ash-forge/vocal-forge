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
    public static VocalCheckpointInfo Inspect(string filePath)
    {
        if (!File.Exists(filePath))
            throw new FileNotFoundException("Checkpoint file not found.", filePath);

        var fi = new FileInfo(filePath);
        string sha256 = ComputeSha256Streaming(filePath);
        string ext = fi.Extension.ToLowerInvariant();

        if (ext == ".safetensors")
            return InspectSafeTensors(filePath, fi.Length, sha256);

        return InspectVfCkpt(filePath, fi.Length, sha256);
    }

    public static List<VocalCheckpointInfo> DiscoverCheckpoints(string workspaceDir, int maxResults = 64)
    {
        var results = new List<VocalCheckpointInfo>();
        if (string.IsNullOrWhiteSpace(workspaceDir) || !Directory.Exists(workspaceDir))
            return results;

        var stack = new Stack<string>();
        stack.Push(workspaceDir);

        while (stack.Count > 0 && results.Count < maxResults)
        {
            string dir = stack.Pop();
            try
            {
                foreach (string f in Directory.EnumerateFiles(dir))
                {
                    if (results.Count >= maxResults) break;
                    string ext = Path.GetExtension(f).ToLowerInvariant();
                    if (ext is ".vfckpt" or ".safetensors")
                    {
                        try { results.Add(Inspect(f)); }
                        catch { /* skip corrupt or foreign files */ }
                    }
                }
                foreach (string sub in Directory.EnumerateDirectories(dir))
                {
                    string name = Path.GetFileName(sub);
                    if (name is ".git" or "bin" or "obj" or "node_modules") continue;
                    stack.Push(sub);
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
            if (prop.Value.TryGetProperty("data_offsets", out var off) && off.ValueKind == JsonValueKind.Array && off.GetArrayLength() == 2)
                byteLen = Math.Max(0L, off[1].GetInt64() - off[0].GetInt64());

            long elems = 1;
            foreach (int d in shape) elems *= Math.Max(1, d);
            if (shape.Length > 0) totalParams += elems;

            if (prop.Name == "token_embed.weight" && shape.Length == 2) { vocab = shape[0]; cond = shape[1]; }
            else if (prop.Name == "speaker_embed.weight" && shape.Length == 2) { spkDim = shape[1]; }
            else if (prop.Name == "flow_mlp.fc1.bias" && shape.Length == 1) { hid = shape[0]; }
            else if (prop.Name == "flow_mlp.fc2.bias" && shape.Length == 1) { mel = shape[0]; }

            tensors.Add(new VocalCheckpointTensorInfo(prop.Name, dtype, shape, byteLen));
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
            meta);
    }

    private static string ComputeSha256Streaming(string filePath)
    {
        using var fs = File.OpenRead(filePath);
        byte[] hash = SHA256.HashData(fs);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }
}
