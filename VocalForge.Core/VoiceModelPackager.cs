// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace VocalForge.Core;

/// <summary>
/// Portable voice model packager &amp; native GGUF v3 exporter for Vocal Forge (matching Diffusion Forge's
/// constant-RAM streaming SafeTensors + GGML Q8_0 / BF16 / F16 / F32 export pipeline).
/// Packages trained acoustic Flow-Matching checkpoints (.vfckpt or .safetensors), optional neural vocoder
/// weights, speaker rosters, and G2P vocabulary into self-contained HavenVoiceBundle .safetensors &amp; .gguf
/// models ready for external runtime engines (haven-voice / haven-server-cs).
/// </summary>
public static class VoiceModelPackager
{
    private const uint GgufMagic = 0x46554747u; // "GGUF" LE
    private const uint GgufVersion = 3u;
    private const int GgufAlignment = 32;

    private sealed record PlannedBundleTensor(
        string OutputName,
        string SourceFile,
        long SourceBaseOffset,
        long SourceDataOffset,
        long SourceByteLength,
        string SourceDtype,
        string TargetDtype,
        int[] Shape,
        long OutStart,
        long OutEnd);

    private sealed record PlannedGgufTensor(
        VocalCheckpointTensorInfo Source,
        uint GgmlType,
        ulong EncodedByteLength,
        ulong DataOffset);

    public static VoicePackageSummary PackageModel(
        VoicePackageOptions options,
        Action<string>? log = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        string inPath = Path.GetFullPath(options.InputCheckpointPath);
        if (!File.Exists(inPath))
            throw new FileNotFoundException("Input voice checkpoint not found.", inPath);

        string outSafeTensors = Path.GetFullPath(options.OutputSafeTensorsPath);
        string targetPrecision = (options.TargetPrecision ?? "BF16").Trim().ToUpperInvariant() switch
        {
            "F32" => "F32",
            "F16" => "F16",
            _ => "BF16"
        };

        string? tempConvertedSt = null;
        try
        {
            string acousticStPath = inPath;
            if (inPath.EndsWith(".vfckpt", StringComparison.OrdinalIgnoreCase))
            {
                log?.Invoke($"Converting native {Path.GetFileName(inPath)} -> staging SafeTensors...");
                var trainer = NativeVocalTrainer.LoadCheckpoint(inPath);
                tempConvertedSt = Path.Combine(Path.GetTempPath(), $"vf_pkg_{Guid.NewGuid():N}.safetensors");
                trainer.SaveSafeTensors(tempConvertedSt);
                acousticStPath = tempConvertedSt;
            }
            else if (!inPath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            {
                throw new NotSupportedException("Packaging requires a .vfckpt or .safetensors acoustic checkpoint.");
            }

            var sources = new List<(string Prefix, string FilePath, bool KeepFp32)>
            {
                ("acoustic.", acousticStPath, false)
            };

            bool hasVocoder = !string.IsNullOrWhiteSpace(options.VocoderCheckpointPath) && File.Exists(options.VocoderCheckpointPath);
            if (hasVocoder)
                sources.Add(("vocoder.", Path.GetFullPath(options.VocoderCheckpointPath!), true));

            string modelName = !string.IsNullOrWhiteSpace(options.ModelName)
                ? options.ModelName.Trim()
                : Path.GetFileNameWithoutExtension(outSafeTensors);

            var meta = new Dictionary<string, string>
            {
                ["modelspec.title"] = modelName,
                ["modelspec.architecture"] = hasVocoder ? "haven_voice_bundle" : "haven_voice_acoustic",
                ["modelspec.prediction_type"] = "flow_matching",
                ["engine"] = "VocalForge",
                ["haven_voice.sample_rate"] = "24000",
                ["haven_voice.mel_bins"] = "80",
                ["haven_voice.hop_length"] = "256",
                ["haven_voice.fft_size"] = "1024",
                ["haven_voice.precision"] = targetPrecision,
                ["haven_voice.g2p_vocab_json"] = CleanRoomG2p.ExportVocabJson()
            };

            if (!string.IsNullOrWhiteSpace(options.ProjectConfigPath) && File.Exists(options.ProjectConfigPath))
            {
                string projFull = Path.GetFullPath(options.ProjectConfigPath);
                if (!projFull.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
                    throw new ArgumentException("ProjectConfigPath must be a .json project config file.");
                var pfi = new FileInfo(projFull);
                if (pfi.Length > 2L * 1024L * 1024L)
                    throw new InvalidDataException("ProjectConfigPath exceeds 2 MB safety limit.");
                string rawProj = File.ReadAllText(projFull, Encoding.UTF8);
                using var _ = JsonDocument.Parse(rawProj); // validate JSON
                meta["haven_voice.project_json"] = rawProj;
            }

            var speakers = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var seenNames = new HashSet<string>(StringComparer.Ordinal);
            var planned = new List<PlannedBundleTensor>();
            var headerObj = new Dictionary<string, object>();
            long cursor = 0;
            long totalParams = 0;

            foreach (var (prefix, srcFile, forceFp32) in sources)
            {
                ct.ThrowIfCancellationRequested();
                var rep = VocalCheckpointInspector.Inspect(srcFile);
                if (!rep.Format.Equals("SafeTensors", StringComparison.OrdinalIgnoreCase))
                    throw new NotSupportedException($"Expected SafeTensors source: {srcFile}");

                if (rep.MelBins > 0) meta["haven_voice.mel_bins"] = rep.MelBins.ToString();
                if (rep.Metadata.TryGetValue("sample_rate", out var srVal) && int.TryParse(srVal, out int srParsed) && srParsed > 0)
                    meta["haven_voice.sample_rate"] = srParsed.ToString();

                foreach (string spk in rep.Speakers)
                    if (!string.IsNullOrWhiteSpace(spk)) speakers.Add(spk);

                foreach (var (mk, mv) in rep.Metadata)
                {
                    if (mk.StartsWith("speaker_f0.", StringComparison.OrdinalIgnoreCase) ||
                        mk.Equals("architecture", StringComparison.OrdinalIgnoreCase))
                    {
                        meta[mk] = mv;
                    }
                }

                foreach (var t in rep.Tensors)
                {
                    // Avoid double-prefixing existing acoustic./vocoder. tensors when re-packaging a bundle
                    string outName = (t.Name.StartsWith("acoustic.", StringComparison.Ordinal) || t.Name.StartsWith("vocoder.", StringComparison.Ordinal))
                        ? t.Name
                        : prefix + t.Name;
                    if (!seenNames.Add(outName)) continue;

                    bool keepFp32 = forceFp32 || outName.StartsWith("vocoder.", StringComparison.Ordinal) || (options.KeepPrecisionSensitiveFp32 && IsPrecisionSensitive(outName, t.Shape));
                    string dstDtype = keepFp32 ? "F32" : targetPrecision;

                    long elems = 1;
                    foreach (int d in t.Shape) elems *= d;
                    if (elems <= 0) continue;
                    totalParams += elems;

                    int elemBytes = dstDtype == "F32" ? 4 : 2;
                    long outLen = elems * elemBytes;
                    long outStart = cursor;
                    long outEnd = cursor + outLen;
                    cursor = outEnd;

                    planned.Add(new PlannedBundleTensor(
                        outName, srcFile, rep.TensorDataBaseOffset, t.DataOffset, t.ByteLength,
                        t.DType, dstDtype, t.Shape, outStart, outEnd));

                    headerObj[outName] = new
                    {
                        dtype = dstDtype,
                        shape = t.Shape,
                        data_offsets = new[] { outStart, outEnd }
                    };
                }
            }

            meta["speakers"] = speakers.Count > 0 ? string.Join(",", speakers.OrderBy(s => s, StringComparer.OrdinalIgnoreCase)) : "default";
            headerObj["__metadata__"] = meta;

            byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(headerObj));
            string? outDir = Path.GetDirectoryName(outSafeTensors);
            if (!string.IsNullOrEmpty(outDir)) Directory.CreateDirectory(outDir);

            string tmpOut = $"{outSafeTensors}.tmp.{Guid.NewGuid():N}";
            try
            {
                using (var outFs = new FileStream(tmpOut, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024))
                {
                    Span<byte> lenPrefix = stackalloc byte[8];
                    BinaryPrimitives.WriteUInt64LittleEndian(lenPrefix, (ulong)headerBytes.Length);
                    outFs.Write(lenPrefix);
                    outFs.Write(headerBytes);

                    var openFiles = new Dictionary<string, FileStream>(StringComparer.OrdinalIgnoreCase);
                    try
                    {
                        for (int i = 0; i < planned.Count; i++)
                        {
                            ct.ThrowIfCancellationRequested();
                            var pt = planned[i];
                            if (!openFiles.TryGetValue(pt.SourceFile, out FileStream? inFs))
                            {
                                inFs = new FileStream(pt.SourceFile, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1024 * 1024);
                                openFiles[pt.SourceFile] = inFs;
                            }

                            byte[] raw = new byte[pt.SourceByteLength];
                            inFs.Position = pt.SourceBaseOffset + pt.SourceDataOffset;
                            inFs.ReadExactly(raw);

                            byte[] encoded = pt.SourceDtype.Equals(pt.TargetDtype, StringComparison.OrdinalIgnoreCase)
                                ? raw
                                : ScalarMath.EncodeFromFloat32(ScalarMath.DecodeToFloat32(raw, pt.SourceDtype), pt.TargetDtype);

                            if (encoded.LongLength != (pt.OutEnd - pt.OutStart))
                                throw new InvalidOperationException($"Bundle tensor size mismatch on '{pt.OutputName}'.");
                            outFs.Write(encoded);
                        }
                    }
                    finally
                    {
                        foreach (var fs in openFiles.Values) fs.Dispose();
                    }
                }
                File.Move(tmpOut, outSafeTensors, overwrite: true);
            }
            catch
            {
                try { if (File.Exists(tmpOut)) File.Delete(tmpOut); } catch { }
                throw;
            }

            long stBytes = new FileInfo(outSafeTensors).Length;
            log?.Invoke($"Packaged HavenVoiceBundle SafeTensors ({planned.Count} tensors, {totalParams:N0} params, {stBytes / 1024.0:F1} KB) -> {outSafeTensors}");

            string? ggufPath = null;
            long ggufBytes = 0;
            int ggufQuantized = 0;
            string? ggufQuantName = null;

            if (!string.IsNullOrWhiteSpace(options.OutputGgufPath))
            {
                var ggufRes = ExportGguf(outSafeTensors, options.OutputGgufPath, modelName, options.GgufQuant, log, ct);
                ggufPath = ggufRes.GgufPath;
                ggufBytes = ggufRes.GgufBytes;
                ggufQuantized = ggufRes.QuantizedTensors;
                ggufQuantName = options.GgufQuant.ToString();
            }

            return new VoicePackageSummary(
                SafeTensorsPath: outSafeTensors,
                SafeTensorsBytes: stBytes,
                WrittenTensors: planned.Count,
                TotalParameters: totalParams,
                EmbeddedG2pVocab: true,
                IncludedVocoder: hasVocoder,
                TargetPrecision: targetPrecision,
                GgufPath: ggufPath,
                GgufBytes: ggufBytes,
                GgufQuantizedTensors: ggufQuantized,
                GgufQuant: ggufQuantName);
        }
        finally
        {
            if (tempConvertedSt != null)
                try { File.Delete(tempConvertedSt); } catch { }
        }
    }

    /// <summary>
    /// Converts a Vocal Forge SafeTensors voice checkpoint or HavenVoiceBundle directly into a native
    /// GGUF v3 binary file (F32, F16, BF16, or GGML Q8_0 block quantization) with constant-RAM streaming.
    /// </summary>
    public static (string GgufPath, long GgufBytes, int ExportedTensors, int QuantizedTensors) ExportGguf(
        string inputSafeTensorsPath,
        string outputGgufPath,
        string? modelName = null,
        GgufQuantType quantType = GgufQuantType.Q8_0,
        Action<string>? log = null,
        CancellationToken ct = default)
    {
        string inPath = Path.GetFullPath(inputSafeTensorsPath);
        string outPath = Path.GetFullPath(outputGgufPath);
        if (!File.Exists(inPath))
            throw new FileNotFoundException("Input SafeTensors checkpoint not found.", inPath);

        var rep = VocalCheckpointInspector.Inspect(inPath);
        if (!rep.Format.Equals("SafeTensors", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException("GGUF export requires a SafeTensors source file (package .vfckpt first).");

        // GGUF spec llama_ftype values (distinct from ggml_type): F32=0, F16=1, MOSTLY_Q8_0=7, MOSTLY_BF16=32
        uint ggufFileType = quantType switch
        {
            GgufQuantType.F32 => 0u,
            GgufQuantType.F16 => 1u,
            GgufQuantType.Q8_0 => 7u,
            GgufQuantType.BF16 => 32u,
            _ => 1u
        };

        string effectiveName = string.IsNullOrWhiteSpace(modelName) ? Path.GetFileNameWithoutExtension(outPath) : modelName.Trim();
        var kvs = new List<(string Key, object Val, uint ValType)>
        {
            ("general.architecture", "haven_voice", 8u),
            ("general.name", effectiveName, 8u),
            ("general.alignment", (uint)GgufAlignment, 4u),
            ("general.file_type", ggufFileType, 4u),
            ("haven_voice.sample_rate", 24000u, 4u),
            ("haven_voice.mel_bins", (uint)Math.Max(1, rep.MelBins), 4u),
            ("haven_voice.hop_length", 256u, 4u),
            ("haven_voice.speakers", string.Join(",", rep.Speakers), 8u),
            ("haven_voice.g2p_vocab_json", rep.Metadata.TryGetValue("haven_voice.g2p_vocab_json", out var vj) ? vj : CleanRoomG2p.ExportVocabJson(), 8u)
        };

        var planned = new List<PlannedGgufTensor>(rep.Tensors.Count);
        int quantizedCount = 0;
        ulong cursor = 0;

        foreach (var t in rep.Tensors)
        {
            ct.ThrowIfCancellationRequested();
            long elems = 1;
            foreach (int d in t.Shape) elems *= Math.Max(1, d);
            uint targetType = ResolveGgufTensorType(t, elems, quantType);
            if (targetType == (uint)GgufQuantType.Q8_0) quantizedCount++;

            ulong encodedLen = ComputeGgufByteLength(elems, targetType);
            ulong alignedOff = ((cursor + GgufAlignment - 1) / GgufAlignment) * GgufAlignment;
            planned.Add(new PlannedGgufTensor(t, targetType, encodedLen, alignedOff));
            cursor = alignedOff + encodedLen;
        }

        string? outDir = Path.GetDirectoryName(outPath);
        if (!string.IsNullOrEmpty(outDir)) Directory.CreateDirectory(outDir);

        string tmpPath = $"{outPath}.tmp.{Guid.NewGuid():N}";
        try
        {
            using (var inFs = new FileStream(inPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1024 * 1024))
            using (var outFs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024))
            using (var bw = new BinaryWriter(outFs, Encoding.UTF8, leaveOpen: true))
            {
                bw.Write(GgufMagic);
                bw.Write(GgufVersion);
                bw.Write((ulong)planned.Count);
                bw.Write((ulong)kvs.Count);

                foreach (var (key, val, valType) in kvs)
                {
                    WriteGgufString(bw, key);
                    bw.Write(valType);
                    if (valType == 8u) WriteGgufString(bw, (string)val);
                    else if (valType == 4u) bw.Write((uint)val);
                }

                foreach (var pt in planned)
                {
                    WriteGgufString(bw, pt.Source.Name);
                    bw.Write((uint)pt.Source.Shape.Length);
                    // GGML stores tensor dimensions innermost-first
                    for (int d = pt.Source.Shape.Length - 1; d >= 0; d--)
                        bw.Write((ulong)pt.Source.Shape[d]);
                    bw.Write(pt.GgmlType);
                    bw.Write(pt.DataOffset);
                }

                bw.Flush();
                long pos = outFs.Position;
                long baseAligned = ((pos + GgufAlignment - 1) / GgufAlignment) * GgufAlignment;
                WriteZeroPadding(outFs, (int)(baseAligned - pos));

                foreach (var pt in planned)
                {
                    ct.ThrowIfCancellationRequested();
                    long targetFilePos = baseAligned + (long)pt.DataOffset;
                    if (outFs.Position < targetFilePos)
                        WriteZeroPadding(outFs, (int)(targetFilePos - outFs.Position));

                    byte[] raw = new byte[pt.Source.ByteLength];
                    inFs.Position = rep.TensorDataBaseOffset + pt.Source.DataOffset;
                    inFs.ReadExactly(raw);

                    byte[] encoded = EncodeForGguf(raw, pt.Source.DType, pt.GgmlType);
                    if ((ulong)encoded.Length != pt.EncodedByteLength)
                        throw new InvalidOperationException($"GGUF byte-length mismatch on '{pt.Source.Name}': expected {pt.EncodedByteLength}, got {encoded.Length}.");
                    outFs.Write(encoded);
                }
            }

            File.Move(tmpPath, outPath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
            throw;
        }

        long bytes = new FileInfo(outPath).Length;
        log?.Invoke($"Exported GGUF v3 ({quantType}, {planned.Count} tensors, {quantizedCount} Q8_0, {bytes / 1024.0:F1} KB) -> {outPath}");
        return (outPath, bytes, planned.Count, quantizedCount);
    }

    private static bool IsPrecisionSensitive(string name, int[] shape)
    {
        if (shape.Length <= 1) return true;
        string lower = name.ToLowerInvariant();
        return lower.Contains("norm")
            || lower.EndsWith(".bias")
            || lower.Contains("embed")
            || lower.Contains("vocoder.")
            || lower.Contains("time")
            || lower.Contains("t_proj")
            || lower.Contains("final");
    }

    private static uint ResolveGgufTensorType(VocalCheckpointTensorInfo t, long elems, GgufQuantType requested)
    {
        if (requested == GgufQuantType.Q8_0)
        {
            if (IsPrecisionSensitive(t.Name, t.Shape))
                return (uint)GgufQuantType.F16;
            // GGML requires innermost dimension (ne[0] = Shape[^1]) to be an exact multiple of QK8_0 (32)
            // so Q8_0 blocks never span across row boundaries.
            int innermostDim = t.Shape.Length > 0 ? t.Shape[^1] : 0;
            if (t.Shape.Length >= 2 && elems >= ScalarMath.Q8BlockSize && innermostDim > 0 && innermostDim % ScalarMath.Q8BlockSize == 0)
                return (uint)GgufQuantType.Q8_0;
            return (uint)GgufQuantType.F16;
        }
        return (uint)requested;
    }

    private static ulong ComputeGgufByteLength(long elementCount, uint targetGgmlType) => targetGgmlType switch
    {
        0 => (ulong)elementCount * 4UL,
        1 or 30 => (ulong)elementCount * 2UL,
        8 => (ulong)((elementCount + ScalarMath.Q8BlockSize - 1) / ScalarMath.Q8BlockSize) * ScalarMath.Q8BlockBytes,
        _ => throw new NotSupportedException($"Unsupported GGUF tensor type {targetGgmlType}.")
    };

    private static byte[] EncodeForGguf(byte[] raw, string srcDtype, uint targetGgmlType)
    {
        string? targetName = targetGgmlType switch { 0 => "F32", 1 => "F16", 30 => "BF16", _ => null };
        if (targetName != null && srcDtype.Equals(targetName, StringComparison.OrdinalIgnoreCase))
            return raw;

        float[] f32 = ScalarMath.DecodeToFloat32(raw, srcDtype);
        return targetGgmlType switch
        {
            0 => ScalarMath.EncodeFromFloat32(f32, "F32"),
            1 => ScalarMath.EncodeFromFloat32(f32, "F16"),
            30 => ScalarMath.EncodeFromFloat32(f32, "BF16"),
            8 => ScalarMath.QuantizeQ8_0(f32),
            _ => throw new NotSupportedException($"Unsupported GGUF tensor type {targetGgmlType}.")
        };
    }

    private static void WriteGgufString(BinaryWriter bw, string text)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }

    private static void WriteZeroPadding(Stream s, int count)
    {
        if (count <= 0) return;
        Span<byte> zeros = count <= 64 ? stackalloc byte[count] : new byte[count];
        zeros.Clear();
        s.Write(zeros);
    }
}
