// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace VocalForge.Core;

/// <summary>
/// Pure .NET 10 scalar &amp; SIMD math helpers (FP16, BF16, Q8_0, and Vector&lt;float&gt; BLAS-lite ops)
/// with zero external NuGet dependencies.
/// </summary>
public static class ScalarMath
{
    public const int Q8BlockSize = 32;
    public const int Q8BlockBytes = 34;

    public static int SimdWidth => Vector<float>.Count;
    public static bool IsHardwareAccelerated => Vector.IsHardwareAccelerated;

    public static float HalfToFloat(ushort bits) => (float)BitConverter.UInt16BitsToHalf(bits);

    public static ushort FloatToHalf(float value) => BitConverter.HalfToUInt16Bits((Half)value);

    public static float BFloat16ToFloat(ushort bits) => BitConverter.UInt32BitsToSingle((uint)bits << 16);

    public static ushort FloatToBFloat16(float value)
    {
        if (float.IsNaN(value)) return 0x7FC0; // canonical quiet NaN (never wrap to ±0 or ±Inf)
        if (float.IsInfinity(value)) return float.IsNegativeInfinity(value) ? (ushort)0xFF80 : (ushort)0x7F80;
        uint raw = BitConverter.SingleToUInt32Bits(value);
        uint roundingBias = 0x7FFFu + ((raw >> 16) & 1u);
        return (ushort)((raw + roundingBias) >> 16);
    }

    public static float[] DecodeToFloat32(ReadOnlySpan<byte> raw, string dtype)
    {
        string dt = dtype.ToUpperInvariant();
        if (dt == "F32")
        {
            int n = raw.Length / 4;
            float[] dst = new float[n];
            Buffer.BlockCopy(raw.ToArray(), 0, dst, 0, n * 4);
            return dst;
        }
        if (dt == "F16")
        {
            int n = raw.Length / 2;
            float[] dst = new float[n];
            for (int i = 0; i < n; i++)
                dst[i] = HalfToFloat((ushort)(raw[i * 2] | (raw[i * 2 + 1] << 8)));
            return dst;
        }
        if (dt == "BF16")
        {
            int n = raw.Length / 2;
            float[] dst = new float[n];
            for (int i = 0; i < n; i++)
                dst[i] = BFloat16ToFloat((ushort)(raw[i * 2] | (raw[i * 2 + 1] << 8)));
            return dst;
        }
        throw new NotSupportedException($"Unsupported tensor dtype for float32 decode: {dtype}");
    }

    public static byte[] EncodeFromFloat32(ReadOnlySpan<float> src, string dtype)
    {
        string dt = dtype.ToUpperInvariant();
        if (dt == "F32")
        {
            byte[] dst = new byte[src.Length * 4];
            Buffer.BlockCopy(src.ToArray(), 0, dst, 0, dst.Length);
            return dst;
        }
        if (dt == "F16")
        {
            byte[] dst = new byte[src.Length * 2];
            for (int i = 0; i < src.Length; i++)
            {
                ushort bits = FloatToHalf(src[i]);
                dst[i * 2] = (byte)(bits & 0xFF);
                dst[i * 2 + 1] = (byte)((bits >> 8) & 0xFF);
            }
            return dst;
        }
        if (dt == "BF16")
        {
            byte[] dst = new byte[src.Length * 2];
            for (int i = 0; i < src.Length; i++)
            {
                ushort bits = FloatToBFloat16(src[i]);
                dst[i * 2] = (byte)(bits & 0xFF);
                dst[i * 2 + 1] = (byte)((bits >> 8) & 0xFF);
            }
            return dst;
        }
        throw new NotSupportedException($"Unsupported target tensor dtype: {dtype}");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n = Math.Min(a.Length, b.Length);
        int i = 0;
        float sum = 0f;

        if (Vector.IsHardwareAccelerated && n >= Vector<float>.Count)
        {
            int width = Vector<float>.Count;
            Vector<float> acc = Vector<float>.Zero;
            int limit = n - width;
            ref float aRef = ref MemoryMarshal.GetReference(a);
            ref float bRef = ref MemoryMarshal.GetReference(b);
            for (; i <= limit; i += width)
            {
                var va = Vector.LoadUnsafe(ref Unsafe.Add(ref aRef, i));
                var vb = Vector.LoadUnsafe(ref Unsafe.Add(ref bRef, i));
                acc += va * vb;
            }
            sum = Vector.Sum(acc);
        }

        for (; i < n; i++)
        {
            sum = MathF.FusedMultiplyAdd(a[i], b[i], sum);
        }
        return sum;
    }

    /// <summary>SIMD-accelerated dst[i] += alpha * x[i] for fast row-major forward/backward passes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Axpy(Span<float> dst, ReadOnlySpan<float> x, float alpha)
    {
        int n = Math.Min(dst.Length, x.Length);
        int i = 0;

        if (Vector.IsHardwareAccelerated && n >= Vector<float>.Count)
        {
            int width = Vector<float>.Count;
            Vector<float> vAlpha = new(alpha);
            int limit = n - width;
            ref float dRef = ref MemoryMarshal.GetReference(dst);
            ref float xRef = ref MemoryMarshal.GetReference(x);
            for (; i <= limit; i += width)
            {
                ref float dAt = ref Unsafe.Add(ref dRef, i);
                var vd = Vector.LoadUnsafe(ref dAt);
                var vx = Vector.LoadUnsafe(ref Unsafe.Add(ref xRef, i));
                (vd + vx * vAlpha).StoreUnsafe(ref dAt);
            }
        }

        for (; i < n; i++)
        {
            dst[i] = MathF.FusedMultiplyAdd(x[i], alpha, dst[i]);
        }
    }

    /// <summary>SIMD-accelerated sum of squares for fast RMS &amp; gradient norm calculations.</summary>
    public static double SumOfSquares(ReadOnlySpan<float> values)
    {
        int n = values.Length;
        int i = 0;
        double sumSq = 0.0;

        if (Vector.IsHardwareAccelerated && n >= Vector<float>.Count)
        {
            int width = Vector<float>.Count;
            Vector<float> acc = Vector<float>.Zero;
            int limit = n - width;
            ref float vRef = ref MemoryMarshal.GetReference(values);
            for (; i <= limit; i += width)
            {
                var v = Vector.LoadUnsafe(ref Unsafe.Add(ref vRef, i));
                acc += v * v;
            }
            sumSq = Vector.Sum(acc);
        }

        for (; i < n; i++)
        {
            double v = values[i];
            sumSq += v * v;
        }
        return sumSq;
    }

    public static float Rms(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty) return 0f;
        return (float)Math.Sqrt(SumOfSquares(samples) / samples.Length);
    }

    public static float LinearToDbfs(float linear) =>
        linear <= 1e-7f ? -140f : 20f * MathF.Log10(linear);

    public static float DbfsToLinear(float dbfs) =>
        MathF.Pow(10f, dbfs / 20f);

    /// <summary>
    /// Quantizes float32 tensor rows into symmetric Q8_0 (32-element block: fp16 scale + 32 x int8 = 34 bytes).
    /// </summary>
    public static byte[] QuantizeQ8_0(ReadOnlySpan<float> src)
    {
        const int blockSize = 32;
        int blocks = (src.Length + blockSize - 1) / blockSize;
        byte[] dst = new byte[blocks * 34];

        for (int b = 0; b < blocks; b++)
        {
            int offset = b * blockSize;
            int count = Math.Min(blockSize, src.Length - offset);
            float maxAbs = 0f;
            bool hasInvalid = false;
            for (int i = 0; i < count; i++)
            {
                float v = src[offset + i];
                if (float.IsNaN(v) || float.IsInfinity(v)) { hasInvalid = true; break; }
                float a = MathF.Abs(v);
                if (a > maxAbs) maxAbs = a;
            }

            int dstOff = b * 34;
            if (hasInvalid)
            {
                // Preserve corruption explicitly via FP16 quiet NaN scale (0x7E00) so downstream verifiers catch it
                dst[dstOff] = 0x00;
                dst[dstOff + 1] = 0x7E;
                for (int i = 0; i < blockSize; i++) dst[dstOff + 2 + i] = 0x7F;
                continue;
            }

            float scale = maxAbs > 0f ? MathF.Min(maxAbs / 127f, 65504f) : 0f;
            float invScale = scale > 0f ? 1f / scale : 0f;

            ushort fp16Scale = FloatToHalf(scale);
            dst[dstOff] = (byte)(fp16Scale & 0xFF);
            dst[dstOff + 1] = (byte)((fp16Scale >> 8) & 0xFF);

            for (int i = 0; i < blockSize; i++)
            {
                sbyte q = 0;
                if (i < count && invScale > 0f)
                {
                    int rounded = (int)MathF.Round(src[offset + i] * invScale);
                    q = (sbyte)Math.Clamp(rounded, -127, 127);
                }
                dst[dstOff + 2 + i] = unchecked((byte)q);
            }
        }

        return dst;
    }

    public static float[] DequantizeQ8_0(ReadOnlySpan<byte> src, int elementCount)
    {
        const int blockSize = 32;
        float[] dst = new float[elementCount];
        int blocks = (elementCount + blockSize - 1) / blockSize;

        for (int b = 0; b < blocks; b++)
        {
            int srcOff = b * 34;
            if (srcOff + 34 > src.Length) break;
            ushort fp16Scale = (ushort)(src[srcOff] | (src[srcOff + 1] << 8));
            float scale = HalfToFloat(fp16Scale);
            int dstOff = b * blockSize;
            int count = Math.Min(blockSize, elementCount - dstOff);
            for (int i = 0; i < count; i++)
            {
                sbyte q = unchecked((sbyte)src[srcOff + 2 + i]);
                dst[dstOff + i] = q * scale;
            }
        }

        return dst;
    }
}
