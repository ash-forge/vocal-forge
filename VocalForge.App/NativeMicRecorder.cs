// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.IO;
using System.Runtime.InteropServices;

namespace VocalForge.App;

/// <summary>
/// Zero-NuGet native Windows WinMM (winmm.dll) 24 kHz 16-bit mono microphone recorder
/// with real-time RMS VU meter callback for the Vocal Forge Desktop Studio.
/// </summary>
public sealed class NativeMicRecorder : IDisposable
{
    private const uint CALLBACK_FUNCTION = 0x00030000;
    private const uint WIM_DATA = 0x03C0;
    private const uint WAVE_MAPPER = 0xFFFFFFFF;
    private const ushort WAVE_FORMAT_PCM = 1;
    private const int BufferCount = 4;
    private const int SampleRate = 24000;
    private const int ChunkBytes = 2400 * 2; // 100 ms per chunk

    [StructLayout(LayoutKind.Sequential)]
    private struct WAVEFORMATEX
    {
        public ushort wFormatTag;
        public ushort nChannels;
        public uint nSamplesPerSec;
        public uint nAvgBytesPerSec;
        public ushort nBlockAlign;
        public ushort wBitsPerSample;
        public ushort cbSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct WAVEHDR
    {
        public IntPtr lpData;
        public uint dwBufferLength;
        public uint dwBytesRecorded;
        public IntPtr dwUser;
        public uint dwFlags;
        public uint dwLoops;
        public IntPtr lpNext;
        public IntPtr reserved;
    }

    private delegate void WaveInProc(IntPtr hwi, uint uMsg, IntPtr dwInstance, IntPtr dwParam1, IntPtr dwParam2);

    [DllImport("winmm.dll")]
    private static extern int waveInGetNumDevs();

    [DllImport("winmm.dll")]
    private static extern int waveInOpen(out IntPtr phwi, uint uDeviceID, ref WAVEFORMATEX pwfx, WaveInProc dwCallback, IntPtr dwInstance, uint fdwOpen);

    [DllImport("winmm.dll")]
    private static extern int waveInPrepareHeader(IntPtr hwi, IntPtr pwh, int cbwh);

    [DllImport("winmm.dll")]
    private static extern int waveInUnprepareHeader(IntPtr hwi, IntPtr pwh, int cbwh);

    [DllImport("winmm.dll")]
    private static extern int waveInAddBuffer(IntPtr hwi, IntPtr pwh, int cbwh);

    [DllImport("winmm.dll")]
    private static extern int waveInStart(IntPtr hwi);

    [DllImport("winmm.dll")]
    private static extern int waveInStop(IntPtr hwi);

    [DllImport("winmm.dll")]
    private static extern int waveInReset(IntPtr hwi);

    [DllImport("winmm.dll")]
    private static extern int waveInClose(IntPtr hwi);

    private readonly object _sync = new();
    private readonly MemoryStream _pcmStream = new();
    private readonly List<(IntPtr HeaderPtr, GCHandle DataHandle)> _buffers = new();
    private WaveInProc? _callbackPin;
    private IntPtr _hWaveIn;
    private volatile bool _recording;

    public bool IsRecording => _recording;
    public event Action<float>? LevelChanged;

    public static int InputDeviceCount => waveInGetNumDevs();

    public void Start()
    {
        lock (_sync)
        {
            if (_recording) return;
            if (waveInGetNumDevs() <= 0)
                throw new InvalidOperationException("No Windows audio capture (microphone) devices detected.");

            _pcmStream.SetLength(0);
            var fmt = new WAVEFORMATEX
            {
                wFormatTag = WAVE_FORMAT_PCM,
                nChannels = 1,
                nSamplesPerSec = SampleRate,
                wBitsPerSample = 16,
                nBlockAlign = 2,
                nAvgBytesPerSec = SampleRate * 2,
                cbSize = 0
            };

            _callbackPin = OnWaveInCallback;
            int res = waveInOpen(out _hWaveIn, WAVE_MAPPER, ref fmt, _callbackPin, IntPtr.Zero, CALLBACK_FUNCTION);
            if (res != 0)
                throw new InvalidOperationException($"Failed to open microphone device (WinMM error {res}).");

            int hdrSize = Marshal.SizeOf<WAVEHDR>();
            for (int i = 0; i < BufferCount; i++)
            {
                byte[] buf = new byte[ChunkBytes];
                GCHandle handle = GCHandle.Alloc(buf, GCHandleType.Pinned);
                IntPtr hdrPtr = Marshal.AllocHGlobal(hdrSize);
                var hdr = new WAVEHDR
                {
                    lpData = handle.AddrOfPinnedObject(),
                    dwBufferLength = (uint)ChunkBytes
                };
                Marshal.StructureToPtr(hdr, hdrPtr, false);
                waveInPrepareHeader(_hWaveIn, hdrPtr, hdrSize);
                waveInAddBuffer(_hWaveIn, hdrPtr, hdrSize);
                _buffers.Add((hdrPtr, handle));
            }

            _recording = true;
            int startRes = waveInStart(_hWaveIn);
            if (startRes != 0)
            {
                StopAndCleanupInternal();
                throw new InvalidOperationException($"Failed to start microphone capture (WinMM error {startRes}).");
            }
        }
    }

    public float[] Stop()
    {
        byte[] raw;
        lock (_sync)
        {
            if (!_recording && _hWaveIn == IntPtr.Zero) return Array.Empty<float>();
            StopAndCleanupInternal();
            raw = _pcmStream.ToArray();
            _pcmStream.SetLength(0);
        }

        int sampleCount = raw.Length / 2;
        float[] samples = new float[sampleCount];
        for (int i = 0; i < sampleCount; i++)
        {
            short s = (short)(raw[i * 2] | (raw[i * 2 + 1] << 8));
            samples[i] = s / 32768f;
        }
        return samples;
    }

    private void OnWaveInCallback(IntPtr hwi, uint uMsg, IntPtr dwInstance, IntPtr dwParam1, IntPtr dwParam2)
    {
        if (uMsg != WIM_DATA || !_recording || dwParam1 == IntPtr.Zero) return;

        try
        {
            WAVEHDR hdr = Marshal.PtrToStructure<WAVEHDR>(dwParam1);
            int recorded = (int)hdr.dwBytesRecorded;
            if (recorded > 0 && hdr.lpData != IntPtr.Zero)
            {
                byte[] chunk = new byte[recorded];
                Marshal.Copy(hdr.lpData, chunk, 0, recorded);
                lock (_sync)
                {
                    if (_recording) _pcmStream.Write(chunk, 0, recorded);
                }

                // Compute normalized RMS VU meter level (0..1)
                double sumSq = 0;
                int count = recorded / 2;
                for (int i = 0; i < count; i++)
                {
                    short s = (short)(chunk[i * 2] | (chunk[i * 2 + 1] << 8));
                    double f = s / 32768.0;
                    sumSq += f * f;
                }
                float rms = count > 0 ? (float)Math.Sqrt(sumSq / count) : 0f;
                LevelChanged?.Invoke(Math.Clamp(rms * 3.5f, 0f, 1f));
            }

            if (_recording && _hWaveIn != IntPtr.Zero)
                waveInAddBuffer(_hWaveIn, dwParam1, Marshal.SizeOf<WAVEHDR>());
        }
        catch { }
    }

    private void StopAndCleanupInternal()
    {
        _recording = false;
        if (_hWaveIn != IntPtr.Zero)
        {
            try { waveInStop(_hWaveIn); } catch { }
            try { waveInReset(_hWaveIn); } catch { }

            int hdrSize = Marshal.SizeOf<WAVEHDR>();
            foreach (var (hdrPtr, handle) in _buffers)
            {
                try { waveInUnprepareHeader(_hWaveIn, hdrPtr, hdrSize); } catch { }
                try { Marshal.FreeHGlobal(hdrPtr); } catch { }
                if (handle.IsAllocated) handle.Free();
            }
            _buffers.Clear();

            try { waveInClose(_hWaveIn); } catch { }
            _hWaveIn = IntPtr.Zero;
        }
        LevelChanged?.Invoke(0f);
    }

    public void Dispose()
    {
        lock (_sync)
        {
            StopAndCleanupInternal();
            _pcmStream.Dispose();
        }
    }
}
