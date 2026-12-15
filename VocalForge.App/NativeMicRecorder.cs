// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.IO;
using System.Runtime.InteropServices;
using System.Threading;

namespace VocalForge.App;

/// <summary>
/// Zero-NuGet native Windows WinMM (winmm.dll) 24 kHz 16-bit mono microphone recorder
/// with real-time RMS VU meter callback for the Vocal Forge Desktop Studio.
/// Uses CALLBACK_EVENT + a dedicated reader thread so WinMM driver callbacks never
/// call waveInAddBuffer or deadlock against Stop()/waveInReset() on the UI thread.
/// </summary>
public sealed class NativeMicRecorder : IDisposable
{
    private const uint CALLBACK_EVENT = 0x00050000;
    private const uint WAVE_MAPPER = 0xFFFFFFFF;
    private const ushort WAVE_FORMAT_PCM = 1;
    private const uint WHDR_DONE = 0x00000001;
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

    [DllImport("winmm.dll")]
    private static extern int waveInGetNumDevs();

    [DllImport("winmm.dll")]
    private static extern int waveInOpen(out IntPtr phwi, uint uDeviceID, ref WAVEFORMATEX pwfx, IntPtr dwCallback, IntPtr dwInstance, uint fdwOpen);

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

    private readonly object _lifecycleLock = new();
    private readonly object _pcmLock = new();
    private readonly MemoryStream _pcmStream = new();
    private readonly List<(IntPtr HeaderPtr, GCHandle DataHandle, byte[] Buffer)> _buffers = new();
    private AutoResetEvent? _bufferEvent;
    private Thread? _captureThread;
    private IntPtr _hWaveIn;
    private volatile bool _recording;
    private bool _disposed;

    public bool IsRecording => _recording;
    public event Action<float>? LevelChanged;

    public static int InputDeviceCount => waveInGetNumDevs();

    public void Start()
    {
        lock (_lifecycleLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_recording) return;
            if (waveInGetNumDevs() <= 0)
                throw new InvalidOperationException("No Windows audio capture (microphone) devices detected.");

            lock (_pcmLock) _pcmStream.SetLength(0);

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

            _bufferEvent?.Dispose();
            _bufferEvent = new AutoResetEvent(false);
            IntPtr eventHandle = _bufferEvent.SafeWaitHandle.DangerousGetHandle();

            int res = waveInOpen(out _hWaveIn, WAVE_MAPPER, ref fmt, eventHandle, IntPtr.Zero, CALLBACK_EVENT);
            if (res != 0)
            {
                _bufferEvent.Dispose();
                _bufferEvent = null;
                throw new InvalidOperationException($"Failed to open microphone device (WinMM error {res}).");
            }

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
                _buffers.Add((hdrPtr, handle, buf));
            }

            _recording = true;
            _captureThread = new Thread(CaptureLoop)
            {
                IsBackground = true,
                Name = "VocalForge-WinMM-Capture"
            };
            _captureThread.Start();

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
        lock (_lifecycleLock)
        {
            if (!_recording && _hWaveIn == IntPtr.Zero) return Array.Empty<float>();
            StopAndCleanupInternal();
            lock (_pcmLock)
            {
                raw = _pcmStream.ToArray();
                _pcmStream.SetLength(0);
            }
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

    private void CaptureLoop()
    {
        int hdrSize = Marshal.SizeOf<WAVEHDR>();
        var evt = _bufferEvent;
        while (_recording && evt != null)
        {
            evt.WaitOne(100);
            DrainCompletedBuffers(hdrSize, requeue: _recording);
        }
        DrainCompletedBuffers(hdrSize, requeue: false);
    }

    private void DrainCompletedBuffers(int hdrSize, bool requeue)
    {
        IntPtr hwi = _hWaveIn;
        if (hwi == IntPtr.Zero) return;

        for (int i = 0; i < _buffers.Count; i++)
        {
            var (hdrPtr, _, buf) = _buffers[i];
            WAVEHDR hdr = Marshal.PtrToStructure<WAVEHDR>(hdrPtr);
            if ((hdr.dwFlags & WHDR_DONE) == 0) continue;

            int recorded = (int)Math.Min(hdr.dwBytesRecorded, (uint)buf.Length);
            if (recorded > 0)
            {
                lock (_pcmLock)
                {
                    if (!_disposed) _pcmStream.Write(buf, 0, recorded);
                }

                double sumSq = 0;
                int count = recorded / 2;
                for (int s = 0; s < count; s++)
                {
                    short sample = (short)(buf[s * 2] | (buf[s * 2 + 1] << 8));
                    double f = sample / 32768.0;
                    sumSq += f * f;
                }
                float rms = count > 0 ? (float)Math.Sqrt(sumSq / count) : 0f;
                LevelChanged?.Invoke(Math.Clamp(rms * 3.5f, 0f, 1f));
            }

            if (requeue && _recording && _hWaveIn != IntPtr.Zero)
            {
                hdr.dwBytesRecorded = 0;
                hdr.dwFlags &= ~WHDR_DONE;
                Marshal.StructureToPtr(hdr, hdrPtr, false);
                waveInAddBuffer(hwi, hdrPtr, hdrSize);
            }
        }
    }

    private void StopAndCleanupInternal()
    {
        _recording = false;
        IntPtr hwi = _hWaveIn;
        if (hwi != IntPtr.Zero)
        {
            try { waveInStop(hwi); } catch { }
            try { waveInReset(hwi); } catch { }
        }
        try { _bufferEvent?.Set(); } catch { }

        var thread = _captureThread;
        _captureThread = null;
        if (thread != null && thread.IsAlive && thread != Thread.CurrentThread)
        {
            try { thread.Join(1500); } catch { }
        }

        if (hwi != IntPtr.Zero)
        {
            int hdrSize = Marshal.SizeOf<WAVEHDR>();
            foreach (var (hdrPtr, handle, _) in _buffers)
            {
                try { waveInUnprepareHeader(hwi, hdrPtr, hdrSize); } catch { }
                try { Marshal.FreeHGlobal(hdrPtr); } catch { }
                if (handle.IsAllocated) handle.Free();
            }
            _buffers.Clear();

            try { waveInClose(hwi); } catch { }
            _hWaveIn = IntPtr.Zero;
        }

        try { _bufferEvent?.Dispose(); } catch { }
        _bufferEvent = null;
        LevelChanged?.Invoke(0f);
    }

    public void Dispose()
    {
        lock (_lifecycleLock)
        {
            if (_disposed) return;
            _disposed = true;
            StopAndCleanupInternal();
            lock (_pcmLock) _pcmStream.Dispose();
        }
    }
}
