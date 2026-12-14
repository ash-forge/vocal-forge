// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Runtime.InteropServices;
using System.Text;

namespace VocalForge.Core;

/// <summary>
/// 100% zero-NuGet, zero-Python native ONNX Runtime C-API (v1.17–1.20+) loader and inference session
/// using NativeLibrary.Load and direct unmanaged function-pointer dispatch against OrtGetApiBase().
/// </summary>
public sealed unsafe class NativeOnnxRuntime : IDisposable
{
    private const uint OrtApiVersion = 17; // ABI-stable across ONNX Runtime 1.17 through 1.20+
    private const int OrtLoggingLevelWarning = 2;
    private const int OrtEnableAll = 99;
    private const int OrtArenaAllocator = 1;
    private const int OrtMemTypeDefault = 0;
    private const int OnnxTypeFloat = 1;
    private const int OnnxTypeInt64 = 7;

    // Verified zero-based function pointer slot indices from official onnxruntime_c_api.h
    private const int SlotGetErrorMessage = 2;
    private const int SlotCreateEnv = 3;
    private const int SlotCreateSession = 7;
    private const int SlotRun = 9;
    private const int SlotCreateSessionOptions = 10;
    private const int SlotSetGraphOptLevel = 23;
    private const int SlotSetIntraOpThreads = 24;
    private const int SlotSessionGetInputCount = 30;
    private const int SlotSessionGetOutputCount = 31;
    private const int SlotSessionGetInputName = 36;
    private const int SlotSessionGetOutputName = 37;
    private const int SlotCreateTensorWithData = 49;
    private const int SlotGetTensorMutableData = 51;
    private const int SlotGetTensorShapeElementCount = 64;
    private const int SlotGetTensorTypeAndShape = 65;
    private const int SlotCreateCpuMemoryInfo = 69;
    private const int SlotAllocatorFree = 76;
    private const int SlotGetAllocatorWithDefaultOptions = 78;
    private const int SlotReleaseEnv = 92;
    private const int SlotReleaseStatus = 93;
    private const int SlotReleaseMemoryInfo = 94;
    private const int SlotReleaseSession = 95;
    private const int SlotReleaseValue = 96;
    private const int SlotReleaseTensorTypeAndShapeInfo = 99;
    private const int SlotReleaseSessionOptions = 100;

    private readonly IntPtr _libHandle;
    private readonly IntPtr* _api;
    private IntPtr _env;
    private IntPtr _sessionOptions;
    private IntPtr _session;
    private IntPtr _memInfo;
    private readonly object _runLock = new();
    private bool _disposed;

    public string RuntimeVersion { get; }
    public string[] InputNames { get; }
    public string[] OutputNames { get; }

    public NativeOnnxRuntime(string ortLibraryPath, string onnxModelPath, int intraOpThreads = 0)
    {
        if (!File.Exists(ortLibraryPath))
            throw new FileNotFoundException("ONNX Runtime native library not found.", ortLibraryPath);
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException("ONNX model file not found.", onnxModelPath);

        _libHandle = NativeLibrary.Load(ortLibraryPath);
        try
        {
            IntPtr getApiBasePtr = NativeLibrary.GetExport(_libHandle, "OrtGetApiBase");
            var getApiBase = (delegate* unmanaged<IntPtr>)getApiBasePtr;
            IntPtr* apiBase = (IntPtr*)getApiBase();
            if (apiBase == null)
                throw new InvalidOperationException("OrtGetApiBase() returned null.");

            var getApi = (delegate* unmanaged<uint, IntPtr>)apiBase[0];
            var getVer = (delegate* unmanaged<IntPtr>)apiBase[1];
            RuntimeVersion = Marshal.PtrToStringUTF8(getVer()) ?? "unknown";

            _api = (IntPtr*)getApi(OrtApiVersion);
            if (_api == null)
                throw new InvalidOperationException($"ONNX Runtime does not support API v{OrtApiVersion} (runtime={RuntimeVersion}).");

            IntPtr logId = Marshal.StringToCoTaskMemUTF8("VocalForge");
            try
            {
                var createEnv = (delegate* unmanaged<int, IntPtr, IntPtr*, IntPtr>)_api[SlotCreateEnv];
                fixed (IntPtr* pEnv = &_env)
                    CheckStatus(createEnv(OrtLoggingLevelWarning, logId, pEnv));
            }
            finally { Marshal.FreeCoTaskMem(logId); }

            var createOpts = (delegate* unmanaged<IntPtr*, IntPtr>)_api[SlotCreateSessionOptions];
            fixed (IntPtr* pOpts = &_sessionOptions)
                CheckStatus(createOpts(pOpts));

            int threads = intraOpThreads > 0 ? intraOpThreads : Math.Clamp(Environment.ProcessorCount / 2, 2, 8);
            var setThreads = (delegate* unmanaged<IntPtr, int, IntPtr>)_api[SlotSetIntraOpThreads];
            CheckStatus(setThreads(_sessionOptions, threads));

            var setOpt = (delegate* unmanaged<IntPtr, int, IntPtr>)_api[SlotSetGraphOptLevel];
            CheckStatus(setOpt(_sessionOptions, OrtEnableAll));

            IntPtr pathPtr = RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
                ? Marshal.StringToHGlobalUni(onnxModelPath)
                : Marshal.StringToCoTaskMemUTF8(onnxModelPath);
            try
            {
                var createSess = (delegate* unmanaged<IntPtr, IntPtr, IntPtr, IntPtr*, IntPtr>)_api[SlotCreateSession];
                fixed (IntPtr* pSess = &_session)
                    CheckStatus(createSess(_env, pathPtr, _sessionOptions, pSess));
            }
            finally
            {
                if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows)) Marshal.FreeHGlobal(pathPtr);
                else Marshal.FreeCoTaskMem(pathPtr);
            }

            var createMem = (delegate* unmanaged<int, int, IntPtr*, IntPtr>)_api[SlotCreateCpuMemoryInfo];
            fixed (IntPtr* pMem = &_memInfo)
                CheckStatus(createMem(OrtArenaAllocator, OrtMemTypeDefault, pMem));

            InputNames = QueryIoNames(isInput: true);
            OutputNames = QueryIoNames(isInput: false);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private string[] QueryIoNames(bool isInput)
    {
        var getAlloc = (delegate* unmanaged<IntPtr*, IntPtr>)_api[SlotGetAllocatorWithDefaultOptions];
        IntPtr alloc = IntPtr.Zero;
        CheckStatus(getAlloc(&alloc));

        nuint count = 0;
        var getCount = (delegate* unmanaged<IntPtr, nuint*, IntPtr>)_api[isInput ? SlotSessionGetInputCount : SlotSessionGetOutputCount];
        CheckStatus(getCount(_session, &count));

        var getName = (delegate* unmanaged<IntPtr, nuint, IntPtr, IntPtr*, IntPtr>)_api[isInput ? SlotSessionGetInputName : SlotSessionGetOutputName];
        var freeAlloc = (delegate* unmanaged<IntPtr, IntPtr, IntPtr>)_api[SlotAllocatorFree];

        string[] names = new string[(int)count];
        for (nuint i = 0; i < count; i++)
        {
            IntPtr namePtr = IntPtr.Zero;
            CheckStatus(getName(_session, i, alloc, &namePtr));
            try
            {
                names[(int)i] = Marshal.PtrToStringUTF8(namePtr) ?? "";
            }
            finally
            {
                if (namePtr != IntPtr.Zero)
                    CheckStatus(freeAlloc(alloc, namePtr));
            }
        }
        return names;
    }

    /// <summary>
    /// Runs Kokoro-82M inference: (int64[1, N] tokens, float32[1, 256] style, float32[1] speed) -> float32[] audio.
    /// Automatically matches input/output tensor names from the loaded ONNX graph.
    /// </summary>
    public float[] RunKokoro(long[] tokens, float[] style256, float speed)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (style256.Length != 256)
            throw new ArgumentException("Kokoro style embedding must contain exactly 256 floats.", nameof(style256));

        string tokName = InputNames.FirstOrDefault(n => n.Contains("token", StringComparison.OrdinalIgnoreCase) || n.Contains("input_ids", StringComparison.OrdinalIgnoreCase))
            ?? (InputNames.Length > 0 ? InputNames[0] : "tokens");
        string styleName = InputNames.FirstOrDefault(n => n.Contains("style", StringComparison.OrdinalIgnoreCase))
            ?? (InputNames.Length > 1 ? InputNames[1] : "style");
        string speedName = InputNames.FirstOrDefault(n => n.Contains("speed", StringComparison.OrdinalIgnoreCase))
            ?? (InputNames.Length > 2 ? InputNames[2] : "speed");
        string outName = OutputNames.FirstOrDefault(n => n.Contains("audio", StringComparison.OrdinalIgnoreCase) || n.Contains("wave", StringComparison.OrdinalIgnoreCase))
            ?? (OutputNames.Length > 0 ? OutputNames[0] : "audio");

        float[] speedArr = [Math.Clamp(speed, 0.5f, 2.0f)];
        long[] tokShape = [1L, tokens.Length];
        long[] styleShape = [1L, 256L];
        long[] speedShape = [1L];

        lock (_runLock)
        {
            IntPtr vTok = IntPtr.Zero, vStyle = IntPtr.Zero, vSpeed = IntPtr.Zero, vOut = IntPtr.Zero;
            IntPtr pNameTok = Marshal.StringToCoTaskMemUTF8(tokName);
            IntPtr pNameStyle = Marshal.StringToCoTaskMemUTF8(styleName);
            IntPtr pNameSpeed = Marshal.StringToCoTaskMemUTF8(speedName);
            IntPtr pNameOut = Marshal.StringToCoTaskMemUTF8(outName);

            try
            {
                var createTensor = (delegate* unmanaged<IntPtr, IntPtr, nuint, long*, nuint, int, IntPtr*, IntPtr>)_api[SlotCreateTensorWithData];
                var runFn = (delegate* unmanaged<IntPtr, IntPtr, IntPtr*, IntPtr*, nuint, IntPtr*, nuint, IntPtr*, IntPtr>)_api[SlotRun];
                var getShape = (delegate* unmanaged<IntPtr, IntPtr*, IntPtr>)_api[SlotGetTensorTypeAndShape];
                var getElemCount = (delegate* unmanaged<IntPtr, nuint*, IntPtr>)_api[SlotGetTensorShapeElementCount];
                var getData = (delegate* unmanaged<IntPtr, IntPtr*, IntPtr>)_api[SlotGetTensorMutableData];
                var relShape = (delegate* unmanaged<IntPtr, void>)_api[SlotReleaseTensorTypeAndShapeInfo];

                fixed (long* pTok = tokens)
                fixed (float* pStyle = style256)
                fixed (float* pSpeed = speedArr)
                fixed (long* pTokShape = tokShape)
                fixed (long* pStyleShape = styleShape)
                fixed (long* pSpeedShape = speedShape)
                {
                    CheckStatus(createTensor(_memInfo, (IntPtr)pTok, (nuint)(tokens.Length * sizeof(long)), pTokShape, 2, OnnxTypeInt64, &vTok));
                    CheckStatus(createTensor(_memInfo, (IntPtr)pStyle, (nuint)(style256.Length * sizeof(float)), pStyleShape, 2, OnnxTypeFloat, &vStyle));
                    CheckStatus(createTensor(_memInfo, (IntPtr)pSpeed, (nuint)sizeof(float), pSpeedShape, 1, OnnxTypeFloat, &vSpeed));

                    IntPtr* inNames = stackalloc IntPtr[3];
                    inNames[0] = pNameTok;
                    inNames[1] = pNameStyle;
                    inNames[2] = pNameSpeed;

                    IntPtr* inVals = stackalloc IntPtr[3];
                    inVals[0] = vTok;
                    inVals[1] = vStyle;
                    inVals[2] = vSpeed;

                    IntPtr* outNames = stackalloc IntPtr[1];
                    outNames[0] = pNameOut;

                    CheckStatus(runFn(_session, IntPtr.Zero, inNames, inVals, 3, outNames, 1, &vOut));
                }

                IntPtr shapeInfo = IntPtr.Zero;
                CheckStatus(getShape(vOut, &shapeInfo));
                nuint elemCount = 0;
                try
                {
                    CheckStatus(getElemCount(shapeInfo, &elemCount));
                }
                finally
                {
                    if (shapeInfo != IntPtr.Zero) relShape(shapeInfo);
                }

                IntPtr outDataPtr = IntPtr.Zero;
                CheckStatus(getData(vOut, &outDataPtr));

                int count = checked((int)elemCount);
                float[] audio = new float[count];
                if (count > 0)
                    new ReadOnlySpan<float>((void*)outDataPtr, count).CopyTo(audio);
                return audio;
            }
            finally
            {
                var relVal = (delegate* unmanaged<IntPtr, void>)_api[SlotReleaseValue];
                if (vOut != IntPtr.Zero) relVal(vOut);
                if (vSpeed != IntPtr.Zero) relVal(vSpeed);
                if (vStyle != IntPtr.Zero) relVal(vStyle);
                if (vTok != IntPtr.Zero) relVal(vTok);

                Marshal.FreeCoTaskMem(pNameOut);
                Marshal.FreeCoTaskMem(pNameSpeed);
                Marshal.FreeCoTaskMem(pNameStyle);
                Marshal.FreeCoTaskMem(pNameTok);
            }
        }
    }

    private void CheckStatus(IntPtr status)
    {
        if (status == IntPtr.Zero) return;
        var getMsg = (delegate* unmanaged<IntPtr, IntPtr>)_api[SlotGetErrorMessage];
        var relStatus = (delegate* unmanaged<IntPtr, void>)_api[SlotReleaseStatus];
        string msg = Marshal.PtrToStringUTF8(getMsg(status)) ?? "Unknown ONNX Runtime error";
        relStatus(status);
        throw new InvalidOperationException($"ONNX Runtime error: {msg}");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_api != null)
        {
            if (_memInfo != IntPtr.Zero) { ((delegate* unmanaged<IntPtr, void>)_api[SlotReleaseMemoryInfo])(_memInfo); _memInfo = IntPtr.Zero; }
            if (_session != IntPtr.Zero) { ((delegate* unmanaged<IntPtr, void>)_api[SlotReleaseSession])(_session); _session = IntPtr.Zero; }
            if (_sessionOptions != IntPtr.Zero) { ((delegate* unmanaged<IntPtr, void>)_api[SlotReleaseSessionOptions])(_sessionOptions); _sessionOptions = IntPtr.Zero; }
            if (_env != IntPtr.Zero) { ((delegate* unmanaged<IntPtr, void>)_api[SlotReleaseEnv])(_env); _env = IntPtr.Zero; }
        }
        if (_libHandle != IntPtr.Zero)
            NativeLibrary.Free(_libHandle);
    }
}
