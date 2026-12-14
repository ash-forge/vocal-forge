// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

namespace VocalForge.Launcher;

/// <summary>
/// Unified root entrypoint:
/// - `dotnet run`               -> Launches WPF Desktop Studio on Windows (or CLI help on Linux/macOS)
/// - `dotnet run -- ui`         -> Explicitly launches WPF Desktop Studio on Windows
/// - `dotnet run -- test`       -> Runs full Vocal Forge binary/DSP/math test suite
/// - `dotnet run -- <command>`  -> Delegates to VocalForge.Core CLI
/// </summary>
internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        if (args.Length == 0)
        {
#if VOCALFORGE_WINDOWS_UI
            return LaunchWpfStudio();
#else
            return VocalForge.Core.Program.Main(["--help"]);
#endif
        }

        string cmd = args[0].ToLowerInvariant();
        return cmd switch
        {
            "ui" or "gui" or "app" or "studio" or "workbench" => LaunchUiOrNotify(),
            "test" or "tests" => VocalForge.Tests.TestRunner.Main(),
            _ => VocalForge.Core.Program.Main(args)
        };
    }

    private static int LaunchUiOrNotify()
    {
#if VOCALFORGE_WINDOWS_UI
        return LaunchWpfStudio();
#else
        Console.Error.WriteLine("The Vocal Forge WPF Desktop Studio requires Windows. Use `vocal-forge serve` for the Headless Web Studio on Linux/macOS.");
        return 1;
#endif
    }

#if VOCALFORGE_WINDOWS_UI
    private static int LaunchWpfStudio()
    {
        var app = new System.Windows.Application
        {
            ShutdownMode = System.Windows.ShutdownMode.OnMainWindowClose
        };
        app.DispatcherUnhandledException += (_, e) =>
        {
            System.Windows.MessageBox.Show(
                $"Vocal Forge caught an unexpected error:\n\n{e.Exception.Message}",
                "Vocal Forge",
                System.Windows.MessageBoxButton.OK,
                System.Windows.MessageBoxImage.Warning);
            e.Handled = true;
        };
        var window = new VocalForge.App.MainWindow();
        app.Run(window);
        return 0;
    }
#endif
}
