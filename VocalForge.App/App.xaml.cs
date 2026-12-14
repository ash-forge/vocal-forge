// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial

using System.Windows;

namespace VocalForge.App;

public partial class App : Application
{
    public App()
    {
        DispatcherUnhandledException += (_, e) =>
        {
            Exception root = e.Exception;
            while (root.InnerException != null) root = root.InnerException;
            MessageBox.Show(
                $"Vocal Forge caught an unexpected error:\n\n{root.Message}",
                "Vocal Forge Studio",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            e.Handled = true;
        };
    }
}
