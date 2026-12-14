# Contributing to Vocal Forge

Thank you for contributing to **Vocal Forge**!

## Core Engineering Axioms

1. **Zero NuGet Dependencies**: Keep `VocalForge.Core`, `VocalForge.App`, and `VocalForge.Tests` 100% pure `.NET 10` Base Class Library.
2. **Release Cleanliness**: All changes must build with **0 warnings and 0 errors** in `-c Release` and pass every check in `dotnet run -c Release -- test`.
3. **Cross-Platform Core**: `VocalForge.Core` and `VocalForge.Tests` must run identically on Windows, Linux, and macOS. Windows-specific WPF UI stays cleanly isolated in `VocalForge.App`.
4. **License Compliance**: Every new source file must include the Barrer Software SPDX header (`AGPL-3.0-only OR LicenseRef-VocalForge-Commercial`).
