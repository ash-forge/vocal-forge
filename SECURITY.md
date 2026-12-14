# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **Vocal Forge** (`vocal-forge`), please report it privately to **Daniel Elliott / Barrer Software** via GitHub Security Advisories or direct maintainer contact rather than opening a public issue.

## Security Architecture

- **Loopback-First Binding**: `vocal-forge serve` binds `127.0.0.1:18940` by default. When binding a non-loopback address, supply `--api-key <secret>` to enforce constant-time (`CryptographicOperations.FixedTimeEquals`) Bearer / `X-API-Key` authentication on all `/api/*` and `/v1/*` endpoints.
- **Bounded HTTP Parsing & Opaque Audio Store**: The embedded HTTP/1.1 server enforces strict header (`64 KB`), body (`32 MB`), and request timeout (`25s`) limits, emits `X-Content-Type-Options: nosniff` and `X-Frame-Options: DENY`, and serves generated/uploaded clips exclusively through bounded opaque in-memory tokens (never raw filesystem paths).
- **Zero External Dependencies**: Core DSP, WAV decoding, G2P, Flow-Matching training, checkpoint inspection, and HTTP serving use only the `.NET 10` Base Class Library, eliminating third-party supply-chain risk.
