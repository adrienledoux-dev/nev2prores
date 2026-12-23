# R3D SDK spike: decoding camera N-RAW

Research as of 23 December 2026. No code was written and the SDK was not downloaded.

**Recommendation: go, with two conditions.** RED confirms in writing that the terms below cover this app, and a real Z8 clip decodes correctly in a test build.

## What was and wasn't checked

| Source | How it was read |
| :-- | :-- |
| RED licence and download pages | Through search results only; the site is blocked from the development container. **Read the original before accepting it.** |
| [`r3d-rs`](https://github.com/AdrianEddy/r3d-rs) 0.1.0, Rust bindings for SDK 9.2.1 | Source code read directly |
| SDK headers and binaries, `Nikon N-RAW.txt` | Not seen |
| Decoding speed and picture quality | Not measured; no reliable figures found |

## SDK

- The current release is [9.2.1](https://www.reddigitalcinema.com/download/r3d-sdk) (15 June 2026). A 9.3.0 beta is listed separately.
- The 9.2 release notes list Nikon N-RAW (`.NEV`) support.
- `r3d-rs` builds for macOS from `Lib/mac64` and loads `RED*.dylib` at run time. Whether these are arm64 has to be checked in the download, although [Adobe](https://community.adobe.com/t5/premiere-pro-beta-discussions/now-in-beta-red-r3d-ne-support/m-p/15552083) limits its own N-RAW support on Mac to Apple silicon.

## Licence

From the [R3D SDK License Agreement](https://www.reddigitalcinema.com/legal/red-r3d-sdk-license-agreement), as reported by search:

- The licence is royalty-free, non-exclusive and non-transferable.
- The **redistributable dynamic libraries may ship inside an application**, unmodified, in a private folder that only the application uses.
- The application needs an end-user licence with set terms, including a ban on reverse engineering, and a copyright notice. RED's name can't be used in marketing without permission.
- Headers, documentation and the static library can't be redistributed.

What this means here:

- The source stays Apache-2.0. No RED file goes into git.
- The downloadable app would carry an extra licence for the RED component.
- Contributors can build without the SDK. The feature stays off by default.

Questions for RED:

1. May a free, open-source app that accepts donations ship the dynamic libraries in its download?
2. May the released binary link the static library?
3. Does code-signing the dynamic libraries with our Developer ID count as modifying them?
4. May the app export ProRes from N-RAW, and may it say "decodes N-RAW using the RED SDK"?

## API

As exposed by `r3d-rs`:

| Need | Available |
| :-- | :-- |
| Output | RGB, already demosaiced: 16-bit integer, or 16-bit half float (always linear). No Bayer output found |
| Colour | Includes Rec. 2020 primaries and a linear curve. No N-Log curve found |
| Frame access | Any frame by number; full, half and smaller sizes |
| Adjustments | Kelvin, tint, ISO and exposure |
| GPU | Metal debayer. GPU decompression doesn't support N-RAW, so that step runs on the CPU |

## Fit with nev2prores

`TicoRawDecoder` returns Bayer samples and the existing plugin function does the same, so neither fits. A second path is needed:

1. The SDK returns linear Rec. 2020 half-float RGB.
2. White balance and exposure are set in the SDK, so they aren't applied twice.
3. Our Metal shader skips demosaicing and applies N-Log and the optional LUT.
4. ProRes encoding, audio, timecode, FCPXML and the MCP tools stay as they are.

`r3d-rs` (MIT or Apache-2.0) could replace a hand-written C++ shim. It is at version 0.1, so pin it and review it first.

## Alternatives

| Option | Verdict |
| :-- | :-- |
| Ship RED's libraries in the app | Best experience, if RED agrees |
| User installs the SDK, the app loads it | Fallback, but poor for non-developers |
| [intoPIX FastTicoRAW SDK](https://www.intopix.com/fasttico-raw-cpu-gpu-sdks) | Returns to the Bayer path, but needs a commercial agreement; price not published |
| Write our own decoder | No: patented, and against this project's rules |

## Next step

If approved: accept RED's licence, build the `r3d-sdk` feature, and compare frames of a real Z8 clip with its proxy. Measure speed at full and half size before announcing support.
