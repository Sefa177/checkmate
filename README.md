# Checkmate

**Language:** [🇬🇧 English](README.md) · [🇹🇷 Türkçe](README.tr.md)

![Version](https://img.shields.io/badge/Checkmate-v4.10.0-2f6feb?style=for-the-badge)
![Rust](https://img.shields.io/badge/Rust-2021-dea584?style=for-the-badge&logo=rust)
![SIMD](https://img.shields.io/badge/NASM-AVX1%2FFMA3-6f42c1?style=for-the-badge)
![Platforms](https://img.shields.io/badge/Linux%20%7C%20Windows%20%7C%20Android%20APK-1f883d?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-70%2F70%20Passing-0e8a16?style=for-the-badge)
![License](https://img.shields.io/badge/License-GPLv3-blue?style=for-the-badge)

A native, offline-first chess GUI built in Rust + egui: embedded Stockfish 19 play and duels, CAPS2 game review, a neural move classifier, an on-device Transformer coach, and full PGN/FEN analysis — on Linux, Windows, and Android.

## Downloads

Prebuilt binaries are published on the [Releases](https://github.com/Sefa177/checkmate/releases) page (v4.10.0):

| Platform | Direct download |
| --- | --- |
| Linux x86_64 | [`Checkmate-linux-x64`](https://github.com/Sefa177/checkmate/releases/download/v4.10.0/Checkmate-linux-x64) |
| Windows x64 | [`Checkmate-windows-x64.exe`](https://github.com/Sefa177/checkmate/releases/download/v4.10.0/Checkmate-windows-x64.exe) |
| Android arm64 | [`Checkmate-android-arm64.apk`](https://github.com/Sefa177/checkmate/releases/download/v4.10.0/Checkmate-android-arm64.apk) |

Stockfish 19 is bundled in every release build; custom engines can also be selected in the GUI.

## Highlights of v4.10.0

### 1. Embedded Stockfish 19 & CAPS2 Analysis

Play against the engine, run Stockfish-vs-Stockfish duels, or annotate an imported game with the CAPS2 review pipeline:

- **Quick / Balanced / Deep / Extra** analysis speeds for trading depth against responsiveness — the 4th **Extra** mode runs a deeper `depth 24`, `2000 ms`, **`5-line MultiPV`** search while preserving calibrated CAPS2 scoring.
- **Accuracy%** and **Est. rating** summaries for both sides, plus class distribution and per-move evaluation bars.
- **Crushing / mate-net calibration:** in positions at `±600 cp` or better (including forced mates), the win-percentage curve saturates — so a non-best move that spends a tempo without shortening mate, or concedes `≥ 15 cp`, is graded `✓ Excellent` instead of piling up as `★ Best`. Larger concessions (`≥ 110 cp` or delaying mate by more than two plies) step down to `Good`, keeping the Best/Excellent distribution in line with Chess.com reviews.

### 2. GM/IM-Trained FP16 Neural Classifier & NASM `AVX1/FMA3` Kernels

- Ten annotated move-quality classes — led by `!! Brilliant`, `! Great`, `★ Best`, `✓ Excellent`, `Good`, `Inaccuracy`, `Miss`, `Mistake`, `?? Blunder` — with Book and Tricky context tags.
- A compact FP16 neural classifier (`data/classifier.bin`) trained on GM/IM games combined with deterministic CAPS2 rules.
- Hand-written NASM `AVX1/FMA3` kernels (`asm/kernels.asm`) accelerate matrix and vector math on Linux x86_64, with an automatic pure-Rust fallback (`src/kernels.rs`) on Windows and Android.

### 3. Offline `hybrid-llm` Chess Coach & Paul Morphy Portrait

- A 462 KB embedded Transformer (`data/coach_weights.bin`) with **RoPE**, **RMSNorm**, **SwiGLU**, and **KV-Cache** generates contextual commentary entirely on-device — no API keys, no network calls.
- A hybrid rule/LLM decoder reacts to the position with dynamic **reaction intensity** (`CoachContext`), so quiet positional moves and dramatic sacrifices get appropriately different tones.
- A concrete tactical motif engine (`src/motifs.rs`) detects **forks**, **pins**, and **discovered attacks/checks**, explains the opponent's best-reply tactical threats on mistakes and blunders, uses varied phrasing, and delivers bilingual **English / Turkish** Coach commentary.
- Ships with a Paul Morphy portrait (`assets/coach.png`); drop your own `coach.png` (or `coach.jpg`) next to the executable or into `~/.config/checkmate/` to customize the coach avatar.

### 4. Player Bars, ELO & Per-Move Digital Clocks (`[%clk ...]`)

- Compact player strips above and below the board show PGN `White` / `Black` names and `WhiteElo` / `BlackElo` ratings, falling back to localized side names.
- Per-ply remaining time is read from `[%clk H:MM:SS]` / `[%clk M:SS.d]` comments (with `TimeControl` and previous-own-move carry-over), displayed as a digital clock box for the selected ply with a subtle active-player highlight.
- The bars swap instantly with **Flip board / Tahtayı Çevir**, and clock boxes are hidden cleanly for PGNs without clock data.

### 5. Instant `EN / TR` GUI Toggle & Cburnett Pieces

- Switch between English and Turkish UI labels on the fly — no restart required.
- Embedded Cburnett chess piece artwork (`assets/pieces/`) with clean light/dark square contrast.

### 6. Build from Source & Architecture Overview

```sh
cargo build --release
cargo run --release
cargo test
```

| Area | Location |
| --- | --- |
| Engine UCI worker & Stockfish staging | `src/engine.rs` |
| CAPS2 evaluation, accuracy & move classification | `src/analysis.rs` |
| FP16 neural classifier & SIMD kernels | `src/nn_classifier.rs`, `src/kernels.rs`, `asm/kernels.asm` |
| Offline Transformer coach & training corpus | `src/coach_llm.rs`, `src/coach_llm/train.rs`, `examples/train_coach.rs` |
| Positional & tactical motif engine (forks, pins, discovered attacks/checks) | `src/motifs.rs` |
| PGN/FEN parsing, clocks & export | `src/pgn.rs`, `src/board.rs` |
| egui interface, localization & dialogs | `src/ui.rs` |
| Embedded weights, openings & assets | `data/`, `assets/` |
| Dataset & classifier training tools | `scripts/`, `examples/gen_dataset.rs` |
| Multi-platform release builds | `.github/workflows/release.yml` |

## PGN review

Paste a PGN or open a `.pgn` file in PGN analysis, then step through moves with the move list or the left/right arrow keys. Headers, ELO ratings, `[%clk]` clocks, FEN setups, and annotations are preserved in the view; review constants live in `src/analysis.rs`.

## Android signing for releases

The Android release workflow uses a temporary debug key if no signing secrets are configured. For a persistent signing key, create a keystore locally (do not commit it):

```sh
keytool -genkeypair -v -keystore checkmate-release.keystore \
  -storepass YOUR_KEYSTORE_PASSWORD -keypass YOUR_KEYSTORE_PASSWORD \
  -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000
```

In the repository, open **Settings → Secrets and variables → Actions → New repository secret** and add:

- `ANDROID_KEYSTORE_BASE64`: output of `base64 -w0 checkmate-release.keystore` (on macOS, use `base64 < checkmate-release.keystore | tr -d '\n'`).
- `ANDROID_KEYSTORE_PASSWORD`: the keystore password.

Never commit the keystore. Releases built with the fallback debug key cannot be updated in place by builds signed with another key.

## Credits & License

- Stockfish 19 is bundled in release binaries and licensed under GPLv3; developed by the Stockfish authors: <https://github.com/official-stockfish/Stockfish>.
- Opening data is derived from the CC0 [lichess-org/chess-openings](https://github.com/lichess-org/chess-openings) project.
- Chess piece artwork is the Cburnett set (GPLv2 / LGPLv2.1).
