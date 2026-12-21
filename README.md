# Checkmate

A native chess GUI for Linux and Windows, with Stockfish play, Stockfish duels, PGN analysis, FEN loading, move labels, and per-player accuracy. The board and move-analysis logic are separate from the egui interface.

## Run locally

Install Rust and run:

```sh
cargo run --release
```

Stockfish is embedded in release builds. For local builds without the engine, use **Select custom Stockfish** and choose a Stockfish executable. Quick uses depth 12 for analysis and about 300 ms per engine move; Deep uses depth 22 and about 2 seconds per move.

## PGN review

Paste a PGN or open a `.pgn` file in PGN analysis. Use the move list or left/right arrow keys to step through the game. The analysis labels and accuracy are approximate; their tuning constants are in `src/analysis.rs`.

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

## Stockfish

Stockfish 19 is bundled in release binaries and is licensed under GPLv3. Stockfish is developed by the Stockfish authors: <https://github.com/official-stockfish/Stockfish>. The included opening data comes from the CC0 lichess-org/chess-openings project.
