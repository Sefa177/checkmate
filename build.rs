use std::{env, fs, path::Path, process::Command};

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_os != "android" {
        let out = Path::new(&env::var_os("OUT_DIR").expect("OUT_DIR is set")).join("stockfish.bin");
        let bundled = if target_os == "windows" {
            Path::new("assets/stockfish.exe")
        } else {
            Path::new("assets/stockfish")
        };
        println!("cargo:rerun-if-changed={}", bundled.display());
        match fs::copy(bundled, &out) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::write(&out, []).expect("create empty local Stockfish placeholder");
            }
            Err(error) => panic!("cannot read {}: {error}", bundled.display()),
        }
    }

    println!("cargo:rerun-if-changed=data/openings");
    build_openings();
    build_nasm_kernels(&target_os, &target_arch);
}

fn build_nasm_kernels(target_os: &str, target_arch: &str) {
    println!("cargo:rustc-check-cfg=cfg(has_nasm_kernels)");
    println!("cargo:rerun-if-changed=asm/kernels.asm");
    println!("cargo:rerun-if-env-changed=PATH");
    if target_os != "linux" || target_arch != "x86_64" {
        return;
    }

    let out_dir = env::var_os("OUT_DIR").expect("OUT_DIR is set");
    let out = Path::new(&out_dir);
    let object = out.join("kernels.o");
    let archive = out.join("libkernels.a");
    let assembled = Command::new("nasm")
        .args(["-f", "elf64", "asm/kernels.asm", "-o"])
        .arg(&object)
        .status();
    match assembled {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => panic!("cannot run nasm: {error}"),
        Ok(status) if !status.success() => panic!("nasm failed to assemble asm/kernels.asm"),
        Ok(_) => {}
    }
    let archived = Command::new("ar")
        .arg("crs")
        .arg(&archive)
        .arg(&object)
        .status();
    match archived {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => panic!("cannot run ar: {error}"),
        Ok(status) if !status.success() => panic!("ar failed to archive NASM kernels"),
        Ok(_) => {}
    }
    println!("cargo:rustc-cfg=has_nasm_kernels");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=kernels");
}

fn build_openings() {
    use shakmaty::{fen::Fen, san::San, Chess, EnPassantMode, Position};
    use std::collections::{BTreeMap, BTreeSet};

    #[derive(Clone)]
    struct OpeningRecord {
        eco: String,
        name: String,
    }

    fn hash(key: &str) -> u64 {
        key.bytes().fold(0xcbf29ce484222325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
    }

    let mut positions = BTreeMap::<String, Option<OpeningRecord>>::new();
    for file in ["a.tsv", "b.tsv", "c.tsv", "d.tsv", "e.tsv"] {
        println!("cargo:rerun-if-changed=data/openings/{file}");
        let data = fs::read_to_string(format!("data/openings/{file}"))
            .unwrap_or_else(|error| panic!("cannot read data/openings/{file}: {error}"));
        for (line_number, line) in data.lines().enumerate().skip(1) {
            let mut fields = line.splitn(3, '\t');
            let (Some(eco), Some(name), Some(pgn)) = (fields.next(), fields.next(), fields.next())
            else {
                panic!("invalid opening row at {file}:{}", line_number + 1);
            };
            let mut position = Chess::default();
            let mut final_key = None;
            for token in pgn.split_whitespace() {
                let san = token.trim_start_matches(|ch: char| ch.is_ascii_digit() || ch == '.');
                if san.is_empty() || matches!(san, "*" | "1-0" | "0-1" | "1/2-1/2") {
                    continue;
                }
                let san = san.trim_end_matches(['!', '?']);
                let movement = San::from_ascii(san.as_bytes()).unwrap_or_else(|error| {
                    panic!("invalid SAN {san:?} at {file}:{}: {error}", line_number + 1)
                });
                let movement = movement.to_move(&position).unwrap_or_else(|error| {
                    panic!("illegal SAN {san:?} at {file}:{}: {error}", line_number + 1)
                });
                position = position.play(&movement).unwrap_or_else(|error| {
                    panic!(
                        "cannot apply SAN {san:?} at {file}:{}: {error}",
                        line_number + 1
                    )
                });
                let fen = Fen::from_position(position.clone(), EnPassantMode::Legal).to_string();
                let key = fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ");
                positions.entry(key.clone()).or_insert(None);
                final_key = Some(key);
            }
            let Some(key) = final_key else {
                panic!("empty opening line at {file}:{}", line_number + 1);
            };
            let record = OpeningRecord {
                eco: eco.to_owned(),
                name: name.to_owned(),
            };
            positions
                .entry(key)
                .and_modify(|previous| {
                    if previous.as_ref().is_none_or(|previous| {
                        record.name.len() > previous.name.len()
                            || (record.name.len() == previous.name.len()
                                && record.name < previous.name)
                    }) {
                        *previous = Some(record.clone());
                    }
                })
                .or_insert(Some(record));
        }
    }

    let metadata: BTreeSet<(String, String)> = positions
        .values()
        .flatten()
        .map(|record| (record.eco.clone(), record.name.clone()))
        .collect();
    let metadata_indices: BTreeMap<(String, String), u16> = metadata
        .iter()
        .enumerate()
        .map(|(index, item)| {
            (
                item.clone(),
                u16::try_from(index).expect("too many opening metadata records"),
            )
        })
        .collect();
    let mut sorted = BTreeMap::<u64, (String, u16)>::new();
    for (key, record) in &positions {
        let key_hash = hash(key);
        let index = record.as_ref().map_or(u16::MAX, |record| {
            metadata_indices[&(record.eco.clone(), record.name.clone())]
        });
        if let Some((old_key, _)) = sorted.get(&key_hash) {
            assert_eq!(old_key, key, "opening-position hash collision");
        }
        sorted.insert(key_hash, (key.clone(), index));
    }

    let mut output = Vec::new();
    output.extend_from_slice(
        &u32::try_from(sorted.len())
            .expect("too many opening positions")
            .to_le_bytes(),
    );
    output.extend_from_slice(
        &u16::try_from(metadata.len())
            .expect("too many opening names")
            .to_le_bytes(),
    );
    for (position_hash, (_, index)) in sorted {
        output.extend_from_slice(&position_hash.to_le_bytes());
        output.extend_from_slice(&index.to_le_bytes());
    }
    let offsets_at = output.len();
    output.resize(offsets_at + metadata.len() * 4, 0);
    let metadata_at = output.len();
    for (index, (eco, name)) in metadata.into_iter().enumerate() {
        let offset =
            u32::try_from(output.len() - metadata_at).expect("opening metadata exceeds 4 GiB");
        output[offsets_at + index * 4..offsets_at + index * 4 + 4]
            .copy_from_slice(&offset.to_le_bytes());
        assert_eq!(eco.len(), 3, "invalid ECO code: {eco}");
        output.extend_from_slice(eco.as_bytes());
        output.extend_from_slice(
            &u16::try_from(name.len())
                .expect("opening name is too long")
                .to_le_bytes(),
        );
        output.extend_from_slice(name.as_bytes());
    }
    let out_dir = env::var_os("OUT_DIR").expect("OUT_DIR is set by Cargo");
    fs::write(Path::new(&out_dir).join("openings.bin"), output)
        .expect("cannot write generated opening database");
}
