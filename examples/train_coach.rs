use checkmate::coach_llm::{self, train, Model, Transformer};
use std::{fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (ctx, dim, hid, heads, layers) = (64, 64, 172, 4, 2);
    let mut corpus = Vec::new();
    for class in 0..11 {
        for flags in 0..64 {
            let sacrifice = flags & 1 != 0;
            let mate = flags & 2 != 0;
            let fork = flags & 4 != 0;
            let pin = flags & 8 != 0;
            let center = flags & 16 != 0;
            let loss = flags & 32 != 0;
            let prompt = coach_llm::prompt(class, sacrifice, mate, fork, pin, center, loss);
            corpus.extend_from_slice(prompt.as_bytes());
            corpus.push(coach_llm::target_token(
                sacrifice, mate, fork, pin, center, loss,
            ));
            corpus.push(b'\n');
        }
    }

    let mut model = Transformer::new(ctx, dim, hid, heads, layers, 4, 0x4348_4553_5343_4f41);
    train::train(
        &mut model,
        &corpus,
        ctx,
        &train::Cfg {
            steps: 128,
            micro: 4,
            accum: 1,
            lr: 0.002,
            warmup: 4,
            wd: 0.01,
            clip: 1.0,
            log_every: 128,
            save_every: 128,
            max_ram_mb: 512.0,
            seed: 0x4348_4553_5343_4f41,
            out: "target/coach-training".into(),
        },
    )
    .map_err(std::io::Error::other)?;

    let weights = fs::read("target/coach-training/weights.bin")?;
    if weights.len() >= 500_000 {
        return Err("trained coach weights exceed the 500 KB limit".into());
    }
    let loaded = Transformer::load_bytes(&weights).map_err(std::io::Error::other)?;
    if loaded.shape()
        != [
            ctx as u32,
            dim as u32,
            hid as u32,
            heads as u32,
            layers as u32,
        ]
    {
        return Err("trained HLM2 dimensions do not match the requested model".into());
    }
    fs::write(Path::new("data/coach_weights.bin"), weights)?;
    Ok(())
}
