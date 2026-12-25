use super::Model;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

pub struct Rng(pub u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

pub struct Cfg {
    pub steps: usize,
    pub micro: usize,
    pub accum: usize,
    pub lr: f32,
    pub warmup: usize,
    pub wd: f32,
    pub clip: f32,
    pub log_every: usize,
    pub save_every: usize,
    pub max_ram_mb: f64,
    pub seed: u64,
    pub out: String,
}

struct AdamW {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}
impl AdamW {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }
    fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32, wd: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.95;
        self.t += 1;
        let (c1, c2) = (1.0 - B1.powi(self.t), 1.0 - B2.powi(self.t));
        for i in 0..p.len() {
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * g[i];
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * g[i] * g[i];
            let upd = (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
            p[i] -= lr * (upd + wd * p[i]);
        }
    }
}

fn lr_at(c: &Cfg, step: usize) -> f32 {
    if step <= c.warmup {
        return c.lr * step as f32 / c.warmup.max(1) as f32;
    }
    let t = (step - c.warmup) as f32 / (c.steps - c.warmup).max(1) as f32;
    c.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * t).cos()))
}

fn rss_mb() -> f64 {
    fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1)?.parse::<f64>().ok())
        .map_or(0.0, |pages| pages * 4096.0 / 1048576.0)
}

/// Başlık: "HLM2", n_params, ctx, dim, hid, heads, layers (u32 little-endian), sonra f32 ağırlıklar.
fn save<M: Model>(m: &M, path: &Path) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    let mut w = BufWriter::new(File::create(&tmp)?);
    let p = m.params();
    w.write_all(b"HLM2")?;
    w.write_all(&(p.len() as u32).to_le_bytes())?;
    for v in m.shape() {
        w.write_all(&v.to_le_bytes())?;
    }
    for x in p {
        w.write_all(&x.to_le_bytes())?;
    }
    w.flush()?;
    fs::rename(tmp, path)
}

pub fn train<M: Model>(model: &mut M, data: &[u8], ctx: usize, c: &Cfg) -> Result<(), String> {
    if data.len() < ctx + 2 {
        return Err("veri bağlamdan kısa".into());
    }
    fs::create_dir_all(&c.out).map_err(|e| e.to_string())?;
    let wpath = Path::new(&c.out).join("weights.bin");
    let mut log =
        File::create(Path::new(&c.out).join("train_log.csv")).map_err(|e| e.to_string())?;
    writeln!(log, "step,loss,lr,grad_norm,samples_per_s,rss_mb").map_err(|e| e.to_string())?;

    let mut opt = AdamW::new(model.params().len());
    let mut rng = Rng(c.seed);
    let mut inp = vec![0u8; c.micro * ctx];
    let mut tgt = vec![0u8; c.micro * ctx];
    let scale = 1.0 / (c.micro * c.accum * ctx) as f32;

    for step in 1..=c.steps {
        let t0 = Instant::now();
        model.pg().1.fill(0.0);
        let mut loss = 0.0f32;
        for _ in 0..c.accum {
            for b in 0..c.micro {
                let s = rng.below(data.len() - ctx);
                inp[b * ctx..(b + 1) * ctx].copy_from_slice(&data[s..s + ctx]);
                tgt[b * ctx..(b + 1) * ctx].copy_from_slice(&data[s + 1..s + ctx + 1]);
            }
            loss += model.forward_backward(&inp, &tgt, scale);
        }
        loss /= c.accum as f32;

        let (p, g) = model.pg();
        let gn = g
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt() as f32;
        // Çöküş bekçisi: NaN/Inf ise ağırlıkları KAYDETME, son iyi checkpoint kalsın.
        if !loss.is_finite() || !gn.is_finite() {
            return Err(format!(
                "adım {step}: loss={loss} grad_norm={gn}. Checkpoint ezilmedi. lr'yi düşür."
            ));
        }
        if gn > c.clip {
            let s = c.clip / gn;
            g.iter_mut().for_each(|x| *x *= s);
        }
        let lr = lr_at(c, step);
        opt.step(p, g, lr, c.wd);

        let rss = rss_mb();
        let sps = (c.micro * c.accum) as f64 / t0.elapsed().as_secs_f64();
        writeln!(log, "{step},{loss:.5},{lr:.6},{gn:.4},{sps:.1},{rss:.1}")
            .map_err(|e| e.to_string())?;
        log.flush().map_err(|e| e.to_string())?;
        if step % c.log_every == 0 || step == 1 {
            eprintln!("adım {step:>6}  loss {loss:.4}  lr {lr:.5}  |g| {gn:.3}  {sps:.0} örnek/s  RSS {rss:.0} MB");
        }
        let over = rss > c.max_ram_mb;
        if step % c.save_every == 0 || step == c.steps || over {
            save(model, &wpath).map_err(|e| e.to_string())?;
        }
        if over {
            return Err(format!(
                "RSS {rss:.0} MB > sınır {:.0} MB. Kaydedip durdum.",
                c.max_ram_mb
            ));
        }
    }
    Ok(())
}
