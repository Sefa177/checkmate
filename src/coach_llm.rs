use crate::analysis::{
    player_win_pct, CLASS_BEST, CLASS_BLUNDER, CLASS_BOOK, CLASS_BRILLIANT, CLASS_EXCELLENT,
    CLASS_GOOD, CLASS_GREAT, CLASS_INACCURACY, CLASS_MISS, CLASS_MISTAKE, CLASS_TRICKY,
};
use crate::coach_llm::train::Rng;
use crate::kernels::{gemm_acc, gemm_at_acc, gemm_bt_acc};
use shakmaty::Color;
use std::fs;

pub const V: usize = 256;

pub trait Model {
    fn params(&self) -> &[f32];
    fn pg(&mut self) -> (&mut [f32], &mut [f32]);
    fn shape(&self) -> [u32; 5];
    fn forward_backward(&mut self, inp: &[u8], tgt: &[u8], scale: f32) -> f32;
}

struct Lo {
    g1: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    g2: usize,
    wg: usize,
    wu: usize,
    wd: usize,
}

fn lsz(d: usize, hid: usize) -> usize {
    2 * d + 4 * d * d + 3 * d * hid
}

fn lo(l: usize, d: usize, hid: usize) -> Lo {
    let g1 = V * d + l * lsz(d, hid);
    let wq = g1 + d;
    let wk = wq + d * d;
    let wv = wk + d * d;
    let wo = wv + d * d;
    let g2 = wo + d * d;
    let wg = g2 + d;
    let wu = wg + d * hid;
    let wd = wu + d * hid;
    Lo {
        g1,
        wq,
        wk,
        wv,
        wo,
        g2,
        wg,
        wu,
        wd,
    }
}

fn total(nl: usize, d: usize, hid: usize) -> usize {
    V * d + nl * lsz(d, hid) + d
}

struct Layer {
    xin: Vec<f32>,
    xm: Vec<f32>,
    n1: Vec<f32>,
    r1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    pr: Vec<f32>,
    at: Vec<f32>,
    n2: Vec<f32>,
    r2: Vec<f32>,
    ga: Vec<f32>,
    up: Vec<f32>,
    ac: Vec<f32>,
}

pub struct Transformer {
    pub ctx: usize,
    dim: usize,
    hid: usize,
    heads: usize,
    layers: usize,
    bsz: usize,
    p: Vec<f32>,
    g: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    ls: Vec<Layer>,
    x: Vec<f32>,
    nf: Vec<f32>,
    rf: Vec<f32>,
    lg: Vec<f32>,
    tmp: Vec<f32>,
    dx: Vec<f32>,
    dq: Vec<f32>,
    dk: Vec<f32>,
    dv: Vec<f32>,
    da: Vec<f32>,
    dn: Vec<f32>,
    dac: Vec<f32>,
    dga: Vec<f32>,
    dup: Vec<f32>,
}

fn cut(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    &mut v[..n]
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rms_fwd(x: &[f32], gain: &[f32], r: &mut [f32], y: &mut [f32], d: usize) {
    for i in 0..r.len() {
        let row = &x[i * d..(i + 1) * d];
        let rs = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-5).sqrt();
        r[i] = rs;
        for j in 0..d {
            y[i * d + j] = row[j] * rs * gain[j];
        }
    }
}

fn rms_bwd(
    x: &[f32],
    gain: &[f32],
    r: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    dg: &mut [f32],
    d: usize,
) {
    for i in 0..r.len() {
        let (xr, dyr, rs) = (&x[i * d..(i + 1) * d], &dy[i * d..(i + 1) * d], r[i]);
        let s: f32 = (0..d).map(|j| dyr[j] * gain[j] * xr[j]).sum();
        let c = s * rs * rs * rs / d as f32;
        for j in 0..d {
            dg[j] += dyr[j] * xr[j] * rs;
            dx[i * d + j] += dyr[j] * gain[j] * rs - xr[j] * c;
        }
    }
}

fn rope(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    off: usize,
    period: usize,
    heads: usize,
    hd: usize,
    inv: bool,
) {
    let half = hd / 2;
    for m in 0..x.len() / (heads * hd) {
        let t = m % period + off;
        for h in 0..heads {
            let base = (m * heads + h) * hd;
            for i in 0..half {
                let c = cos[t * half + i];
                let s = if inv {
                    -sin[t * half + i]
                } else {
                    sin[t * half + i]
                };
                let (a, b) = (x[base + 2 * i], x[base + 2 * i + 1]);
                x[base + 2 * i] = a * c - b * s;
                x[base + 2 * i + 1] = a * s + b * c;
            }
        }
    }
}

fn attn_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    pr: &mut [f32],
    at: &mut [f32],
    nb: usize,
    t: usize,
    h: usize,
    hd: usize,
) {
    let d = h * hd;
    let sc = 1.0 / (hd as f32).sqrt();
    for bi in 0..nb {
        for hh in 0..h {
            for ti in 0..t {
                let qo = (bi * t + ti) * d + hh * hd;
                let row = &mut pr[((bi * h + hh) * t + ti) * t..][..t];
                let mut mx = f32::MIN;
                for s in 0..=ti {
                    let ko = (bi * t + s) * d + hh * hd;
                    row[s] = dot(&q[qo..qo + hd], &k[ko..ko + hd]) * sc;
                    mx = mx.max(row[s]);
                }
                let mut sum = 0.0;
                for s in 0..=ti {
                    row[s] = (row[s] - mx).exp();
                    sum += row[s];
                }
                let o = &mut at[qo..qo + hd];
                o.fill(0.0);
                for s in 0..=ti {
                    row[s] /= sum;
                    let vo = (bi * t + s) * d + hh * hd;
                    for j in 0..hd {
                        o[j] += row[s] * v[vo + j];
                    }
                }
            }
        }
    }
}

fn attn_bwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    pr: &[f32],
    da: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    nb: usize,
    t: usize,
    h: usize,
    hd: usize,
) {
    let d = h * hd;
    let sc = 1.0 / (hd as f32).sqrt();
    for bi in 0..nb {
        for hh in 0..h {
            for ti in 0..t {
                let qo = (bi * t + ti) * d + hh * hd;
                let row = &pr[((bi * h + hh) * t + ti) * t..][..t];
                let dat = &da[qo..qo + hd];
                let mut sdp = 0.0;
                for s in 0..=ti {
                    let ko = (bi * t + s) * d + hh * hd;
                    sdp += row[s] * dot(dat, &v[ko..ko + hd]);
                }
                for s in 0..=ti {
                    let ko = (bi * t + s) * d + hh * hd;
                    let ds = row[s] * (dot(dat, &v[ko..ko + hd]) - sdp) * sc;
                    for j in 0..hd {
                        dv[ko + j] += row[s] * dat[j];
                        dq[qo + j] += ds * k[ko + j];
                        dk[ko + j] += ds * q[qo + j];
                    }
                }
            }
        }
    }
}

impl Transformer {
    pub fn new(
        ctx: usize,
        dim: usize,
        hid: usize,
        heads: usize,
        layers: usize,
        bsz: usize,
        seed: u64,
    ) -> Self {
        let n = total(layers, dim, hid);
        let mut p = vec![0.0f32; n];
        let mut rng = Rng(seed);
        let mut init = |s: &mut [f32], fan_in: usize| {
            let a = 1.0 / (fan_in as f32).sqrt();
            s.iter_mut().for_each(|v| *v = (rng.f32() * 2.0 - 1.0) * a);
        };
        init(&mut p[..V * dim], dim);
        for l in 0..layers {
            let o = lo(l, dim, hid);
            p[o.g1..o.g1 + dim].fill(1.0);
            p[o.g2..o.g2 + dim].fill(1.0);
            init(&mut p[o.wq..o.g2], dim);
            init(&mut p[o.wg..o.wd], dim);
            init(&mut p[o.wd..o.wd + hid * dim], hid);
        }
        p[n - dim..].fill(1.0);
        Self::with_params(p, ctx, dim, hid, heads, layers, bsz)
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let b = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::load_bytes(&b)
    }

    pub fn load_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 28 || &b[..4] != b"HLM2" {
            return Err("geçersiz ağırlık dosyası".into());
        }
        let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (n, ctx, dim, hid, heads, layers) = (u(0), u(1), u(2), u(3), u(4), u(5));
        if heads == 0
            || dim % heads != 0
            || (dim / heads) % 2 != 0
            || total(layers, dim, hid) != n
            || b.len() != 28 + 4 * n
        {
            return Err("ağırlık dosyası bozuk veya kesik".into());
        }
        let p = b[28..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok(Self::with_params(p, ctx, dim, hid, heads, layers, 0))
    }

    fn with_params(
        p: Vec<f32>,
        ctx: usize,
        dim: usize,
        hid: usize,
        heads: usize,
        layers: usize,
        bsz: usize,
    ) -> Self {
        let (m, hd) = (bsz * ctx, dim / heads);
        let z = |n: usize| vec![0.0f32; n];
        let ls = (0..layers)
            .map(|_| Layer {
                xin: z(m * dim),
                xm: z(m * dim),
                n1: z(m * dim),
                r1: z(m),
                q: z(m * dim),
                k: z(m * dim),
                v: z(m * dim),
                pr: z(bsz * heads * ctx * ctx),
                at: z(m * dim),
                n2: z(m * dim),
                r2: z(m),
                ga: z(m * hid),
                up: z(m * hid),
                ac: z(m * hid),
            })
            .collect();
        let half = hd / 2;
        let (mut cos, mut sin) = (z(ctx * half), z(ctx * half));
        for t in 0..ctx {
            for i in 0..half {
                let a = t as f32 * 10000f32.powf(-((2 * i) as f32) / hd as f32);
                cos[t * half + i] = a.cos();
                sin[t * half + i] = a.sin();
            }
        }
        let g = z(if bsz > 0 { p.len() } else { 0 });
        Self {
            ctx,
            dim,
            hid,
            heads,
            layers,
            bsz,
            p,
            g,
            cos,
            sin,
            ls,
            x: z(m * dim),
            nf: z(m * dim),
            rf: z(m),
            lg: z(m * V),
            tmp: z(m * dim),
            dx: z(m * dim),
            dq: z(m * dim),
            dk: z(m * dim),
            dv: z(m * dim),
            da: z(m * dim),
            dn: z(m * dim),
            dac: z(m * hid),
            dga: z(m * hid),
            dup: z(m * hid),
        }
    }

    pub fn mem_bytes(&self) -> usize {
        let (m, d, h) = (self.bsz * self.ctx, self.dim, self.hid);
        let layer = 8 * m * d + 2 * m + self.bsz * self.heads * self.ctx * self.ctx + 3 * m * h;
        4 * (4 * self.p.len() + self.layers * layer + 9 * m * d + m + m * V + 3 * m * h)
    }

    pub fn step(&self, c: &mut KvCache, tok: u8) {
        let (d, hid, h, cap) = (self.dim, self.hid, self.heads, self.ctx);
        let (hd, pos) = (d / h, c.len);
        assert!(pos < cap, "KV cache dolu");
        let p = &self.p[..];
        let sc = 1.0 / (hd as f32).sqrt();
        let mut r = [0.0f32];
        c.x.copy_from_slice(&p[tok as usize * d..(tok as usize + 1) * d]);
        for l in 0..self.layers {
            let o = lo(l, d, hid);
            rms_fwd(&c.x, &p[o.g1..o.g1 + d], &mut r, &mut c.n, d);
            for (b, w) in [(&mut c.q, o.wq), (&mut c.kk, o.wk), (&mut c.vv, o.wv)] {
                b.fill(0.0);
                gemm_acc(b, &c.n, &p[w..w + d * d], 1, d, d);
            }
            rope(&mut c.q, &self.cos, &self.sin, pos, 1, h, hd, false);
            rope(&mut c.kk, &self.cos, &self.sin, pos, 1, h, hd, false);
            let base = (l * cap + pos) * d;
            c.k[base..base + d].copy_from_slice(&c.kk);
            c.v[base..base + d].copy_from_slice(&c.vv);
            for hh in 0..h {
                let qo = hh * hd;
                let mut mx = f32::MIN;
                for s in 0..=pos {
                    let ko = (l * cap + s) * d + qo;
                    c.pr[s] = dot(&c.q[qo..qo + hd], &c.k[ko..ko + hd]) * sc;
                    mx = mx.max(c.pr[s]);
                }
                let mut sum = 0.0;
                for s in 0..=pos {
                    c.pr[s] = (c.pr[s] - mx).exp();
                    sum += c.pr[s];
                }
                c.at[qo..qo + hd].fill(0.0);
                for s in 0..=pos {
                    let w = c.pr[s] / sum;
                    let vo = (l * cap + s) * d + qo;
                    for j in 0..hd {
                        c.at[qo + j] += w * c.v[vo + j];
                    }
                }
            }
            c.tmp.fill(0.0);
            gemm_acc(&mut c.tmp, &c.at, &p[o.wo..o.g2], 1, d, d);
            for j in 0..d {
                c.x[j] += c.tmp[j];
            }
            rms_fwd(&c.x, &p[o.g2..o.g2 + d], &mut r, &mut c.n, d);
            c.ga.fill(0.0);
            c.up.fill(0.0);
            gemm_acc(&mut c.ga, &c.n, &p[o.wg..o.wu], 1, d, hid);
            gemm_acc(&mut c.up, &c.n, &p[o.wu..o.wu + d * hid], 1, d, hid);
            for i in 0..hid {
                let g = c.ga[i];
                c.ac[i] = g / (1.0 + (-g).exp()) * c.up[i];
            }
            c.tmp.fill(0.0);
            gemm_acc(&mut c.tmp, &c.ac, &p[o.wd..o.wd + hid * d], 1, hid, d);
            for j in 0..d {
                c.x[j] += c.tmp[j];
            }
        }
        rms_fwd(&c.x, &p[p.len() - d..], &mut r, &mut c.n, d);
        c.lg.fill(0.0);
        gemm_bt_acc(&mut c.lg, &c.n, &p[..V * d], 1, d, V);
        c.len += 1;
    }
}

pub struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    pub len: usize,
    x: Vec<f32>,
    n: Vec<f32>,
    q: Vec<f32>,
    kk: Vec<f32>,
    vv: Vec<f32>,
    at: Vec<f32>,
    tmp: Vec<f32>,
    ga: Vec<f32>,
    up: Vec<f32>,
    ac: Vec<f32>,
    pr: Vec<f32>,
    pub lg: Vec<f32>,
}

impl KvCache {
    pub fn new(m: &Transformer) -> Self {
        let (d, h, c) = (m.dim, m.hid, m.ctx);
        let z = |n: usize| vec![0.0f32; n];
        Self {
            k: z(m.layers * c * d),
            v: z(m.layers * c * d),
            len: 0,
            x: z(d),
            n: z(d),
            q: z(d),
            kk: z(d),
            vv: z(d),
            at: z(d),
            tmp: z(d),
            ga: z(h),
            up: z(h),
            ac: z(h),
            pr: z(c),
            lg: z(V),
        }
    }
}

impl Model for Transformer {
    fn params(&self) -> &[f32] {
        &self.p
    }
    fn pg(&mut self) -> (&mut [f32], &mut [f32]) {
        (&mut self.p, &mut self.g)
    }
    fn shape(&self) -> [u32; 5] {
        [
            self.ctx as u32,
            self.dim as u32,
            self.hid as u32,
            self.heads as u32,
            self.layers as u32,
        ]
    }

    fn forward_backward(&mut self, inp: &[u8], tgt: &[u8], scale: f32) -> f32 {
        let (t, d, hid, h, nl) = (self.ctx, self.dim, self.hid, self.heads, self.layers);
        let (hd, m) = (d / h, tgt.len());
        assert!(
            inp.len() == m && m % t == 0 && m <= self.bsz * t,
            "mikro-batch / bağlam boyutu uyumsuz"
        );
        let nb = m / t;
        let Self {
            p,
            g,
            ls,
            x,
            nf,
            rf,
            lg,
            tmp,
            dx,
            dq,
            dk,
            dv,
            da,
            dn,
            dac,
            dga,
            dup,
            cos,
            sin,
            ..
        } = self;
        let (x, nf, rf, lg, tmp) = (
            cut(x, m * d),
            cut(nf, m * d),
            cut(rf, m),
            cut(lg, m * V),
            cut(tmp, m * d),
        );
        let (dx, dq, dk, dv, da, dn) = (
            cut(dx, m * d),
            cut(dq, m * d),
            cut(dk, m * d),
            cut(dv, m * d),
            cut(da, m * d),
            cut(dn, m * d),
        );
        let (dac, dga, dup) = (cut(dac, m * hid), cut(dga, m * hid), cut(dup, m * hid));

        for i in 0..m {
            let id = inp[i] as usize;
            x[i * d..(i + 1) * d].copy_from_slice(&p[id * d..(id + 1) * d]);
        }
        for (l, a) in ls.iter_mut().enumerate() {
            let o = lo(l, d, hid);
            a.xin[..m * d].copy_from_slice(x);
            rms_fwd(x, &p[o.g1..o.g1 + d], &mut a.r1[..m], &mut a.n1[..m * d], d);
            for (buf, w) in [(&mut a.q, o.wq), (&mut a.k, o.wk), (&mut a.v, o.wv)] {
                let b = &mut buf[..m * d];
                b.fill(0.0);
                gemm_acc(b, &a.n1[..m * d], &p[w..w + d * d], m, d, d);
            }
            rope(&mut a.q[..m * d], cos, sin, 0, t, h, hd, false);
            rope(&mut a.k[..m * d], cos, sin, 0, t, h, hd, false);
            attn_fwd(
                &a.q[..m * d],
                &a.k[..m * d],
                &a.v[..m * d],
                &mut a.pr,
                &mut a.at[..m * d],
                nb,
                t,
                h,
                hd,
            );
            tmp.fill(0.0);
            gemm_acc(tmp, &a.at[..m * d], &p[o.wo..o.g2], m, d, d);
            for (xv, tv) in x.iter_mut().zip(tmp.iter()) {
                *xv += *tv;
            }
            a.xm[..m * d].copy_from_slice(x);
            rms_fwd(x, &p[o.g2..o.g2 + d], &mut a.r2[..m], &mut a.n2[..m * d], d);
            for (buf, w) in [(&mut a.ga, o.wg), (&mut a.up, o.wu)] {
                let b = &mut buf[..m * hid];
                b.fill(0.0);
                gemm_acc(b, &a.n2[..m * d], &p[w..w + d * hid], m, d, hid);
            }
            for i in 0..m * hid {
                let gv = a.ga[i];
                a.ac[i] = gv / (1.0 + (-gv).exp()) * a.up[i];
            }
            tmp.fill(0.0);
            gemm_acc(tmp, &a.ac[..m * hid], &p[o.wd..o.wd + hid * d], m, hid, d);
            for (xv, tv) in x.iter_mut().zip(tmp.iter()) {
                *xv += *tv;
            }
        }
        let gf = p.len() - d;
        rms_fwd(x, &p[gf..], rf, nf, d);
        lg.fill(0.0);
        gemm_bt_acc(lg, nf, &p[..V * d], m, d, V);

        let mut loss = 0.0f32;
        for i in 0..m {
            let r = &mut lg[i * V..(i + 1) * V];
            let mx = r.iter().cloned().fold(f32::MIN, f32::max);
            let mut s = 0.0;
            for v in r.iter_mut() {
                *v = (*v - mx).exp();
                s += *v;
            }
            let t = tgt[i] as usize;
            loss -= (r[t] / s).max(1e-30).ln();
            for (j, v) in r.iter_mut().enumerate() {
                *v = (*v / s - if j == t { 1.0 } else { 0.0 }) * scale;
            }
        }

        gemm_at_acc(&mut g[..V * d], lg, nf, m, V, d);
        dn.fill(0.0);
        gemm_acc(dn, lg, &p[..V * d], m, V, d);
        dx.fill(0.0);
        rms_bwd(x, &p[gf..], rf, dn, dx, &mut g[gf..], d);

        for l in (0..nl).rev() {
            let (a, o) = (&ls[l], lo(l, d, hid));
            gemm_at_acc(
                &mut g[o.wd..o.wd + hid * d],
                &a.ac[..m * hid],
                dx,
                m,
                hid,
                d,
            );
            dac.fill(0.0);
            gemm_bt_acc(dac, dx, &p[o.wd..o.wd + hid * d], m, d, hid);
            for i in 0..m * hid {
                let gv = a.ga[i];
                let s = 1.0 / (1.0 + (-gv).exp());
                dga[i] = dac[i] * a.up[i] * s * (1.0 + gv * (1.0 - s));
                dup[i] = dac[i] * gv * s;
            }
            gemm_at_acc(&mut g[o.wg..o.wg + d * hid], &a.n2[..m * d], dga, m, d, hid);
            gemm_at_acc(&mut g[o.wu..o.wu + d * hid], &a.n2[..m * d], dup, m, d, hid);
            dn.fill(0.0);
            gemm_bt_acc(dn, dga, &p[o.wg..o.wg + d * hid], m, hid, d);
            gemm_bt_acc(dn, dup, &p[o.wu..o.wu + d * hid], m, hid, d);
            rms_bwd(
                &a.xm[..m * d],
                &p[o.g2..o.g2 + d],
                &a.r2[..m],
                dn,
                dx,
                &mut g[o.g2..o.g2 + d],
                d,
            );

            gemm_at_acc(&mut g[o.wo..o.wo + d * d], &a.at[..m * d], dx, m, d, d);
            da.fill(0.0);
            gemm_bt_acc(da, dx, &p[o.wo..o.wo + d * d], m, d, d);
            dq.fill(0.0);
            dk.fill(0.0);
            dv.fill(0.0);
            attn_bwd(
                &a.q[..m * d],
                &a.k[..m * d],
                &a.v[..m * d],
                &a.pr,
                da,
                dq,
                dk,
                dv,
                nb,
                t,
                h,
                hd,
            );
            rope(dq, cos, sin, 0, t, h, hd, true);
            rope(dk, cos, sin, 0, t, h, hd, true);
            dn.fill(0.0);
            for (dd, w) in [(&*dq, o.wq), (&*dk, o.wk), (&*dv, o.wv)] {
                gemm_at_acc(&mut g[w..w + d * d], &a.n1[..m * d], dd, m, d, d);
                gemm_bt_acc(dn, dd, &p[w..w + d * d], m, d, d);
            }
            rms_bwd(
                &a.xin[..m * d],
                &p[o.g1..o.g1 + d],
                &a.r1[..m],
                dn,
                dx,
                &mut g[o.g1..o.g1 + d],
                d,
            );
        }
        for i in 0..m {
            let id = inp[i] as usize;
            for j in 0..d {
                g[id * d + j] += dx[i * d + j];
            }
        }
        loss / m as f32
    }
}

pub mod train;

static EMBEDDED: &[u8] = include_bytes!("../data/coach_weights.bin");
static COACH: std::sync::OnceLock<Transformer> = std::sync::OnceLock::new();

pub fn prompt(
    class: usize,
    sacrifice: bool,
    mate: bool,
    fork: bool,
    pin: bool,
    center: bool,
    loss: bool,
) -> String {
    format!(
        "C{class}S{}M{}F{}P{}D{}L{}",
        u8::from(sacrifice),
        u8::from(mate),
        u8::from(fork),
        u8::from(pin),
        u8::from(center),
        u8::from(loss)
    )
}

pub fn target_token(
    sacrifice: bool,
    mate: bool,
    fork: bool,
    pin: bool,
    center: bool,
    loss: bool,
) -> u8 {
    if mate {
        b'm'
    } else if sacrifice {
        b's'
    } else if fork {
        b'f'
    } else if pin {
        b'p'
    } else if center {
        b'c'
    } else if loss {
        b'l'
    } else {
        b'g'
    }
}

pub fn coach_token(prompt: &str, allowed: &[u8]) -> u8 {
    let fallback = allowed.first().copied().unwrap_or(b'g');
    if allowed.is_empty() {
        return fallback;
    }
    static TOKEN_CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(String, Vec<u8>), u8>>,
    > = std::sync::OnceLock::new();
    let token_cache =
        TOKEN_CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let key = (prompt.to_owned(), allowed.to_vec());
    if let Some(token) = token_cache
        .lock()
        .expect("coach token cache lock poisoned")
        .get(&key)
        .copied()
    {
        return token;
    }
    let Some(token) = (|| {
        let model = COACH.get_or_init(|| {
            Transformer::load_bytes(EMBEDDED).expect("embedded coach model must be valid HLM2")
        });
        let mut cache = KvCache::new(model);
        for token in prompt
            .bytes()
            .rev()
            .take(model.ctx)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            model.step(&mut cache, token);
        }
        allowed
            .iter()
            .copied()
            .filter(|&token| (token as usize) < cache.lg.len())
            .max_by(|a, b| cache.lg[*a as usize].total_cmp(&cache.lg[*b as usize]))
    })() else {
        return fallback;
    };
    token_cache
        .lock()
        .expect("coach token cache lock poisoned")
        .insert(key, token);
    token
}

/// Language used for Coach commentary.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Lang {
    #[default]
    En,
    Tr,
}

/// Strength of the Coach's reaction, derived from tactical secrecy and the eval-bar swing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReactionIntensity {
    /// Pawn push or deep sacrifice that looks like a blunder but is the only winning move.
    DramaticBrilliant,
    /// Direct, sharp tactical sacrifice.
    CleanBrilliant,
    /// A winning or equal position flipped to losing in one move.
    GameFlipBlunder,
    /// An error committed in an already difficult or lost position.
    SlipBlunder,
    /// Class-consistent reaction calibrated to position pressure.
    Balanced,
}

impl ReactionIntensity {
    pub fn code(self) -> usize {
        match self {
            Self::DramaticBrilliant => 0,
            Self::CleanBrilliant => 1,
            Self::GameFlipBlunder => 2,
            Self::SlipBlunder => 3,
            Self::Balanced => 4,
        }
    }
}

/// Minimum absolute evaluation indicating a real engine mate score, not a mere check.
pub const MATE_SCORE_FLOOR: i32 = 900;

/// Enriched per-move context shared by the hybrid Coach LLM and the UI reaction.
/// Evaluations (`before_cp`, `after_cp`, `second_best_cp`) are White-relative centipawns;
/// `side` is the color that played the move.
#[derive(Clone, Copy, Debug)]
pub struct CoachContext<'a> {
    pub class: usize,
    pub san: &'a str,
    pub before_cp: i32,
    pub after_cp: i32,
    pub second_best_cp: Option<i32>,
    pub sacrifice_cp: i32,
    pub pawn_move: bool,
    pub win_loss: f64,
    pub side: Color,
    /// Engine-reported mate score on the resulting position (not merely a check).
    pub is_mate: bool,
    pub mate: bool,
    pub fork: bool,
    pub pin: bool,
    pub center: bool,
    pub loss: bool,
}

impl<'a> CoachContext<'a> {
    pub fn before_win_pct(&self) -> f64 {
        player_win_pct(f64::from(self.before_cp), self.side)
    }

    pub fn after_win_pct(&self) -> f64 {
        player_win_pct(f64::from(self.after_cp), self.side)
    }

    /// Win% gap between the played best move and the second-best engine line.
    pub fn second_best_gap(&self) -> f64 {
        self.second_best_cp.map_or(0.0, |cp| {
            (self.before_win_pct() - player_win_pct(f64::from(cp), self.side)).max(0.0)
        })
    }

    /// True only for a real engine mate score (`is_mate` or `|after_cp| >= 900`).
    /// A check (`mate`) is not enough to claim a mating threat.
    pub fn has_mate_score(&self) -> bool {
        self.is_mate || self.after_cp.abs() >= MATE_SCORE_FLOOR
    }

    /// 3 = eval-bar flip, 2 = winning, 1 = already difficult, 0 = balanced.
    pub fn position_pressure(&self) -> usize {
        if reaction_intensity(self) == ReactionIntensity::GameFlipBlunder {
            3
        } else if self.before_win_pct() >= 58.0 {
            2
        } else if self.before_win_pct() <= 42.0 {
            1
        } else {
            0
        }
    }
}

pub fn reaction_intensity(ctx: &CoachContext<'_>) -> ReactionIntensity {
    match ctx.class {
        CLASS_BRILLIANT => {
            let gap = ctx.second_best_gap();
            let blunder_looking = (ctx.pawn_move && ctx.sacrifice_cp >= 200)
                || ctx.sacrifice_cp >= 400
                || (ctx.sacrifice_cp >= 200 && gap >= 12.0);
            if blunder_looking {
                ReactionIntensity::DramaticBrilliant
            } else {
                ReactionIntensity::CleanBrilliant
            }
        }
        CLASS_BLUNDER => {
            if ctx.before_win_pct() >= 58.0 && ctx.after_win_pct() <= 32.0 {
                ReactionIntensity::GameFlipBlunder
            } else {
                ReactionIntensity::SlipBlunder
            }
        }
        _ => ReactionIntensity::Balanced,
    }
}

fn class_char(class: usize) -> char {
    if class < 10 {
        (b'0' + class as u8) as char
    } else {
        'A'
    }
}

fn gap_bucket(gap: f64) -> usize {
    if gap >= 15.0 {
        2
    } else if gap >= 5.0 {
        1
    } else {
        0
    }
}

/// Compact contextual prompt for the hybrid Coach transformer (`C{class}I{intensity}...`).
pub fn prompt_enriched(ctx: &CoachContext<'_>) -> String {
    format!(
        "C{}I{}S{}M{}F{}P{}D{}L{}W{}G{}R{}",
        class_char(ctx.class),
        reaction_intensity(ctx).code(),
        u8::from(ctx.sacrifice_cp >= 200 || ctx.loss),
        u8::from(ctx.has_mate_score()),
        u8::from(ctx.fork),
        u8::from(ctx.pin),
        u8::from(ctx.center),
        u8::from(ctx.loss),
        ctx.position_pressure(),
        gap_bucket(ctx.second_best_gap()),
        u8::from(ctx.pawn_move),
    )
}

/// Target explanation token for an enriched context. Dramatic reactions get dedicated
/// tokens (`h`, `t`, `v`, `r`) so the transformer learns their distinct tones.
pub fn target_enriched(ctx: &CoachContext<'_>) -> u8 {
    match reaction_intensity(ctx) {
        ReactionIntensity::DramaticBrilliant => b'h',
        ReactionIntensity::CleanBrilliant => b't',
        ReactionIntensity::GameFlipBlunder => b'v',
        ReactionIntensity::SlipBlunder => b'r',
        ReactionIntensity::Balanced => {
            if ctx.class == CLASS_BOOK {
                return if ctx.center { b'c' } else { b'b' };
            }
            if ctx.has_mate_score() {
                return b'm';
            }
            match ctx.class {
                CLASS_GREAT => match gap_bucket(ctx.second_best_gap()) {
                    2 => b'o',
                    _ if ctx.sacrifice_cp >= 200 => b's',
                    _ => b'i',
                },
                CLASS_BEST => {
                    if ctx.fork {
                        b'f'
                    } else if ctx.pin {
                        b'p'
                    } else if ctx.center {
                        b'c'
                    } else {
                        b'i'
                    }
                }
                CLASS_EXCELLENT | CLASS_GOOD => b'e',
                CLASS_TRICKY => b'u',
                CLASS_INACCURACY => b'a',
                CLASS_MISS => b'q',
                CLASS_MISTAKE => {
                    if ctx.loss {
                        b'k'
                    } else {
                        b'a'
                    }
                }
                _ => b'g',
            }
        }
    }
}

pub const ALL_TARGETS: &[u8] = b"htvroiemsfpcaqkulbg";

fn allowed_targets(class: usize) -> &'static [u8] {
    match class {
        CLASS_BOOK => b"bce",
        CLASS_BRILLIANT | CLASS_GREAT | CLASS_BEST | CLASS_EXCELLENT | CLASS_GOOD => {
            b"htoiemsfpceg"
        }
        CLASS_TRICKY => b"ufmpsclg",
        _ => b"vrakqlmfpscug",
    }
}

const BOOK_THEORY_ADVICE: &str =
    "follows opening theory because it develops naturally according to opening principles";
const BOOK_CENTER_ADVICE: &str =
    "follows opening theory because it stakes a claim in the center and opens lines for piece development";
const BOOK_DEVELOPMENT_ADVICE: &str =
    "follows opening theory because it brings pieces toward active squares and prepares a solid opening setup";
const DRAMATIC_BRILLIANT_ADVICE: &str = "is a hidden masterpiece; it looks like a blunder at first glance, but it is the only winning move and drags the opponent into a helpless mating net";
const CLEAN_BRILLIANT_ADVICE: &str =
    "is a brilliant tactical sacrifice; it turns the offered material into a sharp, forcing attack";
const GAME_FLIP_BLUNDER_ADVICE: &str = "is a game-flipping blunder; it turns a winning or equal position upside down in one move and hands the entire eval bar to the opponent";
const SLIP_BLUNDER_ADVICE: &str = "is a blunder in an already difficult position; regroup, shield the king, and search for forcing defensive resources";

fn contextual_advice(class: usize, token: u8) -> String {
    if class == CLASS_BOOK {
        return match token {
            b'c' => BOOK_CENTER_ADVICE.to_owned(),
            b'e' => BOOK_DEVELOPMENT_ADVICE.to_owned(),
            _ => BOOK_THEORY_ADVICE.to_owned(),
        };
    }
    let positive_class = matches!(
        class,
        CLASS_BRILLIANT | CLASS_GREAT | CLASS_BEST | CLASS_EXCELLENT | CLASS_GOOD | CLASS_BOOK
    );
    let reason = match token {
        b'm' => Some("keeps the attack forcing and creates a mating threat"),
        b's' => Some("turns the sacrifice into lasting initiative"),
        b'f' => Some("creates a fork against multiple targets"),
        b'p' => Some("reinforces a pin and restricts the defender"),
        b'c' => Some("strengthens central control and activates your pieces"),
        b'o' => Some("keeps the advantage as the only move under pressure"),
        b'i' => Some("seizes the initiative with the strongest available continuation"),
        b'e' => Some("preserves the advantage while improving piece activity"),
        b'b' => Some("develops naturally according to opening principles"),
        _ => None,
    };
    if positive_class {
        let prefix = match class {
            CLASS_BRILLIANT => "is brilliant",
            CLASS_GREAT => "is a great move",
            CLASS_BEST => "is the best move",
            CLASS_EXCELLENT => "is an excellent choice",
            CLASS_GOOD => "is a good move",
            CLASS_BOOK => "follows opening theory",
            _ => "is a strong move",
        };
        return match reason {
            Some(reason) => format!("{prefix} because it {reason}"),
            None => match class {
                CLASS_BRILLIANT => {
                    format!("{prefix} because it turns the sacrifice into a forcing attack")
                }
                CLASS_GREAT => {
                    "keeps the initiative and puts the opponent under pressure".to_owned()
                }
                CLASS_BEST => {
                    "finds the strongest continuation and keeps the position under control"
                        .to_owned()
                }
                CLASS_EXCELLENT => {
                    "preserves the advantage while improving piece activity".to_owned()
                }
                CLASS_GOOD => "improves piece coordination and keeps the position sound".to_owned(),
                CLASS_BOOK => "develops naturally according to opening principles".to_owned(),
                _ => format!("{prefix} and keeps the position playable"),
            },
        };
    }
    match (class, token) {
        (CLASS_TRICKY, _) => "sets a tricky trap; calculate forcing replies before committing".to_owned(),
        (CLASS_INACCURACY, _) => {
            "is imprecise; a more forcing continuation would limit the opponent's counterplay"
                .to_owned()
        }
        (CLASS_MISS, _) => {
            "misses a stronger opportunity; compare forcing checks, captures, and threats"
                .to_owned()
        }
        (CLASS_MISTAKE, _) => {
            "is a mistake; check the opponent's forcing checks, captures, and threats before committing"
                .to_owned()
        }
        (CLASS_BLUNDER, _) => {
            "is a blunder; the opponent has a decisive forcing reply, so check every check, capture, and threat"
                .to_owned()
        }
        _ if token == b'l' => {
            "leaves material vulnerable; check whether the opponent can win a piece with a forcing reply"
                .to_owned()
        }
        _ => "keeps the position playable; calculate forcing replies before committing".to_owned(),
    }
}

const DRAMATIC_BRILLIANT_ADVICE_TR: &str = "gizli bir şaheserdir; ilk bakışta büyük hata gibi görünür ama tek kazanan hamledir ve rakibi çaresiz bir mat ağına sürükler";
const CLEAN_BRILLIANT_ADVICE_TR: &str =
    "keskin bir taktik fedadır; sunulan materyali zorlayıcı ve sert bir saldırıya dönüştürür";
const GAME_FLIP_BLUNDER_ADVICE_TR: &str = "oyunu tersine çeviren büyük hatadır; kazanan veya eşit konumu tek hamlede altüst edip tüm değerlendirme çubuğunu rakibe devreder";
const SLIP_BLUNDER_ADVICE_TR: &str = "zaten zor bir konumdaki büyük hatadır; yeniden düzenlenin, şahı koruyun ve zorlayıcı savunma kaynakları arayın";

fn contextual_advice_tr(class: usize, token: u8) -> String {
    if class == CLASS_BOOK {
        return match token {
            b'c' => "merkezde yer edinir ve taş gelişimine hatlar açar".to_owned(),
            b'e' => {
                "taşları etkin karelere yönlendirir ve sağlam bir açılış düzeni hazırlar".to_owned()
            }
            _ => "açılış ilkelerine uygun doğal bir gelişim sağlar".to_owned(),
        };
    }
    let positive_class = matches!(
        class,
        CLASS_BRILLIANT | CLASS_GREAT | CLASS_BEST | CLASS_EXCELLENT | CLASS_GOOD | CLASS_BOOK
    );
    let reason = match token {
        b'm' => Some("atağı zorlayıcı tutar ve mat tehdidi oluşturur"),
        b's' => Some("fedayı kalıcı bir inisiyatife dönüştürür"),
        b'f' => Some("birden fazla hedefe çatal atar"),
        b'p' => Some("açmazı güçlendirir ve savunucuyu kısıtlar"),
        b'c' => Some("merkez kontrolünü güçlendirir ve taşlarınızı etkinleştirir"),
        b'o' => Some("baskı altında üstünlüğü koruyan tek hamledir"),
        b'i' => Some("en güçlü devam yoluyla inisiyatifi ele geçirir"),
        b'e' => Some("taş etkinliğini artırırken üstünlüğü korur"),
        b'b' => Some("açılış ilkelerine uygun doğal bir gelişim sağlar"),
        _ => None,
    };
    if positive_class {
        let prefix = match class {
            CLASS_BRILLIANT => "harika bir hamledir; çünkü",
            CLASS_GREAT => "çok güçlü bir hamledir; çünkü",
            CLASS_BEST => "en iyi hamledir; çünkü",
            CLASS_EXCELLENT => "çok iyi bir tercihtir; çünkü",
            CLASS_GOOD => "sağlam bir hamledir; çünkü",
            CLASS_BOOK => "açılış teorisine uygundur; çünkü",
            _ => "güçlü bir hamledir; çünkü",
        };
        if let Some(reason) = reason {
            return format!("{prefix} {reason}");
        }
        let fallback = match class {
            CLASS_BRILLIANT => "fedayı zorlayıcı bir saldırıya dönüştürür",
            CLASS_GREAT => "inisiyatifi korur ve rakibi baskı altında tutar",
            CLASS_BEST => "en güçlü devam yolunu bulur ve konumu kontrol altında tutar",
            CLASS_EXCELLENT => "taş etkinliğini artırırken üstünlüğü korur",
            CLASS_GOOD => "taş koordinasyonunu geliştirir ve konumu sağlam tutar",
            CLASS_BOOK => "açılış ilkelerine uygun doğal bir gelişim sağlar",
            _ => "konumu oynanabilir tutar",
        };
        return format!("{prefix} {fallback}");
    }
    match class {
        CLASS_TRICKY => {
            "taktik bir tuzak kurar; karar vermeden önce zorlayıcı yanıtları hesaplayın".to_owned()
        }
        CLASS_INACCURACY => {
            "tam isabetli değildir; daha zorlayıcı bir devam yolu rakibin karşı oyununu sınırlardı"
                .to_owned()
        }
        CLASS_MISS => {
            "daha güçlü bir fırsatı kaçırır; zorlayıcı şahları, alışları ve tehditleri karşılaştırın"
                .to_owned()
        }
        CLASS_MISTAKE => {
            "bir hatadır; karar vermeden önce rakibin zorlayıcı şahlarını, alışlarını ve tehditlerini kontrol edin"
                .to_owned()
        }
        CLASS_BLUNDER => {
            "büyük hatadır; rakibin belirleyici bir zorlayıcı yanıtı vardır, bu yüzden her şahı, alışı ve tehdidi kontrol edin"
                .to_owned()
        }
        _ if token == b'l' => {
            "materyali savunmasız bırakır; rakibin zorlayıcı bir yanıtla bir taş kazanıp kazanamayacağını kontrol edin"
                .to_owned()
        }
        _ => {
            "konumu oynanabilir tutar; karar vermeden önce zorlayıcı yanıtları hesaplayın"
                .to_owned()
        }
    }
}

/// Context-aware hybrid-llm commentary in the requested language.
pub fn commentary_for_context_lang(ctx: &CoachContext<'_>, lang: Lang) -> String {
    if lang == Lang::En {
        return commentary_for_context(ctx);
    }
    let prompt = prompt_enriched(ctx);
    let expected = target_enriched(ctx);
    let allowed = allowed_targets(ctx.class);
    let token = coach_token(&prompt, allowed);
    let token = if !allowed.contains(&token) {
        expected
    } else {
        token
    };
    let token = match token {
        b'f' if !ctx.fork => b'g',
        b'p' if !ctx.pin => b'g',
        _ => token,
    };
    let advice = match reaction_intensity(ctx) {
        ReactionIntensity::DramaticBrilliant => DRAMATIC_BRILLIANT_ADVICE_TR.to_owned(),
        ReactionIntensity::CleanBrilliant => CLEAN_BRILLIANT_ADVICE_TR.to_owned(),
        ReactionIntensity::GameFlipBlunder => GAME_FLIP_BLUNDER_ADVICE_TR.to_owned(),
        ReactionIntensity::SlipBlunder => SLIP_BLUNDER_ADVICE_TR.to_owned(),
        ReactionIntensity::Balanced => contextual_advice_tr(ctx.class, token),
    };
    let text = format!("{} {advice}.", ctx.san);
    // Safety lock: mating language is only permitted with a real mate score.
    const MATE_ONLY_PHRASES_TR: [&str; 2] = ["mat tehdidi", "atağı zorlayıcı tutar"];
    if ctx.has_mate_score() || !MATE_ONLY_PHRASES_TR.iter().any(|p| text.contains(p)) {
        return text;
    }
    format!("{} {}.", ctx.san, contextual_advice_tr(ctx.class, b'g'))
}

/// Context-aware hybrid-llm commentary: the transformer chooses the tactical explanation
/// token from its enriched prompt, while reaction intensity guarantees that dramatic
/// brilliancies, eval-bar flips, and constructive slips keep their distinct tones.
pub fn commentary_for_context(ctx: &CoachContext<'_>) -> String {
    let prompt = prompt_enriched(ctx);
    let expected = target_enriched(ctx);
    let allowed = allowed_targets(ctx.class);
    let token = coach_token(&prompt, allowed);
    let token = if !allowed.contains(&token) {
        expected
    } else {
        token
    };
    let token = match token {
        b'f' if !ctx.fork => b'g',
        b'p' if !ctx.pin => b'g',
        _ => token,
    };
    let advice = match (reaction_intensity(ctx), token) {
        (ReactionIntensity::DramaticBrilliant, b'h') => DRAMATIC_BRILLIANT_ADVICE.to_owned(),
        (ReactionIntensity::CleanBrilliant, b't') => CLEAN_BRILLIANT_ADVICE.to_owned(),
        (ReactionIntensity::GameFlipBlunder, b'v') => GAME_FLIP_BLUNDER_ADVICE.to_owned(),
        (ReactionIntensity::SlipBlunder, b'r') => SLIP_BLUNDER_ADVICE.to_owned(),
        (ReactionIntensity::DramaticBrilliant, _) => DRAMATIC_BRILLIANT_ADVICE.to_owned(),
        (ReactionIntensity::CleanBrilliant, _) => CLEAN_BRILLIANT_ADVICE.to_owned(),
        (ReactionIntensity::GameFlipBlunder, _) => GAME_FLIP_BLUNDER_ADVICE.to_owned(),
        (ReactionIntensity::SlipBlunder, _) => SLIP_BLUNDER_ADVICE.to_owned(),
        _ => contextual_advice(ctx.class, token),
    };
    let text = format!("{} {advice}.", ctx.san);
    // Safety lock: tactical mating language is only permitted with a real mate score.
    const MATE_ONLY_PHRASES: [&str; 3] =
        ["mating threat", "mat tehdidi", "keeps the attack forcing"];
    if ctx.has_mate_score() || !MATE_ONLY_PHRASES.iter().any(|p| text.contains(p)) {
        return text;
    }
    format!("{} {}.", ctx.san, contextual_advice(ctx.class, b'g'))
}

/// Vary recurring positional advice by the move's ply, keeping reviews reproducible.
pub fn commentary_for_context_at(ctx: &CoachContext<'_>, lang: Lang, ply: usize) -> String {
    let mut text = commentary_for_context_lang(ctx, lang);
    let variants: &[(&str, &[&str])] = match lang {
        Lang::En => &[
            (
                "keeps the initiative and puts the opponent under pressure",
                &[
                    "keeps the initiative and puts the opponent under pressure",
                    "maintains the initiative and keeps the opponent busy",
                    "sustains the pressure and retains the initiative",
                    "keeps the opponent on the defensive",
                ],
            ),
            (
                "seizes the initiative with the strongest available continuation",
                &[
                    "seizes the initiative with the strongest available continuation",
                    "takes the initiative with a strong continuation",
                    "puts the opponent under pressure with an active continuation",
                    "claims the initiative by keeping the play active",
                ],
            ),
        ],
        Lang::Tr => &[
            (
                "inisiyatifi korur ve rakibi baskı altında tutar",
                &[
                    "inisiyatifi korur ve rakibi baskı altında tutar",
                    "inisiyatifi sürdürerek rakibi savunmaya iter",
                    "rakibe baskı yapmaya devam eder",
                    "rakibi savunmada tutarak inisiyatifi korur",
                ],
            ),
            (
                "en güçlü devam yoluyla inisiyatifi ele geçirir",
                &[
                    "en güçlü devam yoluyla inisiyatifi ele geçirir",
                    "güçlü bir devamla inisiyatifi alır",
                    "etkin oyunuyla rakibi baskı altına alır",
                    "oyunu etkin tutarak inisiyatifi kazanır",
                ],
            ),
        ],
    };
    for (original, alternatives) in variants {
        if text.contains(original) {
            text = text.replace(original, alternatives[ply % alternatives.len()]);
            break;
        }
    }
    text
}

pub fn commentary(
    class: usize,
    san: &str,
    sacrifice: bool,
    mate: bool,
    fork: bool,
    pin: bool,
    center: bool,
    loss: bool,
) -> String {
    let positive_class = matches!(
        class,
        CLASS_BRILLIANT | CLASS_GREAT | CLASS_BEST | CLASS_EXCELLENT | CLASS_GOOD | CLASS_BOOK
    );
    let mate = mate && class != CLASS_BOOK;
    let prompt = prompt(class, sacrifice, mate, fork, pin, center, loss);
    let target = target_token(sacrifice, mate, fork, pin, center, loss && !positive_class);
    let token = coach_token(&prompt, &[target, b'g']);
    let reason = match token {
        b'm' => "keeps the attack forcing and creates a mating threat",
        b's' => "turns the sacrifice into lasting initiative",
        b'f' => "creates a fork against multiple targets",
        b'p' => "reinforces a pin and restricts the defender",
        b'c' => "strengthens central control and activates your pieces",
        _ => match class {
            CLASS_BRILLIANT => "turns the sacrifice into a forcing attack",
            CLASS_GREAT => "keeps the initiative and puts the opponent under pressure",
            CLASS_BEST => "finds the strongest continuation and keeps the position under control",
            CLASS_EXCELLENT => "preserves the advantage while improving piece activity",
            CLASS_GOOD => "improves piece coordination and keeps the position sound",
            CLASS_BOOK => "develops naturally according to opening principles",
            _ => "",
        },
    };
    let advice = match class {
        CLASS_BRILLIANT => format!("is brilliant because it {reason}"),
        CLASS_GREAT => format!("is a great move because it {reason}"),
        CLASS_BEST => format!("is the best move because it {reason}"),
        CLASS_EXCELLENT => format!("is an excellent choice because it {reason}"),
        CLASS_GOOD => format!("is a good move because it {reason}"),
        CLASS_BOOK => format!("follows opening theory because it {reason}"),
        CLASS_TRICKY => "sets a tricky idea; calculate forcing replies before committing".to_owned(),
        CLASS_INACCURACY => {
            "is imprecise; a more forcing continuation would limit the opponent's counterplay"
                .to_owned()
        }
        CLASS_MISS => {
            "misses a stronger opportunity; compare forcing checks, captures, and threats"
                .to_owned()
        }
        CLASS_MISTAKE => {
            "is a mistake; check the opponent's forcing checks, captures, and threats before committing"
                .to_owned()
        }
        CLASS_BLUNDER => {
            "is a blunder; the opponent has a decisive forcing reply, so check every check, capture, and threat"
                .to_owned()
        }
        _ if token == b'l' => {
            "leaves material vulnerable; check whether the opponent can win a piece with a forcing reply"
                .to_owned()
        }
        _ => format!("keeps the position playable; {reason}"),
    };
    format!("{san} {advice}.")
}

/// Legacy flag-based commentary in the requested language.
pub fn commentary_lang(
    lang: Lang,
    class: usize,
    san: &str,
    sacrifice: bool,
    mate: bool,
    fork: bool,
    pin: bool,
    center: bool,
    loss: bool,
) -> String {
    if lang == Lang::En {
        return commentary(class, san, sacrifice, mate, fork, pin, center, loss);
    }
    let positive_class = matches!(
        class,
        CLASS_BRILLIANT | CLASS_GREAT | CLASS_BEST | CLASS_EXCELLENT | CLASS_GOOD | CLASS_BOOK
    );
    let mate = mate && class != CLASS_BOOK;
    let prompt = prompt(class, sacrifice, mate, fork, pin, center, loss);
    let target = target_token(sacrifice, mate, fork, pin, center, loss && !positive_class);
    let token = coach_token(&prompt, &[target, b'g']);
    let reason = match token {
        b'm' => "atağı zorlayıcı tutar ve mat tehdidi oluşturur",
        b's' => "fedayı kalıcı bir inisiyatife dönüştürür",
        b'f' => "birden fazla hedefe çatal atar",
        b'p' => "açmazı güçlendirir ve savunucuyu kısıtlar",
        b'c' => "merkez kontrolünü güçlendirir ve taşlarınızı etkinleştirir",
        _ => match class {
            CLASS_BRILLIANT => "fedayı zorlayıcı bir saldırıya dönüştürür",
            CLASS_GREAT => "inisiyatifi korur ve rakibi baskı altında tutar",
            CLASS_BEST => "en güçlü devam yolunu bulur ve konumu kontrol altında tutar",
            CLASS_EXCELLENT => "taş etkinliğini artırırken üstünlüğü korur",
            CLASS_GOOD => "taş koordinasyonunu geliştirir ve konumu sağlam tutar",
            CLASS_BOOK => "açılış ilkelerine uygun doğal bir gelişim sağlar",
            _ => "konumu oynanabilir tutar",
        },
    };
    let advice = match class {
        CLASS_BRILLIANT => format!("harika bir hamledir; çünkü {reason}"),
        CLASS_GREAT => format!("çok güçlü bir hamledir; çünkü {reason}"),
        CLASS_BEST => format!("en iyi hamledir; çünkü {reason}"),
        CLASS_EXCELLENT => format!("çok iyi bir tercihtir; çünkü {reason}"),
        CLASS_GOOD => format!("sağlam bir hamledir; çünkü {reason}"),
        CLASS_BOOK => format!("açılış teorisine uygundur; çünkü {reason}"),
        CLASS_TRICKY => {
            "taktik bir tuzak kurar; karar vermeden önce zorlayıcı yanıtları hesaplayın".to_owned()
        }
        CLASS_INACCURACY => {
            "tam isabetli değildir; daha zorlayıcı bir devam yolu rakibin karşı oyununu sınırlardı"
                .to_owned()
        }
        CLASS_MISS => {
            "daha güçlü bir fırsatı kaçırır; zorlayıcı şahları, alışları ve tehditleri karşılaştırın"
                .to_owned()
        }
        CLASS_MISTAKE => {
            "bir hatadır; karar vermeden önce rakibin zorlayıcı şahlarını, alışlarını ve tehditlerini kontrol edin"
                .to_owned()
        }
        CLASS_BLUNDER => {
            "büyük hatadır; rakibin belirleyici bir zorlayıcı yanıtı vardır, bu yüzden her şahı, alışı ve tehdidi kontrol edin"
                .to_owned()
        }
        _ if token == b'l' => {
            "materyali savunmasız bırakır; rakibin zorlayıcı bir yanıtla bir taş kazanıp kazanamayacağını kontrol edin"
                .to_owned()
        }
        _ => format!("konumu oynanabilir tutar; {reason}"),
    };
    format!("{san} {advice}.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grad_matches_finite_difference() {
        let (t, d, hid) = (4, 8, 12);
        let mut m = Transformer::new(t, d, hid, 2, 2, 2, 7);
        let inp = [1u8, 2, 3, 4, 200, 100, 50, 25];
        let tgt = [2u8, 3, 4, 5, 100, 50, 25, 9];
        m.g.fill(0.0);
        m.forward_backward(&inp, &tgt, 1.0 / 8.0);
        let ana = m.g.clone();
        let (a, b) = (lo(0, d, hid), lo(1, d, hid));
        let probe = [
            d + 3,
            200 * d + 1,
            a.g1 + 1,
            a.wq + 3,
            a.wk + 10,
            a.wv + 7,
            a.wo + 20,
            a.g2 + 2,
            a.wg + 30,
            a.wu + 11,
            a.wd + 40,
            b.wq + 5,
            b.wd + 9,
            m.p.len() - 3,
        ];
        let eps = 1e-2f32;
        for &i in &probe {
            let orig = m.p[i];
            m.p[i] = orig + eps;
            let lp = m.forward_backward(&inp, &tgt, 0.0);
            m.p[i] = orig - eps;
            let lm = m.forward_backward(&inp, &tgt, 0.0);
            m.p[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - ana[i]).abs() < 2e-3,
                "param {i}: sayısal {num} analitik {}",
                ana[i]
            );
        }
    }

    #[test]
    fn embedded_coach_is_valid_compact_hlm2_and_predicts_allowed_tokens() {
        let model = Transformer::load_bytes(EMBEDDED).unwrap();
        assert_eq!(model.shape(), [64, 64, 172, 4, 2]);
        assert!(EMBEDDED.len() < 500_000);
        let token = coach_token("C2S1M0F0P0L0T", b"smfpcl");
        assert!(b"smfpcl".contains(&token));
        assert!(commentary(2, "Nf3", false, false, false, false, true, false).contains("Nf3"));
    }

    #[test]
    fn coach_targets_cover_all_requested_tactical_explanations() {
        assert_eq!(target_token(false, true, false, false, false, false), b'm');
        assert_eq!(target_token(true, false, false, false, false, false), b's');
        assert_eq!(target_token(false, false, true, false, false, false), b'f');
        assert_eq!(target_token(false, false, false, true, false, false), b'p');
        assert_eq!(target_token(false, false, false, false, true, false), b'c');
        assert_eq!(target_token(false, false, false, false, false, true), b'l');
    }

    #[test]
    fn best_move_commentary_never_uses_error_or_vulnerability_warnings() {
        let advice =
            commentary(CLASS_BEST, "b5", false, false, false, false, false, true).to_lowercase();
        assert!(advice.contains("b5 is the best move because it"));
        assert!(!advice.contains("vulnerable"));
        assert!(!advice.contains("mistake"));
    }

    fn context<'a>(
        class: usize,
        san: &'a str,
        before_cp: i32,
        after_cp: i32,
        second_best_cp: Option<i32>,
        sacrifice_cp: i32,
        pawn_move: bool,
    ) -> CoachContext<'a> {
        let side = Color::White;
        let before_win = player_win_pct(f64::from(before_cp), side);
        let after_win = player_win_pct(f64::from(after_cp), side);
        CoachContext {
            class,
            san,
            before_cp,
            after_cp,
            second_best_cp,
            sacrifice_cp,
            pawn_move,
            win_loss: (before_win - after_win).max(0.0),
            side,
            is_mate: false,
            mate: false,
            fork: false,
            pin: true,
            center: false,
            loss: sacrifice_cp > 0 || after_win + 20.0 < before_win,
        }
    }

    #[test]
    fn dramatic_brilliant_and_game_flip_blunder_produce_distinct_dynamic_reactions() {
        // 30. h6 !!: a pawn push that appears to hang a rook, yet is the only winning move.
        let hidden = context(CLASS_BRILLIANT, "h6", 520, 520, Some(-250), 500, true);
        assert_eq!(
            reaction_intensity(&hidden),
            ReactionIntensity::DramaticBrilliant
        );
        assert_eq!(target_enriched(&hidden), b'h');
        assert_eq!(coach_token(&prompt_enriched(&hidden), ALL_TARGETS), b'h');
        let hidden_text = commentary_for_context(&hidden);
        assert!(hidden_text.starts_with("h6 is a hidden masterpiece;"));
        assert!(hidden_text.contains("looks like a blunder at first glance"));
        assert!(hidden_text.contains("helpless mating net"));
        assert!(!hidden_text.contains("eval bar"));

        // A game-flipping blunder reverses the eval bar from a winning position
        // (61% -> 30% player win%): the dramatic shock reaction is intensity-gated.
        let flip = context(CLASS_BLUNDER, "Qd5??", 130, -230, Some(120), 0, false);
        assert_eq!(
            reaction_intensity(&flip),
            ReactionIntensity::GameFlipBlunder
        );
        assert_eq!(target_enriched(&flip), b'v');
        let flip_prompt = prompt_enriched(&flip);
        assert!(flip_prompt.contains("I2") && flip_prompt.contains("W3"));
        let flip_text = commentary_for_context(&flip);
        assert!(flip_text.starts_with("Qd5?? is a game-flipping blunder;"));
        assert!(flip_text.contains("winning or equal position upside down"));
        assert!(flip_text.contains("eval bar to the opponent"));
        assert!(!flip_text.contains("hidden masterpiece"));

        // Clean tactical sacrifices and slips in difficult positions stay distinct.
        let clean = context(CLASS_BRILLIANT, "Bxf7", 120, 120, Some(90), 300, false);
        assert_eq!(
            reaction_intensity(&clean),
            ReactionIntensity::CleanBrilliant
        );
        assert_eq!(target_enriched(&clean), b't');
        let clean_text = commentary_for_context(&clean);
        assert!(clean_text.contains("brilliant tactical sacrifice"));
        assert!(!clean_text.contains("blunder at first glance"));

        let slip = context(CLASS_BLUNDER, "a6?", -120, -360, Some(-100), 0, true);
        assert_eq!(reaction_intensity(&slip), ReactionIntensity::SlipBlunder);
        assert_eq!(target_enriched(&slip), b'r');
        let slip_text = commentary_for_context(&slip);
        assert!(slip_text.contains("already difficult position"));
        assert!(slip_text.contains("regroup"));
        assert!(!slip_text.contains("game-flipping"));
    }

    #[test]
    fn contextual_commentary_for_good_classes_never_emits_error_warnings() {
        for (class, before, after, second) in [
            (CLASS_GREAT, -100, 60, Some(-350)),
            (CLASS_BEST, 60, 65, Some(-20)),
            (CLASS_EXCELLENT, 80, 70, Some(20)),
            (CLASS_GOOD, 30, 25, Some(10)),
            (CLASS_BOOK, 0, 0, None),
        ] {
            let ctx = context(class, "Nf3", before, after, second, 0, false);
            let text = commentary_for_context(&ctx).to_lowercase();
            assert!(text.starts_with("nf3 "), "class {class}: {text}");
            for warning in ["blunder", "mistake", "vulnerable", "imprecise", "eval bar"] {
                assert!(
                    !text.contains(warning),
                    "class {class} warned '{warning}': {text}"
                );
            }
        }
    }

    #[test]
    fn book_opening_move_never_claims_mating_threat_or_forcing_attack() {
        let mut book = context(CLASS_BOOK, "e4", 0, 12, None, 0, true);
        book.center = true;
        book.mate = true; // a check-like flag must still not trigger tactical Book language
        assert_eq!(book.has_mate_score(), false);
        assert_eq!(target_enriched(&book), b'c');
        let text = commentary_for_context(&book);
        assert!(text.starts_with("e4 follows opening theory because it"));
        assert!(
            text.contains("center")
                || text.contains("opening principles")
                || text.contains("active squares")
        );
        for forbidden in ["mating threat", "mat tehdidi", "keeps the attack forcing"] {
            assert!(
                !text.contains(forbidden),
                "Book emitted '{forbidden}': {text}"
            );
        }

        // Even with an actual mate score, Book stays on clean theory/development wording.
        book.is_mate = true;
        assert!(book.has_mate_score());
        assert_ne!(target_enriched(&book), b'm');
        let book_mate_text = commentary_for_context(&book);
        assert!(book_mate_text.starts_with("e4 follows opening theory because it"));
        for forbidden in ["mating threat", "mat tehdidi", "keeps the attack forcing"] {
            assert!(
                !book_mate_text.contains(forbidden),
                "Book emitted '{forbidden}': {book_mate_text}"
            );
        }

        // Development and theory tokens also produce clean opening sentences.
        for token in b"bce" {
            let advice = contextual_advice(CLASS_BOOK, *token);
            assert!(advice.starts_with("follows opening theory because it"));
            assert!(!advice.contains("mating threat"));
            assert!(!advice.contains("keeps the attack forcing"));
        }
        let legacy = commentary(CLASS_BOOK, "e4", false, true, false, false, true, false);
        assert!(legacy.starts_with("e4 follows opening theory because it"));
        assert!(!legacy.contains("mating threat"));
        assert!(!legacy.contains("keeps the attack forcing"));
    }

    #[test]
    fn mating_threat_requires_real_mate_score() {
        // No mate score: a tactical check flag must never produce mating-threat language.
        for class in [
            CLASS_BRILLIANT,
            CLASS_GREAT,
            CLASS_BEST,
            CLASS_EXCELLENT,
            CLASS_GOOD,
            CLASS_BOOK,
            CLASS_TRICKY,
            CLASS_INACCURACY,
            CLASS_MISS,
            CLASS_MISTAKE,
            CLASS_BLUNDER,
        ] {
            let mut ctx = context(class, "Qh5", 120, 180, Some(110), 0, false);
            ctx.mate = true;
            assert!(!ctx.has_mate_score());
            assert_ne!(target_enriched(&ctx), b'm');
            let text = commentary_for_context(&ctx);
            for forbidden in ["mating threat", "mat tehdidi", "keeps the attack forcing"] {
                assert!(
                    !text.contains(forbidden),
                    "class {class} emitted '{forbidden}' without mate score: {text}"
                );
            }
        }

        // A real mate score (is_mate or |after_cp| >= 900) unlocks the mate explanation.
        let mut mate_flag = context(CLASS_BEST, "Qh7#", 120, 9_100, Some(110), 0, false);
        mate_flag.is_mate = true;
        assert!(mate_flag.has_mate_score());
        assert_eq!(target_enriched(&mate_flag), b'm');
        assert!(contextual_advice(CLASS_BEST, b'm').contains("mating threat"));

        let mut mate_cp = context(CLASS_GREAT, "Qh7#", 120, 920, Some(110), 0, false);
        mate_cp.mate = true;
        assert!(mate_cp.has_mate_score());
        assert_eq!(target_enriched(&mate_cp), b'm');
    }

    #[test]
    fn turkish_commentary_covers_all_classes_without_english_template_leaks() {
        const CLASSES: [usize; 11] = [
            CLASS_BRILLIANT,
            CLASS_GREAT,
            CLASS_BEST,
            CLASS_EXCELLENT,
            CLASS_GOOD,
            CLASS_BOOK,
            CLASS_TRICKY,
            CLASS_INACCURACY,
            CLASS_MISS,
            CLASS_MISTAKE,
            CLASS_BLUNDER,
        ];
        const ENGLISH_LEAKS: [&str; 12] = [
            " is ",
            " because ",
            " the ",
            "best move",
            "great move",
            "brilliant",
            "blunder",
            "mistake",
            "opening theory",
            "mating threat",
            "keeps the attack forcing",
            "eval bar",
        ];

        for class in CLASSES {
            let ctx = context(class, "Nf3", 40, 35, Some(20), 0, false);
            let tr = commentary_for_context_lang(&ctx, Lang::Tr);
            let en = commentary_for_context_lang(&ctx, Lang::En);
            assert!(tr.starts_with("Nf3 "), "class {class}: {tr}");
            assert_ne!(tr, en, "class {class} must not reuse English text");
            let lower = tr.to_lowercase();
            for leak in ENGLISH_LEAKS {
                assert!(!lower.contains(leak), "class {class} leaked '{leak}': {tr}");
            }
            for &token in ALL_TARGETS {
                let advice = contextual_advice_tr(class, token);
                assert!(!advice.is_empty(), "class {class} token {token}");
                let lower = advice.to_lowercase();
                for leak in ENGLISH_LEAKS {
                    assert!(
                        !lower.contains(leak),
                        "class {class} token {token} leaked '{leak}': {advice}"
                    );
                }
            }
        }

        let mut no_mate = context(CLASS_BEST, "Qh5", 120, 180, Some(110), 0, false);
        no_mate.mate = true;
        assert!(!no_mate.has_mate_score());
        assert!(!commentary_for_context_lang(&no_mate, Lang::Tr).contains("mat tehdidi"));
        assert!(contextual_advice_tr(CLASS_BEST, b'm').contains("mat tehdidi"));
        assert!(commentary_lang(
            Lang::Tr,
            CLASS_BEST,
            "Nf3",
            false,
            false,
            false,
            true,
            false,
            false
        )
        .contains("en iyi hamledir"));
    }

    #[test]
    fn turkish_reaction_intensities_return_native_turkish() {
        let hidden = context(CLASS_BRILLIANT, "h6", 520, 520, Some(-250), 500, true);
        assert_eq!(
            reaction_intensity(&hidden),
            ReactionIntensity::DramaticBrilliant
        );
        let hidden_tr = commentary_for_context_lang(&hidden, Lang::Tr);
        assert!(hidden_tr.starts_with("h6 gizli bir şaheserdir;"));
        assert!(hidden_tr.contains("ilk bakışta büyük hata"));
        assert!(hidden_tr.contains("mat ağına"));
        assert!(!hidden_tr.contains("eval bar"));

        let clean = context(CLASS_BRILLIANT, "Bxf7", 120, 120, Some(90), 300, false);
        assert_eq!(
            reaction_intensity(&clean),
            ReactionIntensity::CleanBrilliant
        );
        let clean_tr = commentary_for_context_lang(&clean, Lang::Tr);
        assert!(clean_tr.contains("keskin bir taktik fedadır"));
        assert!(!clean_tr.contains("tactical sacrifice"));

        let flip = context(CLASS_BLUNDER, "Qd5", 130, -230, Some(120), 0, false);
        assert_eq!(
            reaction_intensity(&flip),
            ReactionIntensity::GameFlipBlunder
        );
        let flip_tr = commentary_for_context_lang(&flip, Lang::Tr);
        assert!(flip_tr.starts_with("Qd5 oyunu tersine çeviren büyük hatadır;"));
        assert!(flip_tr.contains("değerlendirme çubuğunu rakibe devreder"));
        assert!(!flip_tr.contains("game-flipping"));

        let slip = context(CLASS_BLUNDER, "a6", -120, -360, Some(-100), 0, true);
        assert_eq!(reaction_intensity(&slip), ReactionIntensity::SlipBlunder);
        let slip_tr = commentary_for_context_lang(&slip, Lang::Tr);
        assert!(slip_tr.contains("zaten zor bir konumdaki büyük hatadır"));
        assert!(slip_tr.contains("yeniden düzenlenin"));
        assert!(!slip_tr.contains("regroup"));

        let balanced = context(CLASS_BEST, "Nf3", 60, 65, Some(50), 0, false);
        assert_eq!(reaction_intensity(&balanced), ReactionIntensity::Balanced);
        let balanced_tr = commentary_for_context_lang(&balanced, Lang::Tr);
        assert!(balanced_tr.starts_with("Nf3 en iyi hamledir; çünkü"));
        assert!(!balanced_tr.contains("is the best move"));
    }
}
