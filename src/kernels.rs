const PAR_MIN: usize = 1 << 16;

#[cfg(has_nasm_kernels)]
extern "C" {
    #[link_name = "axpy_f32"]
    fn nasm_axpy_f32(y: *mut f32, x: *const f32, a: f32, n: usize);
    #[link_name = "dot_f32"]
    fn nasm_dot_f32(a: *const f32, b: *const f32, n: usize) -> f32;
}

#[cfg(has_nasm_kernels)]
#[inline]
fn nasm_available() -> bool {
    #[cfg(all(has_nasm_kernels, target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("fma")
    }
}

#[inline]
fn axpy_rust(y: &mut [f32], x: &[f32], a: f32) {
    for (dst, src) in y.iter_mut().zip(x) {
        *dst += a * src;
    }
}

fn dot_rust(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(target_arch = "aarch64")]
fn axpy_neon(y: &mut [f32], x: &[f32], a: f32) {
    use std::arch::aarch64::*;
    let split = y.len() & !3;
    for (dst, src) in y[..split].chunks_exact_mut(4).zip(x[..split].chunks_exact(4)) {
        // SAFETY: NEON is baseline on aarch64; both chunks hold exactly 4 f32.
        unsafe {
            let sum = vfmaq_n_f32(vld1q_f32(dst.as_ptr()), vld1q_f32(src.as_ptr()), a);
            vst1q_f32(dst.as_mut_ptr(), sum);
        }
    }
    axpy_rust(&mut y[split..], &x[split..], a);
}

#[cfg(target_arch = "aarch64")]
fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let split = a.len() & !15;
    // SAFETY: NEON is baseline on aarch64.
    let mut acc = unsafe { [vdupq_n_f32(0.0); 4] };
    for (ca, cb) in a[..split].chunks_exact(16).zip(b[..split].chunks_exact(16)) {
        for (i, sum) in acc.iter_mut().enumerate() {
            // SAFETY: each chunk holds 16 f32, so offsets 0..16 are in bounds.
            unsafe {
                *sum = vfmaq_f32(
                    *sum,
                    vld1q_f32(ca.as_ptr().add(4 * i)),
                    vld1q_f32(cb.as_ptr().add(4 * i)),
                );
            }
        }
    }
    // SAFETY: NEON is baseline on aarch64.
    let head = unsafe { vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]))) };
    head + dot_rust(&a[split..], &b[split..])
}

pub fn axpy_f32(y: &mut [f32], x: &[f32], a: f32) {
    assert_eq!(y.len(), x.len());
    #[cfg(has_nasm_kernels)]
    if nasm_available() {
        // SAFETY: the NASM routine operates on exactly the validated slice lengths.
        unsafe { nasm_axpy_f32(y.as_mut_ptr(), x.as_ptr(), a, y.len()) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    axpy_neon(y, x, a);
    #[cfg(not(target_arch = "aarch64"))]
    axpy_rust(y, x, a);
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(has_nasm_kernels)]
    if nasm_available() {
        // SAFETY: the NASM routine reads exactly the validated slice lengths.
        return unsafe { nasm_dot_f32(a.as_ptr(), b.as_ptr(), a.len()) };
    }
    #[cfg(target_arch = "aarch64")]
    return dot_neon(a, b);
    #[cfg(not(target_arch = "aarch64"))]
    dot_rust(a, b)
}

fn par_rows(
    c: &mut [f32],
    row_len: usize,
    rows: usize,
    work: usize,
    f: impl Fn(usize, &mut [f32]) + Sync,
) {
    let nt = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(rows);
    if nt <= 1 || work < PAR_MIN {
        f(0, c);
        return;
    }
    let per = rows.div_ceil(nt);
    std::thread::scope(|scope| {
        for (thread, block) in c.chunks_mut(per * row_len).enumerate() {
            let f = &f;
            scope.spawn(move || f(thread * per, block));
        }
    });
}

pub fn gemm_acc(c: &mut [f32], a: &[f32], b: &[f32], m: usize, k: usize, n: usize) {
    assert!(c.len() == m * n && a.len() == m * k && b.len() == k * n);
    if c.is_empty() {
        return;
    }
    par_rows(c, n, m, m * k * n, |i0, cb| {
        for (local_row, row) in cb.chunks_mut(n).enumerate() {
            let i = i0 + local_row;
            for p in 0..k {
                axpy_f32(row, &b[p * n..(p + 1) * n], a[i * k + p]);
            }
        }
    });
}

pub fn gemm_bt_acc(c: &mut [f32], a: &[f32], b: &[f32], m: usize, n: usize, k: usize) {
    assert!(c.len() == m * k && a.len() == m * n && b.len() == k * n);
    if c.is_empty() {
        return;
    }
    par_rows(c, k, m, m * n * k, |i0, cb| {
        for (local_row, row) in cb.chunks_mut(k).enumerate() {
            let arow = &a[(i0 + local_row) * n..(i0 + local_row + 1) * n];
            for p in 0..k {
                row[p] += dot_f32(arow, &b[p * n..(p + 1) * n]);
            }
        }
    });
}

pub fn gemm_at_acc(c: &mut [f32], a: &[f32], b: &[f32], m: usize, k: usize, n: usize) {
    assert!(c.len() == k * n && a.len() == m * k && b.len() == m * n);
    if c.is_empty() {
        return;
    }
    par_rows(c, n, k, m * k * n, |p0, cb| {
        for (local_row, row) in cb.chunks_mut(n).enumerate() {
            let p = p0 + local_row;
            for i in 0..m {
                axpy_f32(row, &b[i * n..(i + 1) * n], a[i * k + p]);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    fn close(actual: &[f32], expected: &[f32]) {
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-3, "{a} != {b}");
        }
    }

    #[test]
    fn axpy_and_dot_match_rust_reference_with_tails() {
        for n in [0, 1, 7, 8, 31, 32, 37, 131] {
            let x = values(n, 1);
            let mut got = values(n, 2);
            let mut expected = got.clone();
            axpy_rust(&mut expected, &x, 0.375);
            axpy_f32(&mut got, &x, 0.375);
            close(&got, &expected);
            let expected_dot = dot_rust(&x, &got);
            assert!((dot_f32(&x, &got) - expected_dot).abs() < 1e-3);
        }
    }

    #[test]
    fn matrix_kernels_match_scalar_reference() {
        for &(m, k, n) in &[(3, 5, 13), (4, 37, 70), (2, 33, 8), (5, 9, 131)] {
            let a = values(m * k, 1);
            let b = values(k * n, 2);
            let mut expected = vec![0.0; m * n];
            for i in 0..m {
                for p in 0..k {
                    for j in 0..n {
                        expected[i * n + j] += a[i * k + p] * b[p * n + j];
                    }
                }
            }
            let mut got = vec![0.0; m * n];
            gemm_acc(&mut got, &a, &b, m, k, n);
            close(&got, &expected);

            let dy = values(m * n, 3);
            let w = values(k * n, 4);
            let mut expected = vec![0.0; m * k];
            for i in 0..m {
                for p in 0..k {
                    for j in 0..n {
                        expected[i * k + p] += dy[i * n + j] * w[p * n + j];
                    }
                }
            }
            let mut got = vec![0.0; m * k];
            gemm_bt_acc(&mut got, &dy, &w, m, n, k);
            close(&got, &expected);

            let x = values(m * k, 5);
            let mut expected = vec![0.0; k * n];
            for p in 0..k {
                for i in 0..m {
                    for j in 0..n {
                        expected[p * n + j] += x[i * k + p] * dy[i * n + j];
                    }
                }
            }
            let mut got = vec![0.0; k * n];
            gemm_at_acc(&mut got, &x, &dy, m, k, n);
            close(&got, &expected);
        }
    }

    #[test]
    fn parallel_matrix_kernel_matches_scalar_reference() {
        let (m, k, n) = (64, 50, 70);
        let a = values(m * k, 7);
        let b = values(k * n, 8);
        let mut expected = vec![0.0; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    expected[i * n + j] += a[i * k + p] * b[p * n + j];
                }
            }
        }
        let mut got = vec![0.0; m * n];
        gemm_acc(&mut got, &a, &b, m, k, n);
        close(&got, &expected);
    }
}
