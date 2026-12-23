//! The roots of `det(G + s C) = 0`, for pole-zero analysis.
//!
//! `C` is usually singular (most nodes have no capacitance), so the
//! determinant's degree is less than the matrices' size and a general
//! eigenvalue solver gives some of its "infinite" eigenvalues as large
//! finite ones. Here the structure is decided first:
//!
//! 1. [`reduce`] takes out everything that doesn't add to the degree, with
//!    row and column operations that keep the finite roots: algebraic
//!    equations (rows with no `s`), then constraints between states, such as
//!    a loop of capacitors and voltage sources. What is left is `A - s I`,
//!    whose size is the degree. The number of roots at exactly zero comes
//!    from the same reduction with `G` and `C` swapped.
//! 2. The eigenvalues of `A` are starting points for all roots, which are
//!    then refined together on the original matrices (Aberth's method: a
//!    Newton step on the determinant, with the other roots divided out).
//!
//! A simple root is accurate to about rounding times its own sensitivity. A
//! root repeated `m` times is only as accurate as the `m`-th root of that,
//! which is inherent: that much rounding in the matrices moves it so far.
//!
//! Everything is dense, and refining each of `d` roots takes a few
//! factorizations of the `n` by `n` matrices, so the time grows as `d n^3`:
//! fine for the hundreds of nodes a pole-zero analysis is readable for, not
//! for thousands.

use crate::{pow2_recip, Matrix};
use faer::c64;
use std::fmt;

/// A value is zero when it is below this times the magnitudes that were
/// summed to make it: what cancellation leaves.
const ZERO: f64 = 16.0 * f64::EPSILON;

/// Rounds of refinement. Three or four are usual; a repeated root takes
/// more.
const MAX_ROUNDS: usize = 100;

/// The largest last correction, relative to its root, of an accepted answer.
const MAX_CORRECTION: f64 = 1e-4;

/// Why [`roots`] has no answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PencilError {
    /// The determinant is zero for every `s`.
    Singular,
    /// The refinement didn't settle, or a value isn't finite.
    NoConvergence,
}

impl fmt::Display for PencilError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PencilError::Singular => "the determinant is zero at every frequency",
            PencilError::NoConvergence => "the roots of the determinant could not be found",
        })
    }
}

impl std::error::Error for PencilError {}

/// Every finite `s` with `det(G + s C) = 0`, as (real, imaginary), repeated
/// roots repeated, by increasing magnitude. Roots at zero are exactly zero.
/// Complex ones come in exactly conjugate pairs, next to each other, the one
/// with the positive imaginary part first.
///
/// # Panics
///
/// If `g` and `c` differ in size.
pub fn roots(g: &Matrix, c: &Matrix) -> Result<Vec<(f64, f64)>, PencilError> {
    assert_eq!(g.n(), c.n(), "matrices of different sizes");
    let n = g.n();
    if g.a.iter().chain(&c.a).any(|v| !v.is_finite()) {
        return Err(PencilError::NoConvergence);
    }
    let (g, c, sigma) = scale(g, c);
    let a = reduce(Pencil::new(&g, &c))?;
    let degree = a.len();
    let zeros = n - reduce(Pencil::new(&c, &g))?.len();
    let mut s = eigenvalues(&a)?;
    s.sort_by(|a, b| abs(*a).total_cmp(&abs(*b)));
    s[..zeros].fill(c64::new(0.0, 0.0));
    refine(&g, &c, &mut s, zeros)?;
    let s = pair(&s)?;
    debug_assert_eq!(s.len(), degree);
    Ok(s.iter().map(|z| (z.re * sigma, z.im * sigma)).collect())
}

/// `G` and `C` with rows and columns scaled by powers of two, and `C` by the
/// returned power of two, so that their entries are of order 1: roots in the
/// scaled problem are in units of that factor.
fn scale(g: &Matrix, c: &Matrix) -> (Matrix, Matrix, f64) {
    let n = g.n();
    let mean_log = |m: &Matrix| {
        let logs: Vec<f64> =
            m.a.iter()
                .filter(|v| **v != 0.0)
                .map(|v| v.abs().log2())
                .collect();
        logs.iter().sum::<f64>() / logs.len().max(1) as f64
    };
    let sigma = 2f64.powi((mean_log(g) - mean_log(c)).round().clamp(-500.0, 500.0) as i32);
    let (mut g, mut c) = (g.clone(), c.clone());
    c.a.iter_mut().for_each(|v| *v *= sigma);
    for _ in 0..3 {
        for by_row in [true, false] {
            for i in 0..n {
                let at = |j: usize| if by_row { i * n + j } else { j * n + i };
                let most = (0..n).fold(0.0_f64, |m, j| {
                    m.max(g.a[at(j)].abs()).max(c.a[at(j)].abs())
                });
                if most > 0.0 {
                    let f = pow2_recip(most);
                    for j in 0..n {
                        g.a[at(j)] *= f;
                        c.a[at(j)] *= f;
                    }
                }
            }
        }
    }
    (g, c, sigma)
}

/// A number and the sum of the magnitudes it was made from, which bounds
/// its rounding error in units of `f64::EPSILON`.
#[derive(Debug, Clone, Copy, Default)]
struct Tracked {
    v: f64,
    size: f64,
}

impl Tracked {
    /// `self / p`, with the rounding error both bring to it.
    fn over(self, p: Tracked) -> Tracked {
        let v = self.v / p.v;
        Tracked {
            v,
            size: (self.size + v.abs() * p.size) / p.v.abs(),
        }
    }

    fn is_zero(self) -> bool {
        self.v.abs() <= ZERO * self.size
    }

    /// `self -= f * x`.
    fn sub(&mut self, f: Tracked, x: Tracked) {
        self.v -= f.v * x.v;
        self.size += f.v.abs() * x.size + f.size * x.v.abs();
    }
}

/// `G + s C`, with entry `(r, c)` as `[G, C]`, while it is being reduced.
struct Pencil {
    rows: Vec<Vec<[Tracked; 2]>>,
}

const G: usize = 0;
const C: usize = 1;

impl Pencil {
    fn new(g: &Matrix, c: &Matrix) -> Pencil {
        let t = |v: f64| Tracked { v, size: v.abs() };
        let n = g.n();
        Pencil {
            rows: (0..n)
                .map(|i| (0..n).map(|j| [t(g.get(i, j)), t(c.get(i, j))]).collect())
                .collect(),
        }
    }

    fn n(&self) -> usize {
        self.rows.len()
    }

    /// The largest entry of part `part` in rows and columns `from..`, if
    /// any isn't zero.
    fn pivot(&self, part: usize, from: usize) -> Option<(usize, usize)> {
        let mut best = None;
        let mut most = 0.0;
        for (i, row) in self.rows.iter().enumerate().skip(from) {
            for (j, e) in row.iter().enumerate().skip(from) {
                if !e[part].is_zero() && e[part].v.abs() > most {
                    most = e[part].v.abs();
                    best = Some((i, j));
                }
            }
        }
        best
    }

    /// `row to -= f * row from`.
    fn sub_row(&mut self, to: usize, f: Tracked, from: usize) {
        let source = std::mem::take(&mut self.rows[from]);
        for (e, x) in self.rows[to].iter_mut().zip(&source) {
            e[G].sub(f, x[G]);
            e[C].sub(f, x[C]);
        }
        self.rows[from] = source;
    }

    /// `column to -= f * column from`.
    fn sub_col(&mut self, to: usize, f: Tracked, from: usize) {
        for row in &mut self.rows {
            let x = row[from];
            row[to][G].sub(f, x[G]);
            row[to][C].sub(f, x[C]);
        }
    }

    fn swap(&mut self, at: usize, (row, col): (usize, usize)) {
        self.rows.swap(at, row);
        for r in &mut self.rows {
            r.swap(at, col);
        }
    }

    /// Clear the rest of the row and column of the pivot at `(k, k)` of part
    /// `part`, in that part.
    fn clear_cross(&mut self, part: usize, k: usize) {
        let p = self.rows[k][k][part];
        for i in (0..self.n()).filter(|&i| i != k) {
            let v = self.rows[i][k][part];
            if v.v != 0.0 {
                self.sub_row(i, v.over(p), k);
                self.rows[i][k][part] = Tracked::default();
            }
        }
        for j in (0..self.n()).filter(|&j| j != k) {
            let v = self.rows[k][j][part];
            if v.v != 0.0 {
                self.sub_col(j, v.over(p), k);
                self.rows[k][j][part] = Tracked::default();
            }
        }
    }

    fn remove(&mut self, row: usize, col: usize) {
        self.rows.remove(row);
        for r in &mut self.rows {
            r.remove(col);
        }
    }
}

/// The matrix `A` whose eigenvalues are the finite roots of `det(G + s C)`.
fn reduce(mut p: Pencil) -> Result<Vec<Vec<f64>>, PencilError> {
    loop {
        // C to a diagonal of `rank` pivots, zero elsewhere.
        let mut rank = 0;
        while let Some(at) = p.pivot(C, rank) {
            p.swap(rank, at);
            p.clear_cross(C, rank);
            rank += 1;
        }
        for (i, row) in p.rows.iter_mut().enumerate() {
            for (j, e) in row.iter_mut().enumerate() {
                if i != j || i >= rank {
                    e[C] = Tracked::default();
                }
            }
        }
        // The equations and unknowns past `rank` have no s. Where one
        // determines an algebraic unknown, eliminate the two.
        while let Some(at) = p.pivot(G, rank) {
            p.swap(rank, at);
            p.clear_cross(G, rank);
            p.remove(rank, rank);
        }
        if p.n() == rank {
            return Ok(p
                .rows
                .iter()
                .enumerate()
                .map(|(i, row)| row.iter().map(|e| -e[G].v / row[i][C].v).collect())
                .collect());
        }
        // Any other says that a combination of the first `rank` unknowns is
        // zero: eliminate one of those with it, which leaves C less than
        // diagonal, and start again on the smaller pencil.
        for done in 0..p.n() - rank {
            // These equations are the last rows. Columns of states come
            // first, one fewer for each equation done.
            let states = rank.saturating_sub(done);
            let row = p.n() - 1;
            let size = |j: usize| p.rows[row][j][G].v.abs();
            let col = (0..states)
                .filter(|&j| !p.rows[row][j][G].is_zero())
                .max_by(|&a, &b| size(a).total_cmp(&size(b)))
                .ok_or(PencilError::Singular)?;
            let pivot = p.rows[row][col][G];
            for j in (0..states).filter(|&j| j != col) {
                let v = p.rows[row][j][G];
                if !v.is_zero() {
                    p.sub_col(j, v.over(pivot), col);
                }
            }
            p.remove(row, col);
        }
    }
}

fn abs(z: c64) -> f64 {
    z.re.hypot(z.im)
}

fn eigenvalues(a: &[Vec<f64>]) -> Result<Vec<c64>, PencilError> {
    if a.is_empty() {
        return Ok(Vec::new());
    }
    faer::Mat::from_fn(a.len(), a.len(), |i, j| a[i][j])
        .eigenvalues()
        .ok()
        .filter(|s| s.iter().all(|z| z.re.is_finite() && z.im.is_finite()))
        .ok_or(PencilError::NoConvergence)
}

/// `d/ds ln det(G + s C)`, the trace of `(G + s C)^-1 C`; `None` where the
/// matrix is singular to working precision.
fn log_derivative(g: &Matrix, c: &Matrix, s: c64) -> Option<c64> {
    let n = g.n();
    let mut m: Vec<c64> = g.a.iter().zip(&c.a).map(|(g, c)| g + s * *c).collect();
    let mut rhs: Vec<c64> = c.a.iter().map(|&c| c64::new(c, 0.0)).collect();
    // Gaussian elimination with partial pivoting, rows weighted by their
    // largest entry.
    let mut weight: Vec<f64> = (0..n)
        .map(|r| {
            m[r * n..(r + 1) * n]
                .iter()
                .fold(0.0_f64, |w, v| w.max(abs(*v)))
        })
        .collect();
    for k in 0..n {
        let size = |r: usize| abs(m[r * n + k]) / weight[r];
        let p = (k..n).max_by(|&a, &b| size(a).total_cmp(&size(b)))?;
        if abs(m[p * n + k]) == 0.0 || weight[p] == 0.0 {
            return None;
        }
        if p != k {
            for j in 0..n {
                m.swap(k * n + j, p * n + j);
                rhs.swap(k * n + j, p * n + j);
            }
            weight.swap(k, p);
        }
        let inv = m[k * n + k].inv();
        for r in k + 1..n {
            let f = m[r * n + k] * inv;
            if abs(f) == 0.0 {
                continue;
            }
            for j in k + 1..n {
                let v = m[k * n + j];
                m[r * n + j] -= f * v;
            }
            for j in 0..n {
                let v = rhs[k * n + j];
                rhs[r * n + j] -= f * v;
            }
        }
    }
    let mut trace = c64::new(0.0, 0.0);
    for j in 0..n {
        // Column j of the solution, down to its row j.
        let mut x = vec![c64::new(0.0, 0.0); n];
        for r in (j..n).rev() {
            let mut v = rhs[r * n + j];
            for k in r + 1..n {
                v -= m[r * n + k] * x[k];
            }
            x[r] = v * m[r * n + r].inv();
        }
        trace += x[j];
    }
    (trace.re.is_finite() && trace.im.is_finite()).then_some(trace)
}

/// Refine every root but the first `fixed`, which are exact.
fn refine(g: &Matrix, c: &Matrix, s: &mut [c64], fixed: usize) -> Result<(), PencilError> {
    // Each root's last correction, relative.
    let mut last = vec![f64::INFINITY; s.len()];
    let mut settled = vec![false; s.len()];
    for _ in 0..MAX_ROUNDS {
        for i in fixed..s.len() {
            if settled[i] {
                continue;
            }
            let Some(mut d) = log_derivative(g, c, s[i]) else {
                (settled[i], last[i]) = (true, 0.0);
                continue;
            };
            for (j, other) in s.iter().enumerate() {
                let gap = s[i] - other;
                if j != i && abs(gap) > 0.0 {
                    d -= gap.inv();
                }
            }
            let step = d.inv();
            if !(step.re.is_finite() && step.im.is_finite()) {
                return Err(PencilError::NoConvergence);
            }
            let size = abs(step) / abs(s[i]).max(f64::MIN_POSITIVE);
            // Rounding, not the iteration, sets the step once it is small
            // and stops shrinking: it is no improvement any more.
            if size <= MAX_CORRECTION && size >= 0.5 * last[i] {
                settled[i] = true;
                continue;
            }
            s[i] -= step;
            last[i] = size;
            settled[i] = size <= 4.0 * f64::EPSILON;
        }
        if settled[fixed..].iter().all(|&done| done) {
            break;
        }
    }
    if last[fixed..].iter().any(|&l| l > MAX_CORRECTION) {
        return Err(PencilError::NoConvergence);
    }
    for z in s {
        if z.im.abs() <= 16.0 * f64::EPSILON * z.re.abs() {
            z.im = 0.0;
        }
    }
    Ok(())
}

/// The roots of a real polynomial, `s` up to rounding, in the order [`roots`]
/// promises: rounding is taken out of what makes a pair or a real root.
fn pair(s: &[c64]) -> Result<Vec<c64>, PencilError> {
    let mut below: Vec<c64> = s.iter().copied().filter(|z| z.im < 0.0).collect();
    // Each root or pair, by its member that isn't below the real axis.
    let mut units = Vec::new();
    let mut alone = Vec::new();
    for &z in s.iter().filter(|z| z.im >= 0.0) {
        let gap = |w: &c64| abs(z - w.conj());
        let nearest = (0..below.len()).min_by(|&a, &b| gap(&below[a]).total_cmp(&gap(&below[b])));
        match nearest {
            _ if z.im == 0.0 => units.push(z),
            Some(k) if gap(&below[k]) <= MAX_CORRECTION * abs(z) => {
                let w = below.swap_remove(k);
                units.push(c64::new(0.5 * (z.re + w.re), 0.5 * (z.im - w.im)));
            }
            _ => alone.push(z),
        }
    }
    // A repeated real root scatters around the axis: one left without a
    // partner is real.
    for z in alone.into_iter().chain(below) {
        if z.im.abs() > MAX_CORRECTION * abs(z) {
            return Err(PencilError::NoConvergence);
        }
        units.push(c64::new(z.re, 0.0));
    }
    units.sort_by(|a, b| abs(*a).total_cmp(&abs(*b)).then(a.re.total_cmp(&b.re)));
    Ok(units
        .into_iter()
        .flat_map(|z| std::iter::once(z).chain((z.im != 0.0).then(|| z.conj())))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: &[&[f64]]) -> Matrix {
        let mut m = Matrix::zeros(rows.len());
        for (r, row) in rows.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                m.add(r, c, v);
            }
        }
        m
    }

    fn close(got: &[(f64, f64)], want: &[(f64, f64)], rel: f64) {
        assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
        for (g, w) in got.iter().zip(want) {
            let err = (g.0 - w.0).hypot(g.1 - w.1);
            assert!(err <= rel * w.0.hypot(w.1), "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn diagonal_roots_across_fifteen_decades() {
        // 1 + s/p for p = 1, 1e5, 1e10, 1e15.
        let mut g = Matrix::zeros(4);
        let mut c = Matrix::zeros(4);
        let want: Vec<(f64, f64)> = (0..4).map(|k| (-(10f64.powi(5 * k)), 0.0)).collect();
        for (k, w) in want.iter().enumerate() {
            g.add(k, k, 1.0);
            c.add(k, k, -1.0 / w.0);
        }
        close(&roots(&g, &c).unwrap(), &want, 1e-12);
    }

    #[test]
    fn coupled_stiff_ladder_matches_its_polynomial() {
        // Two RC sections: 1k, 1u, then 1meg, 1p. s² t1 t2 + s (t1 + t2 +
        // R1 C2) + 1 = 0.
        let (g1, c1, g2, c2) = (1e-3, 1e-6, 1e-6, 1e-12);
        let g = matrix(&[&[g1 + g2, -g2], &[-g2, g2]]);
        let c = matrix(&[&[c1, 0.0], &[0.0, c2]]);
        let (a, b) = (c1 / g1 * c2 / g2, c1 / g1 + c2 / g2 + c2 / g1);
        let q = -0.5 * (b + (b * b - 4.0 * a).sqrt());
        close(
            &roots(&g, &c).unwrap(),
            &[(1.0 / q, 0.0), (q / a, 0.0)],
            1e-12,
        );
    }

    #[test]
    fn complex_pair_and_exact_zero() {
        // s (s² + 2 s + 5): companion form.
        let g = matrix(&[&[0.0, -1.0, 0.0], &[0.0, 0.0, -1.0], &[0.0, 5.0, 2.0]]);
        let c = matrix(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0]]);
        let r = roots(&g, &c).unwrap();
        assert_eq!(r[0], (0.0, 0.0));
        close(&r[1..], &[(-1.0, 2.0), (-1.0, -2.0)], 1e-14);
    }

    #[test]
    fn constrained_states_lower_the_degree() {
        // A voltage source across a capacitor (index 2): node 1 driven, its
        // capacitor adds no root; node 2 has R = 1, C = 0.5 to node 1 and
        // C = 0.5 to ground, so one root at -1.
        let g = matrix(&[&[1.0, -1.0, 1.0], &[-1.0, 1.0, 0.0], &[1.0, 0.0, 0.0]]);
        let c = matrix(&[&[3.5, -0.5, 0.0], &[-0.5, 1.0, 0.0], &[0.0, 0.0, 0.0]]);
        close(&roots(&g, &c).unwrap(), &[(-1.0, 0.0)], 1e-14);
        // No dynamics at all.
        let g = matrix(&[&[2.0]]);
        assert_eq!(roots(&g, &matrix(&[&[0.0]])).unwrap(), []);
    }

    #[test]
    fn rounding_in_a_capacitor_loop_makes_no_spurious_root() {
        // Capacitors 0.1, 0.2, 0.3 in a triangle, floating, with 1 S from
        // each node to ground: the triangle's matrix has rank 2, and its
        // diagonal (0.1 + 0.2 and so on) is rounded.
        let (a, b, d) = (0.1, 0.2, 0.3);
        let g = matrix(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0]]);
        let c = matrix(&[&[a + b, -a, -b], &[-a, a + d, -d], &[-b, -d, b + d]]);
        assert_eq!(roots(&g, &c).unwrap().len(), 2);
        // Swapped, that is a root at zero, and exactly there.
        let r = roots(&c, &g).unwrap();
        assert_eq!(r[0], (0.0, 0.0));
        assert!(r[1].0 < -0.1);
    }

    #[test]
    fn rounding_in_an_elimination_factor_makes_no_spurious_root() {
        // Capacitors of 71.5n and 26.9p meeting at a node: the second is
        // near the rounding of the first's row when that is eliminated.
        // Unknowns v1..v4 and the current of a source at node 1.
        let (g1, g2, g3) = (1.0 / 23.2, 1.0 / 18.8, 1.0 / 14e3);
        let (c1, c2) = (71.5e-9, 26.9e-12);
        let g = matrix(&[
            &[g1 + g2, -g1, -g2, 0.0, 1.0],
            &[-g1, g1 + g3, 0.0, -g3, 0.0],
            &[-g2, 0.0, g2, 0.0, 0.0],
            &[0.0, -g3, 0.0, g3, 0.0],
            &[1.0, 0.0, 0.0, 0.0, 0.0],
        ]);
        let mut c = Matrix::zeros(5);
        for (a, b, v) in [(3, 1, c1), (2, 3, c2)] {
            for (i, j, v) in [(a, a, v), (b, b, v), (a, b, -v), (b, a, -v)] {
                c.add(i, j, v);
            }
        }
        let r = roots(&g, &c).unwrap();
        assert_eq!(r.len(), 2, "{r:?}");
        assert!(r.iter().all(|z| z.0 < 0.0 && z.0 > -1e10), "{r:?}");
    }

    #[test]
    fn pairs_stay_together_with_the_positive_one_first() {
        // Pairs of the same magnitude to rounding, out of order.
        let z = c64::new;
        let up = 1.0 + f64::EPSILON;
        let s = pair(&[
            z(-3.0, -4.0),
            z(-4.0, -3.0),
            z(-3.0, 4.0 * up),
            z(-4.0, 3.0),
            z(-1.0, 0.0),
        ])
        .unwrap();
        let signs: Vec<f64> = s
            .iter()
            .map(|z| z.im.signum() * z.im.abs().min(1.0))
            .collect();
        assert_eq!(signs, [0.0, 1.0, -1.0, 1.0, -1.0]);
        assert!(s[1] == s[2].conj() && s[3] == s[4].conj(), "{s:?}");
        // Three copies of a real root, scattered.
        let s = pair(&[z(-1.0, 1e-5), z(-1.0, -1e-5), z(-1.0, 1e-6)]).unwrap();
        assert_eq!(s.iter().filter(|z| z.im == 0.0).count(), 1, "{s:?}");
        assert!(pair(&[z(-1.0, 1.0)]).is_err());
    }

    #[test]
    fn repeated_roots() {
        // (s + 1)^2 with a coupling, a true double root.
        let g = matrix(&[&[1.0, 1.0], &[0.0, 1.0]]);
        let c = matrix(&[&[1.0, 0.0], &[0.0, 1.0]]);
        close(&roots(&g, &c).unwrap(), &[(-1.0, 0.0); 2], 1e-6);
    }

    #[test]
    fn a_determinant_that_is_always_zero_is_refused() {
        let g = matrix(&[&[1.0, -1.0], &[-1.0, 1.0]]);
        let c = matrix(&[&[2.0, -2.0], &[-2.0, 2.0]]);
        assert_eq!(roots(&g, &c), Err(PencilError::Singular));
    }
}
