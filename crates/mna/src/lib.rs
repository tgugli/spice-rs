//! Modified nodal analysis: matrix assembly and linear solve.
//!
//! [`System`] holds an MNA matrix and right-hand side, with stamping helpers
//! in which `None` stands for ground (ground has no row or column).
//! [`solve`] solves it with a dense LU factorization and refuses to return
//! an answer it can't vouch for:
//!
//! - rows and columns are equilibrated by powers of two (exact), so badly
//!   scaled but well-posed circuits (milliohms next to megohms) factor well;
//! - partial pivoting, with a pivot that is zero or at roundoff level
//!   reported as [`SolveError::Singular`];
//! - iterative refinement, with the residual computed in double-double from
//!   the terms as stamped (before assembly rounds them), so each component
//!   is accurate to about an ulp when the condition number allows;
//! - a 1-norm condition estimate (Hager/Higham) of the equilibrated matrix,
//!   reported as [`SolveError::IllConditioned`] above [`MAX_CONDITION`];
//! - a normwise backward-error check of the refined answer, reported
//!   as [`SolveError::Inaccurate`] if it fails.

use std::fmt;

/// The largest accepted 1-norm condition number of the equilibrated matrix.
/// Relative error is bounded by roughly `condition * f64::EPSILON / 2`, so at
/// 1e10 an answer can still carry about six correct digits, which is what
/// the acceptance tolerances (1e-6 relative) ask for. Above it, results
/// could be plausible and wrong, so the solve is refused.
pub const MAX_CONDITION: f64 = 1e10;

/// A pivot no larger than this fraction of its column's largest original
/// entry (after equilibration, so of order 1) is treated as zero: it is what
/// is left after cancellation in a structurally singular matrix.
const SINGULAR_PIVOT: f64 = 64.0 * f64::EPSILON;

/// The largest accepted componentwise backward error after refinement, as a
/// multiple of `n * f64::EPSILON`.
const BACKWARD_ERROR_FACTOR: f64 = 64.0;

/// Refinement usually settles in two or three steps.
const MAX_REFINEMENT_STEPS: usize = 10;

/// A dense square matrix, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    n: usize,
    a: Vec<f64>,
}

impl Matrix {
    pub fn zeros(n: usize) -> Matrix {
        Matrix {
            n,
            a: vec![0.0; n * n],
        }
    }
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.a[r * self.n + c]
    }
    pub fn add(&mut self, r: usize, c: usize, v: f64) {
        self.a[r * self.n + c] += v;
    }
    fn row(&self, r: usize) -> &[f64] {
        &self.a[r * self.n..(r + 1) * self.n]
    }
    /// `A x`.
    pub fn mul(&self, x: &[f64]) -> Vec<f64> {
        (0..self.n)
            .map(|r| self.row(r).iter().zip(x).map(|(a, x)| a * x).sum())
            .collect()
    }
    fn norm1(&self) -> f64 {
        (0..self.n)
            .map(|c| (0..self.n).map(|r| self.get(r, c).abs()).sum::<f64>())
            .fold(0.0, f64::max)
    }
}

/// An MNA system `A x = b`. Unknown and equation indices coincide: the
/// caller decides which are node voltages and which are branch currents.
///
/// Besides the assembled matrix, the system keeps every stamped term
/// separately, so [`solve`] can compute residuals of the equations as the
/// devices define them. Assembly rounds: a node's diagonal `g1 + g2` is not
/// exactly `g1 + g2` in floating point, which would put the exact solution
/// of the assembled matrix an ulp away from the circuit's (and turn a
/// resistor that carries no current into one that carries 1e-17 A).
#[derive(Debug, Clone, PartialEq)]
pub struct System {
    matrix: Matrix,
    rhs: Vec<f64>,
    /// Per row, every (column, value) term as stamped.
    terms: Vec<Vec<(usize, f64)>>,
    /// Per row, every right-hand-side term as stamped.
    rhs_terms: Vec<Vec<f64>>,
}

impl System {
    pub fn new(n: usize) -> System {
        System {
            matrix: Matrix::zeros(n),
            rhs: vec![0.0; n],
            terms: vec![Vec::new(); n],
            rhs_terms: vec![Vec::new(); n],
        }
    }

    /// The number of unknowns.
    pub fn n(&self) -> usize {
        self.matrix.n
    }

    /// The assembled matrix.
    pub fn matrix(&self) -> &Matrix {
        &self.matrix
    }

    /// The assembled right-hand side.
    pub fn rhs(&self) -> &[f64] {
        &self.rhs
    }

    /// Add `v` at `(r, c)`; nothing if either is ground.
    pub fn add(&mut self, r: Option<usize>, c: Option<usize>, v: f64) {
        if let (Some(r), Some(c)) = (r, c) {
            self.matrix.add(r, c, v);
            self.terms[r].push((c, v));
        }
    }

    /// Add `v` to the right-hand side of equation `r`; nothing for ground.
    pub fn add_rhs(&mut self, r: Option<usize>, v: f64) {
        if let Some(r) = r {
            self.rhs[r] += v;
            self.rhs_terms[r].push(v);
        }
    }

    /// A conductance `g` between nodes `a` and `b`.
    pub fn conductance(&mut self, a: Option<usize>, b: Option<usize>, g: f64) {
        self.add(a, a, g);
        self.add(b, b, g);
        self.add(a, b, -g);
        self.add(b, a, -g);
    }

    /// A fixed current `i` flowing from node `from`, through the element, to
    /// node `to`: it leaves `from` and enters `to`.
    pub fn current(&mut self, from: Option<usize>, to: Option<usize>, i: f64) {
        self.add_rhs(from, -i);
        self.add_rhs(to, i);
    }

    /// The incidence of branch current unknown `k` for an element from
    /// `pos` to `neg`: the current leaves `pos` and enters `neg` (KCL
    /// columns), and equation `k` gets `v(pos) - v(neg)` (KVL row). The
    /// caller puts the branch's value in the right-hand side of row `k`.
    pub fn branch(&mut self, pos: Option<usize>, neg: Option<usize>, k: usize) {
        self.add(pos, Some(k), 1.0);
        self.add(neg, Some(k), -1.0);
        self.add(Some(k), pos, 1.0);
        self.add(Some(k), neg, -1.0);
    }

    /// `b - A x` from the stamped terms, accumulated in double-double
    /// (error-free products and sums) and rounded once at the end.
    fn residual(&self, x: &[f64]) -> Vec<f64> {
        (0..self.n())
            .map(|r| {
                let mut acc = TwoSum::default();
                for &v in &self.rhs_terms[r] {
                    acc.add(v, 0.0);
                }
                for &(c, v) in &self.terms[r] {
                    // p + pe == -v * x[c] exactly.
                    let p = -v * x[c];
                    let pe = (-v).mul_add(x[c], -p);
                    acc.add(p, pe);
                }
                acc.value()
            })
            .collect()
    }
}

/// A double-double accumulator.
#[derive(Default)]
struct TwoSum {
    hi: f64,
    lo: f64,
}

impl TwoSum {
    /// Add `p + pe`, where `pe` is a low-order correction to `p`.
    fn add(&mut self, p: f64, pe: f64) {
        // s + se == hi + p exactly (Knuth's two-sum).
        let s = self.hi + p;
        let bb = s - self.hi;
        let se = (self.hi - (s - bb)) + (p - bb);
        self.hi = s;
        self.lo += se + pe;
    }
    fn value(&self) -> f64 {
        self.hi + self.lo
    }
}

/// Why [`solve`] refused to answer. Indices are unknown/equation indices.
#[derive(Debug, Clone, PartialEq)]
pub enum SolveError {
    /// The system has no unknowns.
    Empty,
    /// A matrix or right-hand-side entry is infinite or NaN.
    NonFinite { row: usize },
    /// The matrix is singular; elimination broke down at this unknown (or
    /// this equation's row is entirely zero).
    Singular { index: usize },
    /// The matrix is too ill-conditioned for the answer to be trusted.
    IllConditioned { condition: f64 },
    /// The refined answer still doesn't satisfy the equations to working
    /// precision.
    Inaccurate { backward_error: f64 },
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolveError::Empty => write!(f, "the system has no unknowns"),
            SolveError::NonFinite { row } => write!(f, "non-finite entry in row {row}"),
            SolveError::Singular { index } => write!(f, "singular matrix at unknown {index}"),
            SolveError::IllConditioned { condition } => write!(
                f,
                "estimated condition number {condition:.3e} exceeds {MAX_CONDITION:e}"
            ),
            SolveError::Inaccurate { backward_error } => {
                write!(f, "backward error {backward_error:.3e} after refinement")
            }
        }
    }
}

impl std::error::Error for SolveError {}

/// An LU factorization `P A = L U` with unit lower `L`, stored in one matrix.
/// Row `i` of `P A` is row `perm[i]` of `A`.
#[derive(Debug, Clone)]
pub struct Lu {
    lu: Matrix,
    perm: Vec<usize>,
}

impl Lu {
    /// Factor with partial pivoting. A pivot at or below
    /// `SINGULAR_PIVOT * (largest entry of that column of A)` is singular.
    pub fn factor(a: &Matrix) -> Result<Lu, SolveError> {
        let n = a.n;
        let mut lu = a.clone();
        let mut perm: Vec<usize> = (0..n).collect();
        let colmax: Vec<f64> = (0..n)
            .map(|c| (0..n).map(|r| a.get(r, c).abs()).fold(0.0, f64::max))
            .collect();
        for k in 0..n {
            let (p, pmax) = (k..n)
                .map(|r| (r, lu.get(r, k).abs()))
                .fold(
                    (k, -1.0),
                    |best, cur| if cur.1 > best.1 { cur } else { best },
                );
            if !(pmax > 0.0 && pmax > SINGULAR_PIVOT * colmax[k]) {
                return Err(SolveError::Singular { index: k });
            }
            if p != k {
                for c in 0..n {
                    lu.a.swap(k * n + c, p * n + c);
                }
                perm.swap(k, p);
            }
            let pivot = lu.get(k, k);
            for r in k + 1..n {
                let l = lu.get(r, k) / pivot;
                if l == 0.0 {
                    continue;
                }
                lu.a[r * n + k] = l;
                for c in k + 1..n {
                    lu.a[r * n + c] -= l * lu.a[k * n + c];
                }
            }
        }
        Ok(Lu { lu, perm })
    }

    /// Solve `A x = b`.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.lu.n;
        let mut x: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        for r in 0..n {
            let s: f64 = (0..r).map(|c| self.lu.get(r, c) * x[c]).sum();
            x[r] -= s;
        }
        for r in (0..n).rev() {
            let s: f64 = (r + 1..n).map(|c| self.lu.get(r, c) * x[c]).sum();
            x[r] = (x[r] - s) / self.lu.get(r, r);
        }
        x
    }

    /// Solve `A^T x = b`: `U^T w = b`, `L^T v = w`, then `x = P^T v`.
    pub fn solve_transpose(&self, b: &[f64]) -> Vec<f64> {
        let n = self.lu.n;
        let mut v = b.to_vec();
        for r in 0..n {
            let s: f64 = (0..r).map(|c| self.lu.get(c, r) * v[c]).sum();
            v[r] = (v[r] - s) / self.lu.get(r, r);
        }
        for r in (0..n).rev() {
            let s: f64 = (r + 1..n).map(|c| self.lu.get(c, r) * v[c]).sum();
            v[r] -= s;
        }
        let mut x = vec![0.0; n];
        for (i, &p) in self.perm.iter().enumerate() {
            x[p] = v[i];
        }
        x
    }

    /// Estimate `||A^-1||_1` (Hager's method with Higham's refinements, as
    /// in LAPACK's `xLACON`). The estimate is a lower bound, usually within
    /// a factor of 3.
    pub fn inverse_norm1_estimate(&self) -> f64 {
        let n = self.lu.n;
        let norm1 = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
        let mut x = vec![1.0 / n as f64; n];
        let mut est = 0.0;
        for iter in 0..5 {
            let y = self.solve(&x);
            let ny = norm1(&y);
            if iter > 0 && ny <= est {
                break;
            }
            est = ny;
            let sign: Vec<f64> = y
                .iter()
                .map(|v| if *v >= 0.0 { 1.0 } else { -1.0 })
                .collect();
            let z = self.solve_transpose(&sign);
            let (j, zj) = z
                .iter()
                .enumerate()
                .map(|(j, v)| (j, v.abs()))
                .fold((0, -1.0), |b, c| if c.1 > b.1 { c } else { b });
            let ztx: f64 = z.iter().zip(&x).map(|(a, b)| a * b).sum();
            if iter > 0 && zj <= ztx {
                break;
            }
            x = vec![0.0; n];
            x[j] = 1.0;
        }
        // Higham's alternating-sign test vector catches cases the
        // iteration misses.
        let alt: Vec<f64> = (0..n)
            .map(|i| {
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                s * (1.0 + i as f64 / (n.max(2) - 1) as f64)
            })
            .collect();
        let alt_est = 2.0 * norm1(&self.solve(&alt)) / (3.0 * n as f64);
        est.max(alt_est)
    }
}

/// The answer from [`solve`], with the estimated condition number of the
/// equilibrated matrix it was computed from.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    pub x: Vec<f64>,
    pub condition: f64,
}

/// The power of two nearest `1 / m` (so scaling by it is exact),
/// clamped so the scale itself stays finite and normal for extreme `m`.
fn pow2_recip(m: f64) -> f64 {
    let e = m.log2().round().clamp(-1000.0, 1000.0);
    (2.0_f64).powi(-(e as i32))
}

/// Solve `A x = b`, or say why the answer can't be trusted. See the module
/// documentation for the checks.
pub fn solve(sys: &System) -> Result<Solution, SolveError> {
    let (a, b) = (&sys.matrix, sys.rhs.as_slice());
    let n = a.n;
    if n == 0 {
        return Err(SolveError::Empty);
    }
    for (r, br) in b.iter().enumerate() {
        if !br.is_finite() || a.row(r).iter().any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite { row: r });
        }
    }

    // Equilibrate: rows first, then columns, by powers of two.
    let mut rs = vec![0.0; n];
    for (r, s) in rs.iter_mut().enumerate() {
        let m = a.row(r).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if m == 0.0 {
            return Err(SolveError::Singular { index: r });
        }
        *s = pow2_recip(m);
    }
    let mut cs = vec![0.0; n];
    for (c, s) in cs.iter_mut().enumerate() {
        let m = (0..n).fold(0.0_f64, |m, r| m.max((rs[r] * a.get(r, c)).abs()));
        if m == 0.0 {
            return Err(SolveError::Singular { index: c });
        }
        *s = pow2_recip(m);
    }
    let mut scaled = Matrix::zeros(n);
    for r in 0..n {
        for c in 0..n {
            scaled.a[r * n + c] = rs[r] * a.get(r, c) * cs[c];
        }
    }

    let lu = Lu::factor(&scaled)?;
    let solve_scaled = |rhs: &[f64]| -> Vec<f64> {
        let rb: Vec<f64> = rhs.iter().zip(&rs).map(|(v, s)| v * s).collect();
        lu.solve(&rb).iter().zip(&cs).map(|(y, s)| y * s).collect()
    };
    let mut x = solve_scaled(b);
    // Iterative refinement with the residual computed in double-double
    // from the stamped terms. Each step corrects x by the error the
    // last solve left, so x converges to within about an ulp of the exact
    // solution in each component; unknowns that are equal in exact
    // arithmetic (two nodes joined by a resistor carrying no current) come
    // out bitwise equal instead of an ulp apart.
    let mut last_step = f64::INFINITY;
    for _ in 0..MAX_REFINEMENT_STEPS {
        let dx = solve_scaled(&sys.residual(&x));
        let step = dx.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if !step.is_finite() || step >= last_step {
            break;
        }
        last_step = step;
        let mut changed = false;
        for (xi, d) in x.iter_mut().zip(&dx) {
            let next = *xi + d;
            changed |= next != *xi;
            *xi = next;
        }
        if !changed {
            break;
        }
    }

    let condition = scaled.norm1() * lu.inverse_norm1_estimate();
    if condition.is_nan() || condition > MAX_CONDITION {
        return Err(SolveError::IllConditioned { condition });
    }

    // Normwise backward error: the smallest relative perturbation of A and b
    // for which x is exact. With the condition number it bounds the forward
    // error.
    let inf_norm = |v: &[f64]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let a_norm = (0..n)
        .map(|r| a.row(r).iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let denom = a_norm * inf_norm(&x) + inf_norm(b);
    let res = inf_norm(&sys.residual(&x));
    let omega = if denom == 0.0 { res } else { res / denom };
    if omega.is_nan()
        || omega > BACKWARD_ERROR_FACTOR * n as f64 * f64::EPSILON
        || x.iter().any(|v| !v.is_finite())
    {
        return Err(SolveError::Inaccurate {
            backward_error: omega,
        });
    }
    Ok(Solution { x, condition })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: &[&[f64]]) -> Matrix {
        let n = rows.len();
        let mut m = Matrix::zeros(n);
        for (r, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), n);
            for (c, &v) in row.iter().enumerate() {
                m.add(r, c, v);
            }
        }
        m
    }

    fn solve_dense(a: &Matrix, b: &[f64]) -> Result<Solution, SolveError> {
        let n = a.n();
        let mut s = System::new(n);
        for (r, &br) in b.iter().enumerate() {
            for c in 0..n {
                if a.get(r, c) != 0.0 {
                    s.add(Some(r), Some(c), a.get(r, c));
                }
            }
            s.add_rhs(Some(r), br);
        }
        solve(&s)
    }

    #[test]
    fn residual_sees_the_terms_before_assembly() {
        // Node 0 joined to node 1 (held at v by a source) by two
        // conductances whose sum rounds. Node 0 carries no current, so it
        // must come out bitwise equal to node 1.
        let (g1, g2, v) = (
            1.0 / 5353.594616680779,
            1.0 / 37.37872290659054,
            -11.714_581_543_1,
        );
        let mut s = System::new(3);
        s.conductance(Some(0), Some(1), g1);
        s.conductance(Some(0), Some(1), g2);
        s.conductance(Some(1), None, 1e-3);
        s.branch(Some(1), None, 2);
        s.add_rhs(Some(2), v);
        let x = solve(&s).unwrap().x;
        assert_eq!(x[0], x[1]);
        assert_eq!(x[1], v);
    }

    fn transpose(m: &Matrix) -> Matrix {
        let n = m.n();
        let mut t = Matrix::zeros(n);
        for r in 0..n {
            for c in 0..n {
                t.add(c, r, m.get(r, c));
            }
        }
        t
    }

    /// A deterministic, well-conditioned test matrix that needs pivoting.
    fn test_matrix() -> Matrix {
        matrix(&[
            &[0.0, 2.0, 1.0, -1.0],
            &[3.0, -1.0, 0.0, 2.0],
            &[1.0, 1.0, 4.0, 0.0],
            &[-2.0, 0.0, 1.0, 5.0],
        ])
    }

    fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
        a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= tol * (1.0 + y.abs()))
    }

    #[test]
    fn lu_solves_and_transpose_solves() {
        let a = test_matrix();
        let x = [1.0, -2.0, 0.5, 3.0];
        let b = a.mul(&x);
        let lu = Lu::factor(&a).unwrap();
        assert!(close(&lu.solve(&b), &x, 1e-14));
        let bt = transpose(&a).mul(&x);
        assert!(close(&lu.solve_transpose(&bt), &x, 1e-14));
    }

    #[test]
    fn solve_returns_the_answer_with_its_condition() {
        let a = test_matrix();
        let x = [1.0, -2.0, 0.5, 3.0];
        let s = solve_dense(&a, &a.mul(&x)).unwrap();
        assert!(close(&s.x, &x, 1e-15));
        assert!(s.condition >= 1.0 && s.condition < 100.0, "{}", s.condition);
    }

    #[test]
    fn condition_estimate_is_close_to_the_true_value() {
        // Exact ||A^-1||_1 from the columns of the inverse.
        let a = test_matrix();
        let lu = Lu::factor(&a).unwrap();
        let n = a.n();
        let exact = (0..n)
            .map(|j| {
                let mut e = vec![0.0; n];
                e[j] = 1.0;
                lu.solve(&e).iter().map(|v| v.abs()).sum::<f64>()
            })
            .fold(0.0, f64::max);
        let est = lu.inverse_norm1_estimate();
        assert!(
            est <= exact * (1.0 + 1e-12) && est >= exact / 3.0,
            "{est} vs {exact}"
        );
    }

    #[test]
    fn structurally_singular_matrices_are_rejected() {
        // Two voltage sources in parallel: v_a = 5 and v_a = 3.
        let a = matrix(&[&[0.0, 1.0, 1.0], &[1.0, 0.0, 0.0], &[1.0, 0.0, 0.0]]);
        assert!(matches!(
            solve_dense(&a, &[0.0, 5.0, 3.0]),
            Err(SolveError::Singular { .. })
        ));
        // A floating node: a zero row and column.
        let a = matrix(&[&[1.0, 0.0], &[0.0, 0.0]]);
        assert_eq!(
            solve_dense(&a, &[1.0, 0.0]),
            Err(SolveError::Singular { index: 1 })
        );
        // Rank-deficient with roundoff: third row is a combination of the
        // first two, in decimals that don't cancel exactly.
        let a = matrix(&[&[0.1, 0.2, 0.3], &[0.4, 0.5, 0.6], &[0.7, 0.8, 0.9]]);
        assert!(solve_dense(&a, &[1.0, 2.0, 3.0]).is_err());
    }

    #[test]
    fn ill_conditioned_matrices_are_rejected() {
        // Nearly parallel rows: equilibration can't help.
        let d = 1e-12;
        let a = matrix(&[&[1.0, 1.0], &[1.0, 1.0 + d]]);
        let r = solve_dense(&a, &[2.0, 2.0 + d]);
        assert!(
            matches!(
                r,
                Err(SolveError::IllConditioned { .. }) | Err(SolveError::Singular { .. })
            ),
            "{r:?}"
        );
    }

    #[test]
    fn bad_scaling_alone_is_fine() {
        // Diagonal entries over 24 orders of magnitude: perfectly
        // conditioned after equilibration.
        let a = matrix(&[&[1e12, 0.0], &[0.0, 1e-12]]);
        let s = solve_dense(&a, &[1e12, 2e-12]).unwrap();
        assert_eq!(s.x, vec![1.0, 2.0]);
    }

    #[test]
    fn non_finite_entries_are_rejected() {
        let a = matrix(&[&[f64::INFINITY]]);
        assert_eq!(
            solve_dense(&a, &[1.0]),
            Err(SolveError::NonFinite { row: 0 })
        );
        let a = matrix(&[&[1.0]]);
        assert_eq!(
            solve_dense(&a, &[f64::NAN]),
            Err(SolveError::NonFinite { row: 0 })
        );
        assert_eq!(solve_dense(&Matrix::zeros(0), &[]), Err(SolveError::Empty));
    }

    #[test]
    fn stamps_follow_the_conventions() {
        // V1 (1 -> ground) = 10 V, R 1k from node 0 to ground: unknowns
        // [v0, i_v1]. The source delivers power, so its current is negative.
        let mut s = System::new(2);
        s.conductance(Some(0), None, 1e-3);
        s.branch(Some(0), None, 1);
        s.add_rhs(Some(1), 10.0);
        let x = solve(&s).unwrap().x;
        assert!(close(&x, &[10.0, -1e-2], 1e-15), "{x:?}");
        // A 1 mA source from ground into node 0, into 1k: +1 V.
        let mut s = System::new(1);
        s.conductance(Some(0), None, 1e-3);
        s.current(None, Some(0), 1e-3);
        let x = solve(&s).unwrap().x;
        assert!(close(&x, &[1.0], 1e-15), "{x:?}");
    }
}
