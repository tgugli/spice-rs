//! Modified nodal analysis: matrix assembly and linear solve.
//!
//! [`System`] holds an MNA system as stamped, with stamping helpers in which
//! `None` stands for ground (ground has no row or column). [`solve`] solves
//! it with a sparse LU factorization (`faer`'s left-looking simplicial LU,
//! after a COLAMD fill-reducing column ordering, with partial pivoting) and
//! refuses to return an answer it can't vouch for:
//!
//! - rows and columns are equilibrated by powers of two (exact), so badly
//!   scaled but well-posed circuits (milliohms next to megohms) factor well;
//! - partial pivoting, with a pivot that is zero or at roundoff level
//!   reported as [`SolveError::Singular`], naming the unknown whose column
//!   was being eliminated;
//! - iterative refinement, with the residual computed in double-double from
//!   the terms as stamped (before assembly rounds them), so each component
//!   is accurate to about an ulp when the condition number allows;
//! - a 1-norm condition estimate (Hager/Higham) of the equilibrated matrix,
//!   reported as [`SolveError::IllConditioned`] above [`MAX_CONDITION`],
//!   where refinement can no longer be relied on to converge;
//! - an estimate of the forward error of the refined answer, reported as
//!   [`SolveError::Inaccurate`] above [`MAX_RELATIVE_ERROR`]. It covers the
//!   error refinement left (from one more exact-residual correction) and a
//!   rounding-sized relative change in every stamped device value. Each
//!   device's stamps are perturbed together, as rounding its value would,
//!   so a resistor network with a large normwise condition (a milliohm
//!   shunt between two 100 MOhm nodes) is still answered when its answer is
//!   insensitive to rounding, and refused when it isn't.
//!
//! The dense [`Lu`] is kept as a reference: the tests run the same checks
//! on top of it and compare the two factorizations.

use std::fmt;
use std::sync::OnceLock;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::perm::PermRef;
use faer::sparse::linalg::lu::simplicial::{self, SimplicialLu};
use faer::sparse::linalg::{colamd, LuError};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par};

/// The largest accepted 1-norm condition number of the equilibrated matrix.
/// Refinement converges while `condition * f64::EPSILON` is well below 1
/// (here about 2e-3); past that the factorization can't be trusted to
/// correct its own error, so the solve is refused. Accuracy itself is
/// checked separately, by the forward error bound.
pub const MAX_CONDITION: f64 = 1e13;

/// The largest accepted estimated forward error, relative to the largest
/// unknown in equilibrated units, matching the acceptance tolerances' 1e-6
/// relative. Above it the answer could be plausible and wrong.
pub const MAX_RELATIVE_ERROR: f64 = 1e-6;

/// Relative change assumed in every stamped value, in units of
/// `f64::EPSILON`: parsing rounds a value once and stamping (`1 / R`) once
/// more, each by at most half an ulp. Doubled for margin.
const VALUE_ROUNDING: f64 = 2.0;

/// A pivot no larger than this fraction of its column's largest original
/// entry (after equilibration, so of order 1) is treated as zero: it is what
/// is left after cancellation in a structurally singular matrix.
const SINGULAR_PIVOT: f64 = 64.0 * f64::EPSILON;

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
}

/// A square sparse matrix in compressed sparse column form, with sorted row
/// indices and no duplicates. Entries that are stamped but sum to zero are
/// kept (as explicit zeros).
#[derive(Debug, Clone, PartialEq)]
struct Csc {
    n: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    val: Vec<f64>,
}

impl Csc {
    /// The `(row, value)` entries of column `c`, by increasing row.
    fn col(&self, c: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.col_ptr[c]..self.col_ptr[c + 1];
        self.row_idx[range.clone()]
            .iter()
            .copied()
            .zip(self.val[range].iter().copied())
    }

    fn to_dense(&self) -> Matrix {
        let mut m = Matrix::zeros(self.n);
        for c in 0..self.n {
            for (r, v) in self.col(c) {
                m.a[r * self.n + c] = v;
            }
        }
        m
    }

    fn as_faer(&self) -> SparseColMatRef<'_, usize, f64> {
        // The constructor checks the structure (pointers, index bounds,
        // sorted rows), so a bug here panics instead of factoring garbage.
        SparseColMatRef::new(
            SymbolicSparseColMatRef::new_checked(
                self.n,
                self.n,
                &self.col_ptr,
                None,
                &self.row_idx,
            ),
            &self.val,
        )
    }

    /// The 1-norm: the largest column sum of absolute values.
    fn norm1(&self) -> f64 {
        (0..self.n)
            .map(|c| self.col(c).map(|(_, v)| v.abs()).sum::<f64>())
            .fold(0.0, f64::max)
    }
}

/// An MNA system `A x = b`. Unknown and equation indices coincide: the
/// caller decides which are node voltages and which are branch currents.
///
/// The system keeps every stamped term separately, so [`solve`] can compute
/// residuals of the equations as the devices define them. Assembly rounds:
/// a node's diagonal `g1 + g2` is not exactly `g1 + g2` in floating point,
/// which would put the exact solution of the assembled matrix an ulp away
/// from the circuit's (and turn a resistor that carries no current into one
/// that carries 1e-17 A). The assembled matrix sums each entry's terms in
/// the order they were stamped.
#[derive(Debug, Clone)]
pub struct System {
    n: usize,
    rhs: Vec<f64>,
    /// Per row, the terms as stamped, grouped by the stamp they came from:
    /// one group is one device's contribution to that equation, such as
    /// `g * (x[a] - x[b])` for a conductance.
    groups: Vec<Vec<Vec<(usize, f64)>>>,
    /// Per row, every right-hand-side term as stamped.
    rhs_terms: Vec<Vec<f64>>,
    /// The dense assembled matrix, built on the first call to
    /// [`System::matrix`] and reset by every stamp.
    dense: OnceLock<Matrix>,
}

impl PartialEq for System {
    fn eq(&self, other: &System) -> bool {
        // The stamped terms determine everything else, including the
        // assembled matrix; whether it has been built doesn't matter.
        self.n == other.n
            && self.rhs == other.rhs
            && self.groups == other.groups
            && self.rhs_terms == other.rhs_terms
    }
}

impl System {
    pub fn new(n: usize) -> System {
        System {
            n,
            rhs: vec![0.0; n],
            groups: vec![Vec::new(); n],
            rhs_terms: vec![Vec::new(); n],
            dense: OnceLock::new(),
        }
    }

    /// The number of unknowns.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The assembled matrix, as a dense matrix. It takes `n * n` storage,
    /// so it is meant for inspecting small systems; [`solve`] doesn't use
    /// it.
    pub fn matrix(&self) -> &Matrix {
        self.dense.get_or_init(|| self.assemble().to_dense())
    }

    /// The assembled right-hand side.
    pub fn rhs(&self) -> &[f64] {
        &self.rhs
    }

    /// Add `v` at `(r, c)`; nothing if either is ground.
    pub fn add(&mut self, r: Option<usize>, c: Option<usize>, v: f64) {
        self.add_group(r, &[(c, v)]);
    }

    /// Add one device's terms to row `r` as a group (see `groups`); terms
    /// in a ground column, or a ground row, are dropped.
    pub fn add_group(&mut self, r: Option<usize>, terms: &[(Option<usize>, f64)]) {
        let Some(r) = r else { return };
        let group: Vec<(usize, f64)> = terms
            .iter()
            .filter_map(|&(c, v)| c.map(|c| (c, v)))
            .collect();
        if let Some(&(c, _)) = group.iter().find(|&&(c, _)| c >= self.n) {
            panic!("index out of bounds: column {c} in a system of {}", self.n);
        }
        if !group.is_empty() {
            self.dense.take();
            self.groups[r].push(group);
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
        self.add_group(a, &[(a, g), (b, -g)]);
        self.add_group(b, &[(b, g), (a, -g)]);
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
        self.add_group(Some(k), &[(pos, 1.0), (neg, -1.0)]);
    }

    /// The assembled matrix in sparse form. Each entry is the sum of its
    /// stamped terms, added in stamping order starting from 0.0, exactly as
    /// accumulating them into a dense matrix one stamp at a time would.
    fn assemble(&self) -> Csc {
        let n = self.n;
        // (column, row, value), in stamping order within each row; a stable
        // sort by (column, row) keeps that order among an entry's terms.
        let mut terms: Vec<(usize, usize, f64)> = Vec::new();
        for (r, groups) in self.groups.iter().enumerate() {
            for &(c, v) in groups.iter().flatten() {
                terms.push((c, r, v));
            }
        }
        terms.sort_by_key(|&(c, r, _)| (c, r));
        let mut col_ptr = vec![0; n + 1];
        let mut row_idx = Vec::new();
        let mut val: Vec<f64> = Vec::new();
        let mut last: Option<(usize, usize)> = None;
        for (c, r, v) in terms {
            if last == Some((c, r)) {
                *val.last_mut().expect("an entry was pushed") += v;
            } else {
                row_idx.push(r);
                val.push(0.0 + v);
                col_ptr[c + 1] += 1;
                last = Some((c, r));
            }
        }
        for c in 0..n {
            col_ptr[c + 1] += col_ptr[c];
        }
        Csc {
            n,
            col_ptr,
            row_idx,
            val,
        }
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
                for &(c, v) in self.groups[r].iter().flatten() {
                    // p + pe == -v * x[c] exactly.
                    let p = -v * x[c];
                    let pe = (-v).mul_add(x[c], -p);
                    acc.add(p, pe);
                }
                acc.value()
            })
            .collect()
    }

    /// Per row, how much the equation's residual moves when every stamped
    /// value changes by a relative 1: the sum over device groups of
    /// `|group(x)|`, plus the right-hand-side terms. A group moves as one,
    /// as rounding a device's value moves all of its stamps together.
    fn value_sensitivity(&self, x: &[f64]) -> Vec<f64> {
        (0..self.n())
            .map(|r| {
                let groups: f64 = self.groups[r]
                    .iter()
                    .map(|g| g.iter().map(|&(c, v)| v * x[c]).sum::<f64>().abs())
                    .sum();
                groups + self.rhs_terms[r].iter().map(|v| v.abs()).sum::<f64>()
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
    /// The estimated error of the refined answer, relative to its largest
    /// unknown (in equilibrated units), exceeds [`MAX_RELATIVE_ERROR`].
    Inaccurate { error_bound: f64 },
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
            SolveError::Inaccurate { error_bound } => write!(
                f,
                "estimated relative error {error_bound:.3e} exceeds {MAX_RELATIVE_ERROR:e}"
            ),
        }
    }
}

impl std::error::Error for SolveError {}

/// A factorization of a square matrix `A` that can solve with `A` and `A^T`.
trait Factorization {
    /// Solve `A x = b`.
    fn solve(&self, b: &[f64]) -> Vec<f64>;
    /// Solve `A^T x = b`.
    fn solve_transpose(&self, b: &[f64]) -> Vec<f64>;
}

/// An LU factorization `P A = L U` with unit lower `L`, stored in one matrix.
/// Row `i` of `P A` is row `perm[i]` of `A`. Dense, so `O(n^3)`: [`solve`]
/// uses a sparse factorization, and this one is kept as a reference for
/// testing it.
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
        inverse_norm1_estimate(self.lu.n, self)
    }
}

impl Factorization for Lu {
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        Lu::solve(self, b)
    }
    fn solve_transpose(&self, b: &[f64]) -> Vec<f64> {
        Lu::solve_transpose(self, b)
    }
}

/// A sparse LU factorization `P A Q = L U`: `Q` is a COLAMD fill-reducing
/// column ordering and `P` comes from partial pivoting, as in the dense
/// [`Lu`]. Step `j` eliminates unknown `col_perm[j]`.
struct SparseLu {
    lu: SimplicialLu<usize, f64>,
    row_perm: Vec<usize>,
    row_perm_inv: Vec<usize>,
    col_perm: Vec<usize>,
    col_perm_inv: Vec<usize>,
}

impl SparseLu {
    /// Factor with partial pivoting. A pivot at or below
    /// `SINGULAR_PIVOT * (largest entry of that column of A)` is singular,
    /// exactly as in [`Lu::factor`]; the error names the unknown whose
    /// column it is.
    fn factor(a: &Csc) -> Result<SparseLu, SolveError> {
        let n = a.n;
        let af = a.as_faer();
        let mut col_perm = vec![0usize; n];
        let mut col_perm_inv = vec![0usize; n];
        let nnz = a.row_idx.len();
        let mut mem = MemBuffer::new(colamd::order_scratch::<usize>(n, n, nnz).or(
            simplicial::factorize_simplicial_numeric_lu_scratch::<usize, f64>(n, n),
        ));
        colamd::order(
            &mut col_perm,
            &mut col_perm_inv,
            af.symbolic(),
            colamd::Control::default(),
            MemStack::new(&mut mem),
        )
        .unwrap_or_else(|e| panic!("sparse LU ordering failed: {e:?}"));

        let mut lu = SimplicialLu::new();
        let mut row_perm = vec![0usize; n];
        let mut row_perm_inv = vec![0usize; n];
        match simplicial::factorize_simplicial_numeric_lu(
            &mut row_perm,
            &mut row_perm_inv,
            &mut lu,
            af,
            PermRef::new_checked(&col_perm, &col_perm_inv, n),
            MemStack::new(&mut mem),
        ) {
            Ok(()) => {}
            // No candidate pivot at all in step j: the remaining part of
            // that column is structurally zero. (If an earlier pivot was
            // numerically zero, the check below would have named that
            // unknown instead; either way the matrix is singular.)
            Err(LuError::SymbolicSingular { index }) => {
                return Err(SolveError::Singular {
                    index: col_perm[index],
                })
            }
            Err(LuError::Generic(e)) => panic!("sparse LU factorization failed: {e:?}"),
        }

        // The factorization doesn't stop at a zero or roundoff-level pivot
        // (it divides by it), so check every pivot, in elimination order:
        // the first bad one is where elimination broke down, and pivots
        // before it are unaffected by what came after.
        let u = lu.u_factor_unsorted();
        for (j, &c) in col_perm.iter().enumerate() {
            let pivot = u
                .row_idx_of_col(j)
                .zip(u.val_of_col(j))
                .find(|&(i, _)| i == j)
                .map_or(0.0, |(_, v)| v.abs());
            let colmax = a.col(c).fold(0.0_f64, |m, (_, v)| m.max(v.abs()));
            if !(pivot > 0.0 && pivot > SINGULAR_PIVOT * colmax) {
                return Err(SolveError::Singular { index: c });
            }
        }
        Ok(SparseLu {
            lu,
            row_perm,
            row_perm_inv,
            col_perm,
            col_perm_inv,
        })
    }

    fn perms(&self) -> (PermRef<'_, usize>, PermRef<'_, usize>) {
        let n = self.row_perm.len();
        (
            PermRef::new_checked(&self.row_perm, &self.row_perm_inv, n),
            PermRef::new_checked(&self.col_perm, &self.col_perm_inv, n),
        )
    }
}

impl Factorization for SparseLu {
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = b.len();
        let mut x = b.to_vec();
        let mut mem = MemBuffer::new(simplicial::solve_in_place_scratch::<usize, f64>(
            n,
            1,
            Par::Seq,
        ));
        let (row_perm, col_perm) = self.perms();
        self.lu.solve_in_place_with_conj(
            row_perm,
            col_perm,
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut x, n, 1),
            Par::Seq,
            MemStack::new(&mut mem),
        );
        x
    }

    fn solve_transpose(&self, b: &[f64]) -> Vec<f64> {
        let n = b.len();
        let mut x = b.to_vec();
        let mut mem = MemBuffer::new(simplicial::solve_transpose_in_place_scratch::<usize, f64>(
            n,
            1,
            Par::Seq,
        ));
        let (row_perm, col_perm) = self.perms();
        self.lu.solve_transpose_in_place_with_conj(
            row_perm,
            col_perm,
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut x, n, 1),
            Par::Seq,
            MemStack::new(&mut mem),
        );
        x
    }
}

/// Estimate `||A^-1||_1` from a factorization of the `n` x `n` matrix `A`.
fn inverse_norm1_estimate(n: usize, lu: &impl Factorization) -> f64 {
    norm1_estimate(
        n,
        |v: &[f64]| lu.solve(v),
        |v: &[f64]| lu.solve_transpose(v),
    )
}

/// Estimate `||B||_1` for an `n` x `n` operator given as `B v` and `B^T v`
/// (Hager's method with Higham's refinements, as in LAPACK's `xLACON`).
fn norm1_estimate(
    n: usize,
    apply: impl Fn(&[f64]) -> Vec<f64>,
    apply_t: impl Fn(&[f64]) -> Vec<f64>,
) -> f64 {
    let norm1 = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
    let mut x = vec![1.0 / n as f64; n];
    let mut est = 0.0;
    for iter in 0..5 {
        let y = apply(&x);
        let ny = norm1(&y);
        if iter > 0 && ny <= est {
            break;
        }
        est = ny;
        let sign: Vec<f64> = y
            .iter()
            .map(|v| if *v >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        let z = apply_t(&sign);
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
    // Higham's alternating-sign test vector catches cases the iteration
    // misses.
    let alt: Vec<f64> = (0..n)
        .map(|i| {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            s * (1.0 + i as f64 / (n.max(2) - 1) as f64)
        })
        .collect();
    let alt_est = 2.0 * norm1(&apply(&alt)) / (3.0 * n as f64);
    est.max(alt_est)
}

/// The answer from [`solve`], with the estimated condition number of the
/// equilibrated matrix it was computed from and the estimated relative
/// error bound it passed.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    pub x: Vec<f64>,
    pub condition: f64,
    pub error_bound: f64,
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
    solve_with(sys, SparseLu::factor).map(|(solution, _)| solution)
}

/// The checks of [`solve`] around a given factorization of the
/// equilibrated matrix. Also returns the column scales, which turn the
/// answer into the equilibrated units the error bound is relative to.
fn solve_with<F: Factorization>(
    sys: &System,
    factor: impl FnOnce(&Csc) -> Result<F, SolveError>,
) -> Result<(Solution, Vec<f64>), SolveError> {
    let n = sys.n;
    let b = sys.rhs.as_slice();
    if n == 0 {
        return Err(SolveError::Empty);
    }
    let a = sys.assemble();

    // The first row with a non-finite entry, in the matrix or the
    // right-hand side.
    let mut finite: Vec<bool> = b.iter().map(|v| v.is_finite()).collect();
    for c in 0..n {
        for (r, v) in a.col(c) {
            finite[r] &= v.is_finite();
        }
    }
    if let Some(row) = finite.iter().position(|f| !f) {
        return Err(SolveError::NonFinite { row });
    }

    // Equilibrate: rows first, then columns, by powers of two.
    let mut rowmax = vec![0.0_f64; n];
    for c in 0..n {
        for (r, v) in a.col(c) {
            rowmax[r] = rowmax[r].max(v.abs());
        }
    }
    let mut rs = vec![0.0; n];
    for (r, (s, &m)) in rs.iter_mut().zip(&rowmax).enumerate() {
        if m == 0.0 {
            return Err(SolveError::Singular { index: r });
        }
        *s = pow2_recip(m);
    }
    let mut cs = vec![0.0; n];
    for (c, s) in cs.iter_mut().enumerate() {
        let m = a.col(c).fold(0.0_f64, |m, (r, v)| m.max((rs[r] * v).abs()));
        if m == 0.0 {
            return Err(SolveError::Singular { index: c });
        }
        *s = pow2_recip(m);
    }
    let mut scaled = a;
    for c in 0..n {
        for k in scaled.col_ptr[c]..scaled.col_ptr[c + 1] {
            let r = scaled.row_idx[k];
            scaled.val[k] = rs[r] * scaled.val[k] * cs[c];
        }
    }

    let lu = factor(&scaled)?;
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

    let condition = scaled.norm1() * inverse_norm1_estimate(n, &lu);
    if condition.is_nan() || condition > MAX_CONDITION {
        return Err(SolveError::IllConditioned { condition });
    }

    // Forward error estimate, in equilibrated units y = x / cs, from two
    // parts:
    // - solver error: one more correction from the exact residual of the
    //   refined x. While refinement converges (guaranteed by the condition
    //   check above), that correction is the remaining error to within a
    //   factor of about 1 + condition * eps, so twice it is a safe bound.
    //   (A residual bound |As^-1| |r| would not do: rounding x itself to
    //   f64 leaves a residual that |As^-1| amplifies far beyond the ulp of
    //   error actually in x.)
    // - value sensitivity: |As^-1| rs (VALUE_ROUNDING * eps * sensitivity),
    //   the effect of rounding every device value, each device's stamps
    //   moving together. || |As^-1| v ||_inf is ||diag(v) As^-T||_1,
    //   estimated like the condition number.
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SolveError::Inaccurate {
            error_bound: f64::INFINITY,
        });
    }
    let correction = solve_scaled(&sys.residual(&x));
    let solver_error = 2.0
        * correction
            .iter()
            .zip(&cs)
            .fold(0.0_f64, |m, (d, c)| m.max((d / c).abs()));
    let sens = sys.value_sensitivity(&x);
    let v: Vec<f64> = (0..n)
        .map(|i| rs[i] * VALUE_ROUNDING * f64::EPSILON * sens[i])
        .collect();
    let value_error = norm1_estimate(
        n,
        |z: &[f64]| {
            lu.solve_transpose(z)
                .iter()
                .zip(&v)
                .map(|(a, b)| a * b)
                .collect()
        },
        |z: &[f64]| {
            let vz: Vec<f64> = z.iter().zip(&v).map(|(a, b)| a * b).collect();
            lu.solve(&vz)
        },
    );
    let dy = solver_error + value_error;
    let ymax = x
        .iter()
        .zip(&cs)
        .fold(0.0_f64, |m, (x, c)| m.max((x / c).abs()));
    let error_bound = if dy == 0.0 { 0.0 } else { dy / ymax };
    if error_bound.is_nan() || error_bound > MAX_RELATIVE_ERROR {
        return Err(SolveError::Inaccurate { error_bound });
    }
    Ok((
        Solution {
            x,
            condition,
            error_bound,
        },
        cs,
    ))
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
        // Nearly parallel rows, each entry its own stamp: rounding any entry
        // moves the answer by about 1e-4, and equilibration can't help.
        let d = 1e-12;
        let a = matrix(&[&[1.0, 1.0], &[1.0, 1.0 + d]]);
        let r = solve_dense(&a, &[2.0, 2.0 + d]);
        assert!(
            matches!(
                r,
                Err(SolveError::IllConditioned { .. })
                    | Err(SolveError::Inaccurate { .. })
                    | Err(SolveError::Singular { .. })
            ),
            "{r:?}"
        );
        // Past MAX_CONDITION, refused whatever the structure.
        let a = matrix(&[&[1.0, 1.0], &[1.0, 1.0 + 1e-14]]);
        assert!(solve_dense(&a, &[1.0, 1.0]).is_err());
    }

    #[test]
    fn large_condition_with_an_insensitive_answer_is_solved() {
        // A 1 mOhm shunt between two 100 MOhm nodes, fed 1 uA: normwise
        // condition about 2e11, but v = 50 V to full precision.
        let (g_shunt, g_leak) = (1e3, 1e-8);
        let mut s = System::new(2);
        s.conductance(Some(0), Some(1), g_shunt);
        s.conductance(Some(0), None, g_leak);
        s.conductance(Some(1), None, g_leak);
        s.current(None, Some(0), 1e-6);
        let sol = solve(&s).unwrap();
        assert!(sol.condition > MAX_CONDITION / 1e3, "{}", sol.condition);
        assert!(sol.error_bound < 1e-12, "{}", sol.error_bound);
        let (r1, r2, r3) = (1e-3, 1e8, 1e8);
        let va = 1e-6 * r2 * (r1 + r3) / (r1 + r2 + r3);
        assert!(
            close(&sol.x, &[va, va * r3 / (r1 + r3)], 1e-15),
            "{:?}",
            sol.x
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

/// Tests of the sparse factorization against the dense one, which stays as
/// the reference.
#[cfg(test)]
mod sparse_tests {
    use super::*;
    use proptest::prelude::*;

    /// [`solve`] with the dense LU in place of the sparse one; every other
    /// step is shared.
    fn solve_with_dense_lu(sys: &System) -> Result<(Solution, Vec<f64>), SolveError> {
        solve_with(sys, |a: &Csc| Lu::factor(&a.to_dense()))
    }

    fn solve_with_sparse_lu(sys: &System) -> Result<(Solution, Vec<f64>), SolveError> {
        solve_with(sys, SparseLu::factor)
    }

    /// One stamp, on unknowns below `n` (`None` is ground).
    #[derive(Debug, Clone)]
    enum Stamp {
        Conductance(Option<usize>, Option<usize>, f64),
        /// A single matrix entry, for unsymmetric matrices that need
        /// pivoting.
        Entry(usize, usize, f64),
        /// A voltage source: branch incidence plus the value in its row.
        Branch(Option<usize>, Option<usize>, usize, f64),
        Current(Option<usize>, Option<usize>, f64),
    }

    fn apply(s: &mut System, stamp: &Stamp) {
        match *stamp {
            Stamp::Conductance(a, b, g) => s.conductance(a, b, g),
            Stamp::Entry(r, c, v) => s.add(Some(r), Some(c), v),
            Stamp::Branch(p, m, k, v) => {
                s.branch(p, m, k);
                s.add_rhs(Some(k), v);
            }
            Stamp::Current(f, t, i) => s.current(f, t, i),
        }
    }

    fn build(n: usize, stamps: &[Stamp]) -> System {
        let mut s = System::new(n);
        for st in stamps {
            apply(&mut s, st);
        }
        s
    }

    /// A magnitude spread over many decades, with a random sign if asked.
    fn magnitude(lo: f64, hi: f64, signed: bool) -> impl Strategy<Value = f64> {
        (lo..hi, any::<bool>()).prop_map(move |(e, neg)| {
            let v = 10f64.powf(e);
            if signed && neg {
                -v
            } else {
                v
            }
        })
    }

    fn node(n: usize) -> impl Strategy<Value = Option<usize>> {
        prop_oneof![1 => Just(None), 4 => (0..n).prop_map(Some)]
    }

    fn stamp(n: usize) -> impl Strategy<Value = Stamp> {
        prop_oneof![
            6 => (node(n), node(n), magnitude(-9.0, 4.0, false))
                .prop_map(|(a, b, g)| Stamp::Conductance(a, b, g)),
            2 => (0..n, 0..n, magnitude(-3.0, 3.0, true))
                .prop_map(|(r, c, v)| Stamp::Entry(r, c, v)),
            1 => (node(n), node(n), 0..n, magnitude(-2.0, 2.0, true))
                .prop_map(|(p, m, k, v)| Stamp::Branch(p, m, k, v)),
            2 => (node(n), node(n), magnitude(-6.0, 0.0, true))
                .prop_map(|(f, t, i)| Stamp::Current(f, t, i)),
        ]
    }

    /// A random system of 1 to 14 unknowns. Many are solvable; others are
    /// singular (a floating node, an unused unknown) or ill-conditioned
    /// (values over 13 decades), so all the refusals are exercised too.
    fn system() -> impl Strategy<Value = (usize, Vec<Stamp>)> {
        (1usize..=14).prop_flat_map(|n| (Just(n), prop::collection::vec(stamp(n), 0..4 * n)))
    }

    /// A random well-posed resistor network: a conductance from every node
    /// to ground plus random ones between nodes, driven by sources.
    fn grounded_network() -> impl Strategy<Value = (usize, Vec<Stamp>)> {
        (1usize..=14).prop_flat_map(|n| {
            (
                Just(n),
                prop::collection::vec(magnitude(-9.0, 4.0, false), n),
                prop::collection::vec(stamp(n), 0..3 * n),
            )
                .prop_map(|(n, leaks, mut stamps)| {
                    // Keep only conductances and currents: branch stamps
                    // and lone entries could make the system singular.
                    stamps.retain(|s| matches!(s, Stamp::Conductance(..) | Stamp::Current(..)));
                    for (i, g) in leaks.into_iter().enumerate() {
                        stamps.push(Stamp::Conductance(Some(i), None, g));
                    }
                    stamps.push(Stamp::Current(None, Some(0), 1e-3));
                    (n, stamps)
                })
        })
    }

    /// Near a refusal threshold the two factorizations, whose estimates
    /// differ by rounding, may fall on different sides. Anywhere else they
    /// must agree on whether to answer.
    fn near_threshold(s: &Solution) -> bool {
        s.condition > MAX_CONDITION * 1e-3 || s.error_bound > MAX_RELATIVE_ERROR * 1e-3
    }

    /// Compare the sparse and dense results for one system.
    fn compare(sys: &System) -> Result<(), TestCaseError> {
        let sparse = solve_with_sparse_lu(sys);
        let dense = solve_with_dense_lu(sys);
        match (&sparse, &dense) {
            (Ok((s, cs)), Ok((d, _))) => {
                // Both answers carry an error bound relative to the largest
                // unknown in equilibrated units (the column scales are the
                // same for both); they must agree within those bounds. The
                // bound is an estimate, so allow a factor of 4.
                let ymax =
                    s.x.iter()
                        .zip(cs)
                        .fold(0.0_f64, |m, (x, c)| m.max((x / c).abs()));
                let tol = 4.0 * (s.error_bound + d.error_bound + 4.0 * f64::EPSILON) * ymax;
                for (i, ((xs, xd), c)) in s.x.iter().zip(&d.x).zip(cs).enumerate() {
                    let diff = ((xs - xd) / c).abs();
                    prop_assert!(
                        diff <= tol,
                        "unknown {i}: sparse {xs:e}, dense {xd:e}, \
                         difference {diff:e} > {tol:e} (equilibrated units)"
                    );
                }
            }
            (Err(_), Err(_)) => {}
            (Ok((s, _)), Err(e)) => prop_assert!(
                near_threshold(s),
                "sparse answered ({s:?}) but dense refused ({e})"
            ),
            (Err(e), Ok((d, _))) => prop_assert!(
                near_threshold(d),
                "dense answered ({d:?}) but sparse refused ({e})"
            ),
        }
        if let Err(SolveError::Singular { index }) = sparse {
            prop_assert!(index < sys.n(), "singular index {index} out of range");
        }
        Ok(())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2000))]

        #[test]
        fn sparse_matches_dense_on_random_systems((n, stamps) in system()) {
            compare(&build(n, &stamps))?;
        }

        #[test]
        fn sparse_matches_dense_on_grounded_networks((n, stamps) in grounded_network()) {
            compare(&build(n, &stamps))?;
        }

        /// Assembly gives exactly the matrix that adding every stamp into a
        /// dense matrix, in order, gives.
        #[test]
        fn assembly_matches_dense_accumulation((n, stamps) in system()) {
            let sys = build(n, &stamps);
            let mut reference = Matrix::zeros(n);
            let mut probe = System::new(n);
            for st in &stamps {
                let before = probe.groups.clone();
                apply(&mut probe, st);
                for (r, groups) in probe.groups.iter().enumerate() {
                    for &(c, v) in groups[before[r].len()..].iter().flatten() {
                        reference.add(r, c, v);
                    }
                }
            }
            prop_assert_eq!(sys.matrix(), &reference);
        }

        /// Exactly singular systems are refused by both factorizations.
        #[test]
        fn singular_systems_are_refused_by_both(
            (n, stamps) in grounded_network(),
            kind in 0..3usize,
            g in magnitude(-6.0, 3.0, false),
        ) {
            // Add two unknowns past the network and make them singular.
            let (a, b) = (n, n + 1);
            let mut stamps = stamps;
            match kind {
                // A floating pair: joined to each other only.
                0 => stamps.push(Stamp::Conductance(Some(a), Some(b), g)),
                // Two voltage sources in parallel, from node 0.
                1 => {
                    stamps.push(Stamp::Branch(Some(0), None, a, 1.0));
                    stamps.push(Stamp::Branch(Some(0), None, b, 2.0));
                }
                // A node fed only by a current source (no DC path), next to
                // a grounded one.
                _ => {
                    stamps.push(Stamp::Current(None, Some(a), g));
                    stamps.push(Stamp::Conductance(Some(b), None, g));
                }
            }
            let sys = build(n + 2, &stamps);
            let sparse = solve_with_sparse_lu(&sys);
            let dense = solve_with_dense_lu(&sys);
            prop_assert!(
                matches!(sparse, Err(SolveError::Singular { .. })),
                "sparse: {sparse:?}"
            );
            prop_assert!(dense.is_err(), "dense: {dense:?}");
            if kind == 2 {
                prop_assert_eq!(sparse.unwrap_err(), SolveError::Singular { index: a });
            }
        }
    }

    /// Ill-conditioned systems: nearly parallel rows inside a network.
    #[test]
    fn ill_conditioned_systems_are_refused_by_both() {
        for e in [-16.0, -15.0, -14.0, -13.0, -12.5] {
            let d = 10f64.powf(e);
            let mut s = System::new(4);
            s.conductance(Some(2), None, 1e-3);
            s.conductance(Some(3), Some(2), 1e-2);
            s.conductance(Some(3), None, 1.0);
            s.add(Some(0), Some(0), 1.0);
            s.add(Some(0), Some(1), 1.0);
            s.add(Some(1), Some(0), 1.0);
            s.add(Some(1), Some(1), 1.0 + d);
            s.add(Some(1), Some(2), 1e-3);
            s.add_rhs(Some(0), 2.0);
            s.add_rhs(Some(1), 2.0 + d);
            s.current(None, Some(2), 1e-3);
            let sparse = solve(&s);
            let dense = solve_with_dense_lu(&s);
            assert!(sparse.is_err(), "d = {d:e}: sparse {sparse:?}");
            assert!(dense.is_err(), "d = {d:e}: dense {dense:?}");
        }
    }

    /// A ladder of `stages` series resistors `rs` with a shunt `rp` from
    /// each node to ground, driven by `v` at node 0 through a voltage
    /// source. Unknowns: node voltages 0..=stages, then the source current.
    fn ladder(stages: usize, rs: f64, rp: f64, v: f64) -> System {
        let n = stages + 2;
        let mut s = System::new(n);
        for k in 1..=stages {
            s.conductance(Some(k - 1), Some(k), 1.0 / rs);
            s.conductance(Some(k), None, 1.0 / rp);
        }
        s.branch(Some(0), None, n - 1);
        s.add_rhs(Some(n - 1), v);
        s
    }

    #[test]
    fn large_ladder_solves_fast_and_matches_the_closed_form() {
        // 10k nodes: the dense path would need 800 MB and about 7e11 flops.
        let (stages, rs, rp, v) = (10_000, 1.0, 1e6, 1.0);
        let sys = ladder(stages, rs, rp, v);
        let start = std::time::Instant::now();
        let sol = solve(&sys).unwrap();
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "solve took {elapsed:?}"
        );
        // Node k satisfies v[k-1] - (2 + r) v[k] + v[k+1] = 0, r = rs/rp,
        // and the last node v[N-1] = (1 + r) v[N], as if v[N+1] = v[N]. So
        // v[k] = v cosh(t (N + 1/2 - k)) / cosh(t (N + 1/2)), with
        // cosh t = 1 + r/2, that is t = 2 asinh(sqrt(r) / 2) (no
        // cancellation).
        let r = rs / rp;
        let t = 2.0 * (r.sqrt() / 2.0).asinh();
        let big_n = stages as f64;
        let exact =
            |k: usize| v * (t * (big_n + 0.5 - k as f64)).cosh() / (t * (big_n + 0.5)).cosh();
        for k in (0..=stages).step_by(97).chain([stages]) {
            let rel = (sol.x[k] - exact(k)).abs() / exact(k);
            assert!(
                rel < 1e-9,
                "node {k}: {} vs {} (rel {rel:e})",
                sol.x[k],
                exact(k)
            );
        }
        // The source current (positive into its + terminal) is minus what
        // node 0 sends into the first series resistor; node 0 has no shunt.
        let i_src = -(sol.x[0] - sol.x[1]) / rs;
        assert!(((sol.x[stages + 1] - i_src) / i_src).abs() < 1e-9);
        assert!(sol.error_bound <= MAX_RELATIVE_ERROR);
    }

    #[test]
    fn sparse_and_dense_agree_on_a_small_ladder() {
        let sys = ladder(300, 10.0, 1e3, 5.0);
        let (s, _) = solve_with_sparse_lu(&sys).unwrap();
        let (d, _) = solve_with_dense_lu(&sys).unwrap();
        for (a, b) in s.x.iter().zip(&d.x) {
            assert!(
                (a - b).abs() <= 4.0 * f64::EPSILON * b.abs().max(1e-300),
                "{a} vs {b}"
            );
        }
    }

    #[test]
    fn singular_pivot_names_the_unknown() {
        // Unknowns 0 and 1 are a floating pair; 2 is grounded. Whatever
        // order the sparse LU eliminates in, it must name 0 or 1.
        let mut s = System::new(3);
        s.conductance(Some(0), Some(1), 1e-3);
        s.conductance(Some(2), None, 1e-3);
        s.current(None, Some(2), 1e-3);
        match solve(&s) {
            Err(SolveError::Singular { index }) => assert!(index < 2, "{index}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn matrix_is_rebuilt_after_more_stamps() {
        let mut s = System::new(2);
        s.conductance(Some(0), None, 1.0);
        assert_eq!(s.matrix().get(0, 0), 1.0);
        s.conductance(Some(0), Some(1), 2.0);
        assert_eq!(s.matrix().get(0, 0), 3.0);
        assert_eq!(s.matrix().get(1, 0), -2.0);
        let t = s.clone();
        assert_eq!(s, t);
    }
}
