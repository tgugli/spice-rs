//! Modified nodal analysis: matrix assembly and linear solve.
//!
//! [`System`] holds an MNA system as stamped, with stamping helpers in which
//! `None` stands for ground (ground has no row or column). [`solve`] solves
//! it with a sparse LU factorization (left-looking, after taking out the
//! unknowns that a single equation fixes and an AMD fill-reducing column
//! ordering of `A + A^T` for the rest, with threshold partial pivoting that
//! prefers the diagonal and then the row that adds the least fill) and
//! refuses to return an answer it can't vouch for:
//!
//! - rows and columns are equilibrated by powers of two (exact), so badly
//!   scaled but well-posed circuits (milliohms next to megohms) factor well;
//! - pivoting, with a pivot that is zero or at roundoff level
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
//!   device's stamps are perturbed together, as rounding its value would
//!   (a current changes by the same amount at both of its ends),
//!   so a resistor network with a large normwise condition (a milliohm
//!   shunt between two 100 MOhm nodes) is still answered when its answer is
//!   insensitive to rounding, and refused when it isn't.
//!
//! [`solve_with_solver`] can use faer's block (supernodal) LU instead
//! ([`LinearSolver::Block`]), with the same checks around it. It is off
//! unless a caller asks for it.
//!
//! A system refused because `f64` arithmetic can't resolve it is tried once
//! more with the factorization in double-double ([`LinearSolver::Extended`]),
//! under the same checks. Its matrix is summed from the stamped terms without
//! rounding them away: where a milliohm joins two nodes that only a diode's
//! leakage of 1e-12 S ties to the rest of the circuit, the sum `1e3 + 1e-12`
//! is `1e3` in `f64`, and the pair looks floating, although every voltage is
//! well determined by the values as given. A pair that does float still
//! cancels exactly, and an answer that depends on the rounding of the values
//! themselves is still refused.
//!
//! If that fails too, both are tried on a matrix balanced over many sweeps of
//! its rows and columns ([`balance`]). One sweep isn't enough where unknowns are
//! derivatives of each other, as in a transfer function of high order: at
//! 1 GHz each is 1e10 times the last, and the last of ten looks like 0.
//!
//! The dense [`Lu`] is kept as a reference: the tests run the same checks
//! on top of it and compare the two factorizations.

mod block;
mod extended;
pub mod pencil;
mod quick;
mod sweep;

pub use quick::{Block, End, Entry, Fixed, Quick, Row, ENDS};

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::VecDeque;
use std::fmt;
use std::ops::Range;
use std::rc::Rc;
use std::sync::OnceLock;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::amd;
use faer::sparse::SymbolicSparseColMatRef;

use block::BlockLu;
use extended::{Double, Scalar};
use spice_timing::{self as timing, Counter, Phase, Size};
use sweep::Sweep;

/// The largest accepted 1-norm condition number of the equilibrated matrix.
/// Refinement converges while `condition * f64::EPSILON` is well below 1
/// (here about 2e-3); past that the factorization can't be trusted to
/// correct its own error, so the solve is refused. Accuracy itself is
/// checked separately, by the forward error bound.
pub const MAX_CONDITION: f64 = 1e13;

/// The same for a factorization in double-double.
const MAX_CONDITION_EXTENDED: f64 = 1e28;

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
/// (In units of the arithmetic's rounding error.)
const SINGULAR_PIVOT: f64 = 64.0;

/// The rounding error of a residual, relative to the sum of its terms'
/// magnitudes: a few units of the double-double arithmetic it is added up in
/// for each term.
const RESIDUAL_ROUNDING: f64 = 64.0 * <Double as Scalar>::EPSILON;

/// The most entries of the factors, per unknown, for [`Sweep`]s to be used.
const SWEPT_FILL: usize = 12;

/// The most terms of a voltage-controlled current in one equation: two for
/// each voltage (see [`System::controlled`]).
const MOST_CONTROLLED: usize = 8;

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
struct Csc<T = f64> {
    n: usize,
    /// (Shared, as matrices with one structure come one after another.)
    col_ptr: Rc<[usize]>,
    row_idx: Rc<[usize]>,
    val: Vec<T>,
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
    /// Every matrix term as stamped, in stamping order, grouped by the
    /// stamp it came from: one group is one device's contribution to one
    /// equation, such as `g * (x[a] - x[b])` for a conductance. Kept in
    /// flat arrays, as stamping happens on every Newton iteration and a
    /// small allocation per stamp would cost more than the stamp. A term is
    /// `vals[k] * x[column]` in the equation of `places[k]`.
    places: Vec<Place>,
    vals: Vec<f64>,
    /// Per group, in stamping order, its row and the end of its terms in
    /// `vals` (it starts where the previous group ends).
    groups: Vec<(usize, usize)>,
    /// Every right-hand-side term as stamped, `(row, value)`, in order.
    rhs_terms: Vec<(usize, f64)>,
    /// The groups, by index, whose next group is the same current entering
    /// another node (see [`System::value_sensitivity`]).
    group_pairs: Vec<usize>,
    /// The same for the right-hand-side terms.
    rhs_pairs: Vec<usize>,
    /// The dense assembled matrix, built on the first call to
    /// [`System::matrix`] and reset by every stamp.
    dense: OnceLock<Matrix>,
}

/// A point to return a [`System`] to: see [`System::mark`].
#[derive(Debug, Clone)]
pub struct Mark {
    n: usize,
    terms: usize,
    groups: usize,
    rhs_terms: usize,
    rhs: Vec<f64>,
}

/// Where a stamped matrix term goes: its equation and its unknown, in one
/// number, so that two long lists of them compare as fast as memory does.
/// (That is why it isn't a type of its own.)
type Place = u64;

#[inline]
fn place(row: usize, col: usize) -> Place {
    (row as u64) << 32 | col as u64
}

#[inline]
fn row_of(place: Place) -> usize {
    (place >> 32) as usize
}

#[inline]
fn col_of(place: Place) -> usize {
    (place & 0xffff_ffff) as usize
}

/// A system's stamped terms row by row: per row, its groups' terms in
/// stamping order, and its right-hand-side terms in stamping order.
type Rows = (Vec<Vec<Vec<(usize, f64)>>>, Vec<Vec<f64>>);

impl PartialEq for System {
    fn eq(&self, other: &System) -> bool {
        // The stamped terms of each equation determine everything else,
        // including the assembled matrix; whether it has been built, or how
        // stamps to different equations interleave, doesn't matter.
        self.n == other.n && self.rhs == other.rhs && self.rows() == other.rows()
    }
}

impl System {
    pub fn new(n: usize) -> System {
        assert!(u32::try_from(n).is_ok(), "{n} unknowns are too many");
        System {
            n,
            rhs: vec![0.0; n],
            places: Vec::new(),
            vals: Vec::new(),
            groups: Vec::new(),
            rhs_terms: Vec::new(),
            group_pairs: Vec::new(),
            rhs_pairs: Vec::new(),
            dense: OnceLock::new(),
        }
    }

    /// The system as stamped so far, to come back to with
    /// [`System::reset`]: Newton iterations stamp the same linear part and
    /// then a different linearization of the nonlinear devices each time.
    pub fn mark(&self) -> Mark {
        Mark {
            n: self.n,
            terms: self.vals.len(),
            groups: self.groups.len(),
            rhs_terms: self.rhs_terms.len(),
            rhs: self.rhs.clone(),
        }
    }

    /// Undo every stamp, for a system of `n` unknowns. What [`System::new`]
    /// makes, but in memory that this one already has.
    pub fn restart(&mut self, n: usize) {
        self.rhs.clear();
        self.rhs.resize(n, 0.0);
        self.places.clear();
        self.vals.clear();
        self.groups.clear();
        self.rhs_terms.clear();
        self.group_pairs.clear();
        self.rhs_pairs.clear();
        self.dense.take();
        self.n = n;
    }

    /// Undo every stamp since `mark` was taken, so the system is exactly
    /// (bit for bit) what it was then.
    ///
    /// # Panics
    ///
    /// If `mark` wasn't taken from this system, or stamps before it were
    /// undone since.
    pub fn reset(&mut self, mark: &Mark) {
        assert!(
            mark.n == self.n
                && mark.terms <= self.vals.len()
                && mark.groups <= self.groups.len()
                && mark.rhs_terms <= self.rhs_terms.len(),
            "a mark from another system"
        );
        self.places.truncate(mark.terms);
        self.vals.truncate(mark.terms);
        self.groups.truncate(mark.groups);
        self.rhs_terms.truncate(mark.rhs_terms);
        while self.group_pairs.last().is_some_and(|&g| g >= mark.groups) {
            self.group_pairs.pop();
        }
        while self.rhs_pairs.last().is_some_and(|&t| t >= mark.rhs_terms) {
            self.rhs_pairs.pop();
        }
        self.rhs.copy_from_slice(&mark.rhs);
        self.dense.take();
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

    /// The assembled matrix's entries, as (row, column, value), by column
    /// and then row. Entries that were stamped but are zero are included.
    pub fn entries(&self) -> Vec<(usize, usize, f64)> {
        let a = self.assemble();
        (0..self.n)
            .flat_map(|c| a.col(c).map(move |(r, v)| (r, c, v)).collect::<Vec<_>>())
            .collect()
    }

    /// The assembled right-hand side.
    pub fn rhs(&self) -> &[f64] {
        &self.rhs
    }

    /// Add `v` at `(r, c)`; nothing if either is ground.
    pub fn add(&mut self, r: Option<usize>, c: Option<usize>, v: f64) {
        self.add_group(r, &[(c, v)]);
    }

    /// Add one device's terms to row `r` as a group (see `terms`); terms
    /// in a ground column, or a ground row, are dropped.
    pub fn add_group(&mut self, r: Option<usize>, terms: &[(Option<usize>, f64)]) {
        let Some(row) = r else { return };
        let start = self.vals.len();
        for &(c, val) in terms {
            let Some(col) = c else { continue };
            self.push(row, col, val);
        }
        self.end_group(row, start);
    }

    /// The matrix terms of a current from node `from` to node `to` that
    /// depends on at most four voltages: for each, its two nodes (positive first) and the
    /// current's derivative with respect to it. One group in each node's
    /// equation (see [`System::add_group`]).
    #[inline]
    pub fn controlled(
        &mut self,
        from: Option<usize>,
        to: Option<usize>,
        controls: impl Iterator<Item = (Option<usize>, Option<usize>, f64)>,
    ) {
        // The terms where the current leaves. Where it enters they are the
        // same, negated.
        let (mut cols, mut vals) = ([0; MOST_CONTROLLED], [0.0; MOST_CONTROLLED]);
        let mut len = 0;
        for (pos, neg, g) in controls {
            for (col, val) in [(pos, g), (neg, -g)] {
                if let Some(col) = col {
                    self.check_column(col);
                    (cols[len], vals[len]) = (col, val);
                    len += 1;
                }
            }
        }
        let (cols, vals) = (&cols[..len], &mut vals[..len]);
        let first = self.groups.len();
        for row in [from, to] {
            if let Some(row) = row {
                let start = self.vals.len();
                self.places.extend(cols.iter().map(|&col| place(row, col)));
                self.vals.extend_from_slice(vals);
                self.end_group(row, start);
            }
            for v in vals.iter_mut() {
                *v = -*v;
            }
        }
        self.pair_groups(first);
    }

    /// If two groups were stamped since there were `first`, make them a
    /// pair.
    #[inline]
    fn pair_groups(&mut self, first: usize) {
        if self.groups.len() == first + 2 {
            self.group_pairs.push(first);
        }
    }

    /// Add a matrix term. Panics if `col` isn't a column. A row that isn't one
    /// fails when its group ends.
    #[inline]
    fn push(&mut self, row: usize, col: usize, val: f64) {
        self.check_column(col);
        self.places.push(place(row, col));
        self.vals.push(val);
    }

    #[inline]
    fn check_column(&self, col: usize) {
        if col >= self.n {
            panic!(
                "index out of bounds: column {col} in a system of {}",
                self.n
            );
        }
    }

    /// Make the terms from index `start` on, if there are any, a group of row
    /// `row`.
    #[inline]
    fn end_group(&mut self, row: usize, start: usize) {
        if self.vals.len() > start {
            assert!(row < self.n, "equation {row} in a system of {}", self.n);
            self.dense.take();
            self.groups.push((row, self.vals.len()));
        }
    }

    /// Add `v` to the right-hand side of equation `r`; nothing for ground.
    #[inline]
    pub fn add_rhs(&mut self, r: Option<usize>, v: f64) {
        if let Some(r) = r {
            self.rhs[r] += v;
            self.rhs_terms.push((r, v));
        }
    }

    /// Make the right-hand side zero, as if nothing had been stamped there.
    pub fn clear_rhs(&mut self) {
        self.rhs.fill(0.0);
        self.rhs_terms.clear();
        self.rhs_pairs.clear();
    }

    /// How many matrix terms have been stamped so far, for
    /// [`System::transposed`].
    pub fn term_count(&self) -> usize {
        self.vals.len()
    }

    /// The transposed matrix, with a zero right-hand side. `ends` is
    /// [`System::term_count`] after each device was stamped: a device's
    /// terms that land in one equation of the transpose become one group
    /// there (see [`System::add_group`]).
    ///
    /// # Panics
    ///
    /// If `ends` isn't increasing or doesn't cover every term.
    pub fn transposed(&self, ends: &[usize]) -> System {
        assert_eq!(ends.last().copied().unwrap_or(0), self.vals.len());
        let mut out = System::new(self.n);
        let mut start = 0;
        for &end in ends {
            let mut terms: Vec<_> = self.terms(start..end).collect();
            terms.sort_by_key(|&(_, col, _)| col);
            for group in terms.chunk_by(|a, b| a.1 == b.1) {
                let row: Vec<_> = group.iter().map(|&(r, _, v)| (Some(r), v)).collect();
                out.add_group(Some(group[0].1), &row);
            }
            start = end;
        }
        out
    }

    /// A conductance `g` between nodes `a` and `b`. From a node to itself it
    /// carries no current, and nothing is stamped: `+g - g` added to the
    /// node's other terms would round, and what is left could pass for a
    /// path to ground in a floating circuit.
    pub fn conductance(&mut self, a: Option<usize>, b: Option<usize>, g: f64) {
        if a == b {
            return;
        }
        let first = self.groups.len();
        self.add_group(a, &[(a, g), (b, -g)]);
        self.add_group(b, &[(b, g), (a, -g)]);
        self.pair_groups(first);
    }

    /// A fixed current `i` flowing from node `from`, through the element, to
    /// node `to`: it leaves `from` and enters `to`.
    #[inline]
    pub fn current(&mut self, from: Option<usize>, to: Option<usize>, i: f64) {
        let first = self.rhs_terms.len();
        self.add_rhs(from, -i);
        self.add_rhs(to, i);
        if self.rhs_terms.len() == first + 2 {
            self.rhs_pairs.push(first);
        }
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

    /// The matrix terms stamped at `range`, as (row, column, value).
    #[inline]
    fn terms(&self, range: Range<usize>) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        let vals = &self.vals[range.clone()];
        let places = self.places[range].iter();
        places.zip(vals).map(|(&p, &v)| (row_of(p), col_of(p), v))
    }

    /// The groups in stamping order, as (row, terms), where a term is
    /// (column, value).
    #[inline]
    fn group_terms(
        &self,
    ) -> impl Iterator<Item = (usize, impl Iterator<Item = (usize, f64)> + '_)> + '_ {
        let mut start = 0;
        self.groups.iter().map(move |&(row, end)| {
            let range = std::mem::replace(&mut start, end)..end;
            (row, self.terms(range).map(|(_, c, v)| (c, v)))
        })
    }

    /// The stamped terms row by row (see [`Rows`]).
    fn rows(&self) -> Rows {
        let mut groups = vec![Vec::new(); self.n];
        for (r, terms) in self.group_terms() {
            groups[r].push(terms.collect::<Vec<_>>());
        }
        let mut rhs = vec![Vec::new(); self.n];
        for &(r, v) in &self.rhs_terms {
            rhs[r].push(v);
        }
        (groups, rhs)
    }

    /// The assembled matrix in sparse form. Each entry is the sum of its
    /// stamped terms, added in stamping order starting from 0.0, exactly as
    /// accumulating them into a dense matrix one stamp at a time would.
    fn assemble(&self) -> Csc {
        let n = self.n;
        // (column, row, value), in stamping order; a stable sort by
        // (column, row) keeps that order among an entry's terms.
        let terms = self.terms(0..self.vals.len());
        let mut terms: Vec<_> = terms.map(|(r, c, v)| (c, r, v)).collect();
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
            col_ptr: col_ptr.into(),
            row_idx: row_idx.into(),
            val,
        }
    }

    /// `b - A x` from the stamped terms, accumulated in double-double
    /// (error-free products and sums) and rounded once at the end. Each
    /// row adds its right-hand-side terms, then its matrix terms, each in
    /// stamping order.
    fn residual(&self, x: &[f64]) -> Vec<f64> {
        #[cfg(target_arch = "x86_64")]
        {
            /// The same with `mul_add` as one instruction instead of a call,
            /// which a build for any x86-64 can't assume.
            #[target_feature(enable = "fma")]
            fn with_fma(sys: &System, x: &[f64]) -> Vec<f64> {
                sys.residual_terms(x)
            }
            if std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: the processor has the feature that this needs.
                return unsafe { with_fma(self, x) };
            }
        }
        self.residual_terms(x)
    }

    #[inline(always)]
    fn residual_terms(&self, x: &[f64]) -> Vec<f64> {
        let mut acc = vec![TwoSum::default(); self.n];
        for &(r, v) in &self.rhs_terms {
            acc[r].add(v, 0.0);
        }
        for (row, terms) in self.group_terms() {
            let mut sum = acc[row];
            for (c, v) in terms {
                // p + pe == -v * x[c] exactly.
                let p = -v * x[c];
                let pe = (-v).mul_add(x[c], -p);
                sum.add(p, pe);
            }
            acc[row] = sum;
        }
        acc.iter().map(TwoSum::value).collect()
    }

    /// How much the equations' residuals at `x` move when stamped values
    /// change by a relative 1, for every value that rounds on its own.
    ///
    /// A device group moves as one, as rounding a device's value moves all of
    /// its stamps together: by `|group(x)|`. So does a current from one node
    /// to another, which leaves the one exactly as it enters the other. (Taken
    /// apart, the rounding of a capacitor's current in a short time step, a
    /// large conductance times its voltage less nearly as much again, would
    /// look like a charge added to a node that has nowhere to go.) What is
    /// alone in its equation comes first, summed for each row.
    fn value_sensitivity(&self, x: &[f64]) -> Vec<Sensitivity> {
        /// Put what is alone among `sizes`, `(row, size)`, in `alone`, and the
        /// pairs, whose first ones are at the indices `paired`, in `pairs`.
        fn add(
            mut sizes: impl Iterator<Item = (usize, f64)>,
            paired: &[usize],
            alone: &mut [f64],
            pairs: &mut Vec<Sensitivity>,
        ) {
            let mut k = 0;
            for &pair in paired {
                for (row, size) in sizes.by_ref().take(pair - k) {
                    alone[row] += size;
                }
                let (row, size) = sizes.next().expect("a pair has two");
                let (to, _) = sizes.next().expect("a pair has two");
                pairs.push(Sensitivity {
                    row,
                    to: Some(to),
                    size,
                });
                k = pair + 2;
            }
            for (row, size) in sizes {
                alone[row] += size;
            }
        }
        let mut alone = vec![0.0; self.n];
        let mut pairs = Vec::with_capacity(self.group_pairs.len() + self.rhs_pairs.len());
        let groups = self.group_terms().map(|(r, terms)| {
            let group: f64 = terms.map(|(c, v)| v * x[c]).sum();
            (r, group.abs())
        });
        add(groups, &self.group_pairs, &mut alone, &mut pairs);
        let rhs = self.rhs_terms.iter().map(|&(r, v)| (r, v.abs()));
        add(rhs, &self.rhs_pairs, &mut alone, &mut pairs);
        let alone = alone.into_iter().enumerate();
        alone
            .map(|(row, size)| Sensitivity {
                row,
                to: None,
                size,
            })
            .chain(pairs)
            .collect()
    }

    /// Per row, the sum of the magnitudes of the terms of its residual at
    /// `x`, which the rounding of [`System::residual`] is relative to.
    fn residual_scale(&self, x: &[f64]) -> Vec<f64> {
        let mut scale = vec![0.0; self.n];
        for (r, c, v) in self.terms(0..self.vals.len()) {
            scale[r] += (v * x[c]).abs();
        }
        for &(r, v) in &self.rhs_terms {
            scale[r] += v.abs();
        }
        scale
    }
}

/// What one rounding error changes: equation `row` by `size`, and `to`, if
/// there is one, by as much the other way.
struct Sensitivity {
    row: usize,
    to: Option<usize>,
    size: f64,
}

/// The structure of a [`System`]: where each stamped term lands in the
/// assembled matrix, and the column ordering for that matrix. Newton
/// iterations and time steps restamp the same devices, almost always in the
/// same order, so consecutive systems share a pattern; reusing it skips
/// the sort in [`System::assemble`] and the AMD ordering, and gives
/// exactly the same matrix and ordering (see [`Pattern::assemble`]).
#[derive(Debug, Clone, PartialEq)]
struct Pattern {
    n: usize,
    /// The place of every stamped term, in stamping order: what a system has
    /// to match, along with `n`, to use the pattern as it is.
    places: Vec<Place>,
    /// For every term, the index of its entry in the assembled `val`.
    slots: Vec<usize>,
    col_ptr: Rc<[usize]>,
    row_idx: Rc<[usize]>,
    /// See [`Pattern::order`].
    order: OnceCell<Ordering>,
}

/// How a system compares with a [`Pattern`]: see [`Pattern::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fit {
    /// Its terms are at the same positions in the same order.
    Same,
    /// Its matrix has entries in the same places, from other terms.
    Restamped,
    /// Its matrix has another structure.
    Different,
}

impl Pattern {
    fn of(sys: &System) -> Pattern {
        let a = sys.assemble();
        let mut pattern = Pattern {
            n: sys.n,
            places: Vec::new(),
            slots: Vec::new(),
            order: OnceCell::new(),
            col_ptr: a.col_ptr,
            row_idx: a.row_idx,
        };
        let fits = pattern.place(sys);
        assert!(fits, "every stamped term has an entry");
        pattern
    }

    /// Find where each term of `sys` lands. Returns `false`, leaving `self`
    /// as it was, if the matrix of `sys` has entries in other places than
    /// this structure.
    fn place(&mut self, sys: &System) -> bool {
        if sys.n != self.n {
            return false;
        }
        let mut slots = Vec::with_capacity(sys.vals.len());
        let mut filled = vec![false; self.row_idx.len()];
        for &p in &sys.places {
            let (row, col) = (row_of(p), col_of(p));
            let start = self.col_ptr[col];
            let entries = &self.row_idx[start..self.col_ptr[col + 1]];
            let Ok(k) = entries.binary_search(&row) else {
                return false;
            };
            slots.push(start + k);
            filled[start + k] = true;
        }
        if filled.contains(&false) {
            return false;
        }
        self.slots = slots;
        self.places.clone_from(&sys.places);
        true
    }

    /// Make this the pattern of `sys`, if its matrix has this structure,
    /// and say what of the last system's can be kept. The same matrix can
    /// be stamped differently: a transistor whose drain and source trade
    /// places stamps the same entries in another order. The ordering and the
    /// factorization depend on the matrix alone, so they stay good.
    fn fit(&mut self, sys: &System) -> Fit {
        if self.matches(sys) {
            Fit::Same
        } else if self.place(sys) {
            Fit::Restamped
        } else {
            Fit::Different
        }
    }

    /// The column ordering for `a`, a matrix with this structure. Found on
    /// first use: the block solver has its own.
    fn order(&self, a: &Csc) -> &Ordering {
        self.order.get_or_init(|| {
            let _t = timing::enter(Phase::Order);
            timing::count(Counter::Orderings, 1);
            Work::count(|w| w.orderings += 1);
            Ordering::of(a)
        })
    }

    /// Whether `sys` has exactly this structure: the same size, and terms
    /// stamped at the same positions in the same order.
    fn matches(&self, sys: &System) -> bool {
        sys.n == self.n && sys.places == self.places
    }

    /// The assembled matrix of `sys`, which must [`Pattern::matches`] it.
    /// It is bit-for-bit what [`System::assemble`] gives: every entry
    /// starts at 0.0 and gets its terms added in stamping order.
    /// In [`Double`] the sums keep what `f64` rounds away.
    fn assemble<T: Scalar>(&self, sys: &System) -> Csc<T> {
        let mut val = vec![T::default(); self.row_idx.len()];
        for (&slot, &v) in self.slots.iter().zip(&sys.vals) {
            val[slot] += v.into();
        }
        Csc {
            n: self.n,
            col_ptr: self.col_ptr.clone(),
            row_idx: self.row_idx.clone(),
            val,
        }
    }
}

/// What [`solve`] keeps from the last system it solved on this thread:
/// its pattern, its factorization to replay on the next one (see
/// [`SparseLu::refactor`]), and, after [`solve_unverified`], the refined
/// answer, to finish checking if [`solve`] is asked for the same system.
struct Cache {
    solver: LinearSolver,
    pattern: Pattern,
    lu: Option<Factors>,
    draft: Option<Draft>,
}

/// A refined answer that hasn't had the condition estimate and error bound,
/// with the values of the system it answers (whose structure is the
/// cache's pattern).
struct Draft {
    vals: Vec<f64>,
    rhs_terms: Vec<(usize, f64)>,
    refined: Refined,
}

impl Draft {
    /// Whether `sys`, which has the cache's pattern, has exactly (bit for
    /// bit) the values this answers.
    fn answers(&self, sys: &System) -> bool {
        // (Looking at every value is faster than stopping at the first that
        // differs: many are compared at a time.)
        let differs = |a: f64, b: f64| a.to_bits() ^ b.to_bits();
        let vals = sys.vals.iter().zip(&self.vals);
        let rhs = sys.rhs_terms.iter().zip(&self.rhs_terms);
        sys.vals.len() == self.vals.len()
            && sys.rhs_terms.len() == self.rhs_terms.len()
            && vals.fold(0, |d, (&a, &b)| d | differs(a, b)) == 0
            && rhs.fold(0, |d, (&(r, a), &(r2, b))| {
                d | (r ^ r2) as u64 | differs(a, b)
            }) == 0
    }
}

thread_local! {
    static LAST: RefCell<Option<Cache>> = const { RefCell::new(None) };
    static WORK: Cell<Work> = const { Cell::new(Work::NONE) };
}

/// How much work the sparse solver did, for tests that a circuit doesn't
/// take more than it needs: unlike a time, it is the same on every machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Work {
    /// Times a structure was analyzed and ordered.
    pub orderings: usize,
    /// Factorizations that couldn't replay the one before.
    pub fresh_factorizations: usize,
    /// The most entries `L` and `U` had together in one of those.
    pub most_entries: usize,
}

impl Work {
    const NONE: Work = Work {
        orderings: 0,
        fresh_factorizations: 0,
        most_entries: 0,
    };

    fn count(f: impl FnOnce(&mut Work)) {
        let mut work = WORK.get();
        f(&mut work);
        WORK.set(work);
    }
}

/// The [`Work`] done on this thread since the last call.
pub fn take_work() -> Work {
    WORK.replace(Work::NONE)
}

/// A double-double accumulator.
#[derive(Debug, Clone, Copy, Default)]
struct TwoSum {
    hi: f64,
    lo: f64,
}

impl TwoSum {
    /// Add `p + pe`, where `pe` is a low-order correction to `p`.
    #[inline(always)]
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
    /// Whether it was calculated in double-double.
    fn extended(&self) -> bool {
        false
    }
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
            if !(pmax > 0.0 && pmax > SINGULAR_PIVOT * f64::EPSILON * colmax[k]) {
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

/// A column ordering in three parts: the matrix's singletons come off first
/// (see [`Singletons`]), and what is left is ordered to reduce fill, by
/// approximate minimum degree on the pattern of `A + A^T`, as KLU does for
/// circuit matrices.
///
/// Taking the singletons out matters for accuracy, not only for speed. The
/// current of a source holding a supply node appears in that node's equation
/// alone. Left to the fill-reducing order it can come last, and the supply
/// node's equation, which has large entries for every device on the supply,
/// is then used as the pivot row of some other node. The source current is
/// carried along from node to node, multiplied by a small factor each time,
/// until its own pivot is too small to tell from zero.
///
/// For the rest, MNA matrices are structurally almost symmetric, and an
/// ordering for `A + A^T` keeps a node that many devices share (a common
/// input, a supply behind a resistance) to the end, so its row doesn't fill
/// in. (COLAMD, which orders for `A^T A`, sees such a row as a clique of
/// every column it touches, and a circuit of N branches on one node fills
/// in as N^2.)
///
/// The ordering depends only on where a matrix has entries, not on their
/// values, so a system with the same structure as an earlier one reuses it
/// (see [`Pattern`]).
#[derive(Debug, Clone, PartialEq)]
struct Ordering {
    perm: Vec<usize>,
    /// Per row, the step whose pivot row it is if no pivot is swapped: its
    /// place on the diagonal of the ordered matrix.
    row_place: Vec<usize>,
}

impl Ordering {
    fn of(a: &Csc) -> Ordering {
        let n = a.n;
        let singletons = Singletons::of(a);
        let mut perm = Vec::with_capacity(n);
        let rows = singletons.row_of_columns();
        perm.extend_from_slice(&singletons.columns);
        perm.extend(singletons.order_rest(a, &rows));
        perm.extend(singletons.rows.iter().rev());
        let mut row_place = vec![0; n];
        for (j, &c) in perm.iter().enumerate() {
            row_place[rows[c]] = j;
        }
        Ordering { perm, row_place }
    }
}

/// The unknowns that can be eliminated without changing the rest of the
/// matrix, found by repeatedly taking out a column or row that has a single
/// entry among those left, together with the row or column it meets there
/// (the 1 x 1 blocks at the two ends of a block triangular form).
///
/// - A column with one entry left is eliminated at the start: its pivot is
///   the only candidate, so it has no `L` entries and updates nothing.
/// - A row with one entry left fixes that unknown from ones already known.
///   Its column is eliminated at the end, in reverse order of removal. No
///   other column left has an entry in the row, so the row is untouched
///   until then, and is the only candidate.
///
/// A voltage source from a node to ground gives one of each: its current is
/// in the node's equation alone, and its own equation holds the node's
/// voltage alone. With both gone, a source from that node to another one is
/// next, and so on through any tree of grounded sources.
struct Singletons {
    /// The columns to eliminate first, in order.
    columns: Vec<usize>,
    /// The columns to eliminate last, in reverse order.
    rows: Vec<usize>,
    /// The column each row was taken out with (`usize::MAX` if it wasn't).
    partner: Vec<usize>,
    /// Whether each row and each column is still there afterwards.
    row_left: Vec<bool>,
    col_left: Vec<bool>,
}

impl Singletons {
    fn of(a: &Csc) -> Singletons {
        /// How many entries a line (row or column) has left, and the XOR of
        /// their positions: with one entry left, that is its position.
        #[derive(Clone, Copy, Default)]
        struct Line {
            count: usize,
            xor: usize,
        }
        enum Single {
            Column(usize),
            Row(usize),
        }
        let n = a.n;
        let mut rows = vec![Line::default(); n];
        let mut cols = vec![Line::default(); n];
        // The columns of each row's entries.
        let mut by_row = vec![Vec::new(); n];
        for c in 0..n {
            for &r in &a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]] {
                rows[r].count += 1;
                rows[r].xor ^= c;
                cols[c].count += 1;
                cols[c].xor ^= r;
                by_row[r].push(c);
            }
        }
        let mut found = Singletons {
            columns: Vec::new(),
            rows: Vec::new(),
            partner: vec![usize::MAX; n],
            row_left: vec![true; n],
            col_left: vec![true; n],
        };
        let mut queue: VecDeque<Single> = VecDeque::new();
        queue.extend((0..n).filter(|&c| cols[c].count == 1).map(Single::Column));
        queue.extend((0..n).filter(|&r| rows[r].count == 1).map(Single::Row));
        while let Some(next) = queue.pop_front() {
            // It may have lost its last entry, or been taken out, since.
            let (r, c) = match next {
                Single::Column(c) if found.col_left[c] && cols[c].count == 1 => {
                    found.columns.push(c);
                    (cols[c].xor, c)
                }
                Single::Row(r) if found.row_left[r] && rows[r].count == 1 => {
                    let c = rows[r].xor;
                    found.rows.push(c);
                    (r, c)
                }
                _ => continue,
            };
            found.partner[r] = c;
            found.row_left[r] = false;
            found.col_left[c] = false;
            for &c in &by_row[r] {
                cols[c].count -= 1;
                cols[c].xor ^= r;
                if found.col_left[c] && cols[c].count == 1 {
                    queue.push_back(Single::Column(c));
                }
            }
            for &r in &a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]] {
                rows[r].count -= 1;
                rows[r].xor ^= c;
                if found.row_left[r] && rows[r].count == 1 {
                    queue.push_back(Single::Row(r));
                }
            }
        }
        found
    }

    /// Per column, the row it goes with: the one it was taken out with, or,
    /// for a column that is left, its own row, or, if that was taken out with
    /// another column, that one's row, and so on.
    fn row_of_columns(&self) -> Vec<usize> {
        let mut rows: Vec<usize> = (0..self.partner.len()).collect();
        for (c, row) in rows.iter_mut().enumerate() {
            while self.col_left[c] && !self.row_left[*row] {
                *row = self.partner[*row];
            }
        }
        for (r, &c) in self.partner.iter().enumerate() {
            if c != usize::MAX {
                rows[c] = r;
            }
        }
        rows
    }

    /// The fill-reducing order of the columns that are left. `rows` is
    /// [`Singletons::row_of_columns`].
    fn order_rest(&self, a: &Csc, rows: &[usize]) -> Vec<usize> {
        let cols: Vec<usize> = (0..a.n).filter(|&c| self.col_left[c]).collect();
        let n = cols.len();
        if n == 0 {
            return cols;
        }
        // The order works on the pattern of A + A^T, so it matters which row
        // is numbered like which column.
        let mut number = vec![usize::MAX; a.n];
        for (k, &c) in cols.iter().enumerate() {
            number[rows[c]] = k;
        }
        let mut col_ptr = vec![0];
        let mut row_idx = Vec::new();
        for &c in &cols {
            let start = row_idx.len();
            row_idx.extend(
                a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]]
                    .iter()
                    .filter(|&&r| self.row_left[r])
                    .map(|&r| number[r]),
            );
            row_idx[start..].sort_unstable();
            col_ptr.push(row_idx.len());
        }
        let mut perm = vec![0usize; n];
        let mut perm_inv = vec![0usize; n];
        // AMD forms the pattern of A + A^T itself from the whole of A.
        let mut mem = MemBuffer::new(amd::order_scratch::<usize>(n, row_idx.len()));
        amd::order(
            &mut perm,
            &mut perm_inv,
            // The constructor checks the structure, so a bug here panics.
            SymbolicSparseColMatRef::new_checked(n, n, &col_ptr, None, &row_idx),
            amd::Control::default(),
            MemStack::new(&mut mem),
        )
        .unwrap_or_else(|e| panic!("sparse LU ordering failed: {e:?}"));
        perm.iter().map(|&k| cols[k]).collect()
    }
}

/// How much smaller than the largest candidate a pivot may be and still be
/// taken for adding less fill (KLU's default for the diagonal; see
/// [`choose_pivot`]). The growth it allows is bounded by
/// `1 / PIVOT_TOLERANCE` per step, and refinement, the condition estimate and
/// the error bound still check every answer.
const PIVOT_TOLERANCE: f64 = 1e-3;

/// A sparse LU factorization `P A Q = L U` (left-looking, Gilbert-Peierls):
/// `Q` is the fill-reducing [`Ordering`], and `P` comes from threshold
/// partial pivoting that keeps close to that ordering (see
/// [`choose_pivot`]). Step `j` eliminates unknown `col_perm[j]` with pivot row
/// `pivot_row[j]`.
///
/// Every operation of a factorization is recorded in the order it was done,
/// so the next matrix with the same structure can be factored again by
/// replaying them ([`SparseLu::refactor`]) without the symbolic work. The
/// replay checks at every step that the pivoting rule picks the same row as
/// before; where it does, the replay has done exactly the operations a
/// fresh factorization would, so the factors are the same bit for bit.
#[derive(Debug, Clone)]
struct SparseLu<T = f64> {
    n: usize,
    col_perm: Vec<usize>,
    /// See [`Ordering::row_place`].
    row_place: Vec<usize>,
    /// Per step, the original row of its pivot; per original row, its step.
    pivot_row: Vec<usize>,
    row_step: Vec<usize>,
    /// Per step `j`, the pivot candidates (rows not yet pivoted that column
    /// `j` reaches), in the order they were found: `cand[cand_ptr[j]..
    /// cand_ptr[j + 1]]`, original rows. Every candidate but the pivot is an
    /// entry of `L`, with its value in `l_val` at the same position (the
    /// pivot's slot holds 1).
    cand_ptr: Vec<usize>,
    cand: Vec<usize>,
    l_val: Vec<T>,
    /// The candidates as steps (each row's step), for the solves.
    cand_step: Vec<usize>,
    /// Per step `j`, the earlier steps `k` whose `L` column updated column
    /// `j`, in the (topological) order they were applied: `u_step[u_ptr[j]..
    /// u_ptr[j + 1]]`, with `U[k, j]` in `u_val`.
    u_ptr: Vec<usize>,
    u_step: Vec<usize>,
    u_val: Vec<T>,
    /// `U[j, j]`.
    u_diag: Vec<T>,
    /// The solves in a faster order, made once this is used again: `L`, `U`,
    /// `U^T`, `L^T`. None for factors with much fill, whose long columns are
    /// fast as they are.
    sweeps: Option<Box<[Sweep; 4]>>,
}

/// Which candidate the pivoting rule takes at step `j`, among `cand`
/// (positions into it), with values `x[row]`. Any that is at least
/// `PIVOT_TOLERANCE` of the largest, and not itself at roundoff level
/// (`floor`), is large enough. Of those it takes the row on the diagonal of
/// the ordering (`place[row] == j`, see [`Ordering::row_place`]) or, without
/// it, the one whose place comes first. If none is large enough it takes the
/// first of the largest. NaN counts as largest, so it is picked and then
/// refused as a pivot.
///
/// Which row stands in for a small diagonal decides how much fills in. The
/// row's entries spread to every row still to be eliminated with this column,
/// and the rows placed last are those of the parts everything hangs on, such
/// as the middle of a supply grid. In logic on a supply grid, a gate whose
/// driver is off for one Newton iterate has no diagonal to speak of, but both
/// the next gate and the grid depend on its voltage. Taking the largest there
/// took grid rows for thousands of gates, and filled in the matrix. A row
/// with an early place is near this one in the ordering, and shares most of
/// its entries.
fn choose_pivot<T: Scalar>(
    cand: &[usize],
    x: &[T],
    place: &[usize],
    j: usize,
    floor: f64,
) -> Option<usize> {
    if cand.len() == 1 {
        return Some(0);
    }
    let size = |r: usize| x[r].to_f64().abs();
    let mut largest: Option<(usize, f64)> = None;
    let mut diagonal = None;
    for (p, &r) in cand.iter().enumerate() {
        let v = size(r);
        if place[r] == j {
            diagonal = Some((p, v));
        }
        match largest {
            Some((_, max)) if !(v > max || v.is_nan()) || max.is_nan() => {}
            _ => largest = Some((p, v)),
        }
    }
    let (p_max, max) = largest?;
    let large_enough = |v: f64| v >= PIVOT_TOLERANCE * max && v > floor;
    match diagonal {
        Some((p, v)) if large_enough(v) => Some(p),
        _ => (0..cand.len())
            .filter(|&p| large_enough(size(cand[p])))
            .min_by_key(|&p| place[cand[p]])
            .or(Some(p_max)),
    }
}

impl<T: Scalar> SparseLu<T> {
    /// Factor `a`, eliminating columns in `order`, which must be
    /// [`Ordering::of`] a matrix with the structure of `a`. A pivot at or
    /// below `SINGULAR_PIVOT * (largest entry of that column of A)` is
    /// singular, exactly as in [`Lu::factor`], and so is a column with no
    /// candidate at all; the error names the unknown whose column it is,
    /// at the first step where elimination broke down.
    fn factor(a: &Csc<T>, order: &Ordering) -> Result<SparseLu<T>, SolveError> {
        let n = a.n;
        const NONE: usize = usize::MAX;
        let mut lu = SparseLu {
            n,
            col_perm: order.perm.clone(),
            row_place: order.row_place.clone(),
            pivot_row: vec![NONE; n],
            row_step: vec![NONE; n],
            cand_ptr: Vec::with_capacity(n + 1),
            cand: Vec::new(),
            l_val: Vec::new(),
            cand_step: Vec::new(),
            u_ptr: Vec::with_capacity(n + 1),
            u_step: Vec::new(),
            u_val: Vec::new(),
            u_diag: vec![T::default(); n],
            sweeps: None,
        };
        lu.cand_ptr.push(0);
        lu.u_ptr.push(0);
        // Dense work column by original row, and which rows it holds.
        let mut x = vec![T::default(); n];
        let mut touched = vec![false; n];
        let mut rows: Vec<usize> = Vec::new();
        // Depth-first search over earlier steps, for the topological order
        // of the updates: `visited` marks steps, `stack` holds (step,
        // position in its candidate list), `post` collects the postorder.
        let mut visited = vec![false; n];
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let mut post: Vec<usize> = Vec::new();
        for j in 0..n {
            let c = lu.col_perm[j];
            let range = a.col_ptr[c]..a.col_ptr[c + 1];
            let mut colmax = 0.0_f64;
            post.clear();
            // Unpivoted rows of this column, in the order they are reached.
            let start = lu.cand.len();
            for k in range.clone() {
                let r = a.row_idx[k];
                let v = a.val[k];
                colmax = colmax.max(v.to_f64().abs());
                x[r] = v;
                if !touched[r] {
                    touched[r] = true;
                    rows.push(r);
                }
                let s = lu.row_step[r];
                if s == NONE {
                    continue;
                }
                if visited[s] {
                    continue;
                }
                visited[s] = true;
                stack.push((s, lu.cand_ptr[s]));
                while let Some(&mut (s, ref mut pos)) = stack.last_mut() {
                    let end = lu.cand_ptr[s + 1];
                    let mut pushed = false;
                    while *pos < end {
                        let r = lu.cand[*pos];
                        *pos += 1;
                        if !touched[r] {
                            touched[r] = true;
                            rows.push(r);
                        }
                        let t = lu.row_step[r];
                        if t != NONE && t != s && !visited[t] {
                            visited[t] = true;
                            stack.push((t, lu.cand_ptr[t]));
                            pushed = true;
                            break;
                        }
                    }
                    if !pushed {
                        stack.pop();
                        post.push(s);
                    }
                }
            }
            // Apply the updates in topological order (reverse postorder).
            for &k in post.iter().rev() {
                visited[k] = false;
                let xk = x[lu.pivot_row[k]];
                lu.u_step.push(k);
                lu.u_val.push(xk);
                for p in lu.cand_ptr[k]..lu.cand_ptr[k + 1] {
                    let r = lu.cand[p];
                    if r != lu.pivot_row[k] {
                        x[r] -= lu.l_val[p] * xk;
                    }
                }
            }
            lu.u_ptr.push(lu.u_step.len());
            for &r in &rows {
                if lu.row_step[r] == NONE {
                    lu.cand.push(r);
                }
            }
            let floor = SINGULAR_PIVOT * T::EPSILON * colmax;
            let pivot = choose_pivot(&lu.cand[start..], &x, &lu.row_place, j, floor)
                .map(|p| lu.cand[start + p])
                .filter(|&r| x[r].to_f64().abs() > 0.0 && x[r].to_f64().abs() > floor);
            let Some(pr) = pivot else {
                return Err(SolveError::Singular { index: c });
            };
            let d = x[pr];
            lu.u_diag[j] = d;
            lu.pivot_row[j] = pr;
            lu.row_step[pr] = j;
            for p in start..lu.cand.len() {
                let r = lu.cand[p];
                lu.l_val.push(if r == pr { T::from(1.0) } else { x[r] / d });
            }
            lu.cand_ptr.push(lu.cand.len());
            for &r in &rows {
                x[r] = T::default();
                touched[r] = false;
            }
            rows.clear();
        }
        lu.cand_step = lu.cand.iter().map(|&r| lu.row_step[r]).collect();
        let (l, u) = lu.nnz();
        Work::count(|w| {
            w.fresh_factorizations += 1;
            w.most_entries = w.most_entries.max(l + u);
        });
        timing::size(Size::FactorEntries, l + u);
        Ok(lu)
    }

    /// Factor `a`, which has the structure of the matrix this was factored
    /// from, by replaying the recorded operations. Returns `Ok(false)`,
    /// leaving `self` unusable, as soon as the pivoting rule picks a
    /// different row than last time, so the caller factors afresh; a
    /// singular pivot is the same error a fresh factorization gives, since
    /// everything up to it was the same.
    fn refactor(&mut self, a: &Csc<T>) -> Result<bool, SolveError> {
        let n = self.n;
        debug_assert_eq!(a.n, n);
        let (l, u) = self.nnz();
        timing::size(Size::FactorEntries, l + u);
        let mut x = vec![T::default(); n];
        for j in 0..n {
            if !self.refactor_column(a, j, &mut x)? {
                return Ok(false);
            }
        }
        if self.sweeps.is_none() {
            self.sweeps = self.sweeps();
        }
        Ok(true)
    }

    /// Step `j` of [`SparseLu::refactor`]. `x` is zero before and after.
    #[inline(always)]
    fn refactor_column(&mut self, a: &Csc<T>, j: usize, x: &mut [T]) -> Result<bool, SolveError> {
        let c = self.col_perm[j];
        let mut colmax = 0.0_f64;
        for k in a.col_ptr[c]..a.col_ptr[c + 1] {
            let v = a.val[k];
            colmax = larger(colmax, v.to_f64().abs());
            x[a.row_idx[k]] = v;
        }
        for p in self.u_ptr[j]..self.u_ptr[j + 1] {
            let k = self.u_step[p];
            let pk = self.pivot_row[k];
            let xk = x[pk];
            self.u_val[p] = xk;
            // This changes `x[pk]` too, which nothing reads again.
            let l = self.cand_ptr[k]..self.cand_ptr[k + 1];
            for (&r, &v) in self.cand[l.clone()].iter().zip(&self.l_val[l]) {
                x[r] -= v * xk;
            }
        }
        let range = self.cand_ptr[j]..self.cand_ptr[j + 1];
        let cand = &self.cand[range.clone()];
        let floor = SINGULAR_PIVOT * T::EPSILON * colmax;
        let pr = self.pivot_row[j];
        if choose_pivot(cand, x, &self.row_place, j, floor).map(|p| cand[p]) != Some(pr) {
            return Ok(false);
        }
        let d = x[pr];
        if !(d.to_f64().abs() > 0.0 && d.to_f64().abs() > floor) {
            return Err(SolveError::Singular { index: c });
        }
        self.u_diag[j] = d;
        for (&r, l) in cand.iter().zip(&mut self.l_val[range]) {
            *l = if r == pr { T::from(1.0) } else { x[r] / d };
        }
        // Clear every row this column touched: its own entries and everything
        // its updates reached are its candidates or rows already pivoted (the
        // pivots of its updates).
        for p in self.u_ptr[j]..self.u_ptr[j + 1] {
            x[self.pivot_row[self.u_step[p]]] = T::default();
        }
        for &r in cand {
            x[r] = T::default();
        }
        Ok(true)
    }

    /// [`SparseLu::refactor`] where only the columns of `a` in `changed` differ
    /// from the last time: a column of the factors that depends on none of them
    /// stays as it is. `changed` is used up.
    fn refactor_columns(&mut self, a: &Csc<T>, changed: &mut [bool]) -> Result<bool, SolveError> {
        // From here on `changed` is by unknown whose column of the factors has
        // changed.
        let mut x = vec![T::default(); self.n];
        for j in 0..self.n {
            let c = self.col_perm[j];
            let earlier = &self.u_step[self.u_ptr[j]..self.u_ptr[j + 1]];
            if !changed[c] && !earlier.iter().any(|&k| changed[self.col_perm[k]]) {
                continue;
            }
            changed[c] = true;
            if !self.refactor_column(a, j, &mut x)? {
                return Ok(false);
            }
        }
        if self.sweeps.is_none() {
            self.sweeps = self.sweeps();
        }
        Ok(true)
    }

    /// The solves in the order of [`Sweep`], if the factors are sparse enough
    /// to gain from it.
    fn sweeps(&self) -> Option<Box<[Sweep; 4]>> {
        let n = self.n;
        let (l, u) = self.nnz();
        if l + u > SWEPT_FILL * n {
            return None;
        }
        // Each entry of `L` but the pivots, and of `U` but the diagonal, as
        // (row, column, index), by column.
        let lower = (0..n).flat_map(|k| {
            let column = self.cand_ptr[k]..self.cand_ptr[k + 1];
            let row = move |q: usize| (self.cand_step[q], k, q);
            column.map(row).filter(|&(s, k, _)| s != k)
        });
        let upper =
            |j: usize| (self.u_ptr[j]..self.u_ptr[j + 1]).map(move |p| (self.u_step[p], j, p));
        let transposed = |(r, c, at)| (c, r, at);
        Some(Box::new([
            Sweep::new(n, false, lower.clone()),
            Sweep::new(n, true, (0..n).rev().flat_map(upper)),
            Sweep::new(n, false, (0..n).flat_map(upper).map(transposed)),
            Sweep::new(n, true, lower.map(transposed)),
        ]))
    }

    /// The values `y` of each step, as those of the unknown (or equation) that
    /// `at` says the step is for.
    fn unpermute(&self, at: &[usize], y: &[T]) -> Vec<f64> {
        let mut x = vec![0.0; self.n];
        for (&k, y) in at.iter().zip(y) {
            x[k] = y.to_f64();
        }
        x
    }

    /// The number of entries in `L` (with its unit diagonal) and `U`.
    fn nnz(&self) -> (usize, usize) {
        (self.cand.len(), self.u_step.len() + self.n)
    }
}

impl<T: Scalar> Factorization for SparseLu<T> {
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        // y = P b, then L y' = y (L's column k updates the rows below).
        let mut y: Vec<T> = self.pivot_row.iter().map(|&r| b[r].into()).collect();
        if let Some([lower, upper, _, _]) = self.sweeps.as_deref() {
            lower.subtract(&self.l_val, &mut y);
            let y = upper.divide(&self.u_val, &y, &self.u_diag);
            return self.unpermute(&self.col_perm, &y);
        }
        for k in 0..n {
            let yk = y[k];
            let l = self.cand_ptr[k]..self.cand_ptr[k + 1];
            for (&s, &v) in self.cand_step[l.clone()].iter().zip(&self.l_val[l]) {
                y[s] -= v * yk;
            }
            // (The pivot is one of the candidates.)
            y[k] = yk;
        }
        // U z = y', by columns from the last; then x = Q z.
        for j in (0..n).rev() {
            let zj = y[j] / self.u_diag[j];
            y[j] = zj;
            let u = self.u_ptr[j]..self.u_ptr[j + 1];
            for (&s, &v) in self.u_step[u.clone()].iter().zip(&self.u_val[u]) {
                y[s] -= v * zj;
            }
        }
        self.unpermute(&self.col_perm, &y)
    }

    fn solve_transpose(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        // A^T = Q^-T U^T L^T P^-T: w = Q^T b, U^T w' = w, L^T v = w',
        // x = P^T v.
        let mut w: Vec<T> = self.col_perm.iter().map(|&c| b[c].into()).collect();
        if let Some([_, _, upper, lower]) = self.sweeps.as_deref() {
            let mut w = upper.divide(&self.u_val, &w, &self.u_diag);
            lower.subtract(&self.l_val, &mut w);
            return self.unpermute(&self.pivot_row, &w);
        }
        for j in 0..n {
            let mut s = w[j];
            let u = self.u_ptr[j]..self.u_ptr[j + 1];
            for (&k, &v) in self.u_step[u.clone()].iter().zip(&self.u_val[u]) {
                s -= v * w[k];
            }
            w[j] = s / self.u_diag[j];
        }
        for k in (0..n).rev() {
            let mut s = w[k];
            let l = self.cand_ptr[k]..self.cand_ptr[k + 1];
            for (&t, &v) in self.cand_step[l.clone()].iter().zip(&self.l_val[l]) {
                if t != k {
                    s -= v * w[t];
                }
            }
            w[k] = s;
        }
        self.unpermute(&self.pivot_row, &w)
    }
}

/// Which factorization [`solve_with_solver`] uses. Every check on the
/// answer is the same for all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearSolver {
    /// The sparse LU described in the module documentation, which works
    /// entry by entry. The fastest on most circuits, whose factors stay
    /// about as sparse as the matrix.
    #[default]
    Sparse,
    /// faer's block (supernodal) LU: several times faster on large meshes
    /// and supply grids, slower on most other circuits, and very slow with a
    /// lot of memory when thousands of devices share a node that no ideal
    /// source holds (a supply behind a resistance).
    ///
    /// It never has the last word on refusing a system: one it can't answer
    /// within every check is solved by [`LinearSolver::Sparse`] instead,
    /// whose answer or error is the result. So both refuse a circuit with
    /// the same error, naming the same unknown.
    Block,
    /// The sparse LU in double-double: many times slower, for a matrix too
    /// ill-conditioned for `f64`. The other two turn to it by themselves for
    /// a system they would refuse; if it can't answer either, the error is
    /// theirs.
    Extended,
}

/// The factorization kept for the next system.
enum Factors {
    Sparse(Box<SparseLu>),
    Block(Box<BlockLu>),
    Extended(Box<SparseLu<Double>>),
}

impl Factorization for Factors {
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        match self {
            Factors::Sparse(lu) => lu.solve(b),
            Factors::Block(lu) => lu.solve(b),
            Factors::Extended(lu) => lu.solve(b),
        }
    }
    fn solve_transpose(&self, b: &[f64]) -> Vec<f64> {
        match self {
            Factors::Sparse(lu) => lu.solve_transpose(b),
            Factors::Block(lu) => lu.solve_transpose(b),
            Factors::Extended(lu) => lu.solve_transpose(b),
        }
    }
    fn extended(&self) -> bool {
        matches!(self, Factors::Extended(_))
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

/// Estimate `||B||_1` for an operator on `n`-vectors given as `B v` and `B^T v`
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

/// The larger of `most` and `v`: `most` if `v` is NaN. (`f64::max` would be
/// too if `most` were, which takes longer.)
#[inline]
fn larger(most: f64, v: f64) -> f64 {
    if v > most {
        v
    } else {
        most
    }
}

/// The power of two nearest `1 / m` (so scaling by it is exact),
/// clamped so the scale itself stays finite and normal for extreme `m`.
fn pow2_recip(m: f64) -> f64 {
    // Nearly always the exponent and the leading digits decide, without a
    // logarithm. The rest, next to the square root of two or out of range,
    // is left to it.
    const FRACTION: u64 = (1 << 52) - 1;
    let exponent = (m.to_bits() >> 52) as i64 - 1023;
    let digits = f64::from_bits(m.to_bits() & FRACTION | 1.0_f64.to_bits());
    let above = digits - std::f64::consts::SQRT_2;
    if (-1000..1000).contains(&exponent) && above.abs() > 1e-9 {
        let e = exponent + i64::from(above > 0.0);
        return f64::from_bits(((1023 - e) as u64) << 52);
    }
    let e = m.log2().round().clamp(-1000.0, 1000.0);
    (2.0_f64).powi(-(e as i32))
}

/// Solve `A x = b`, or say why the answer can't be trusted. See the module
/// documentation for the checks.
///
/// The matrix structure, column ordering and factorization of the last
/// system solved on this thread are kept, and reused when the next system
/// was stamped with exactly the same structure (checked term by term), as
/// Newton iterations and transient time steps are: the factorization is
/// replayed on the new values, and done afresh if the pivoting rule picks
/// a different row anywhere. The result is the same, bit for bit, as
/// assembling, ordering and factoring from scratch: only work that depends
/// on the structure and pivot sequence alone is skipped. Every check above
/// still runs on every call.
pub fn solve(sys: &System) -> Result<Solution, SolveError> {
    solve_with_solver(sys, LinearSolver::Sparse)
}

/// [`solve`] with a choice of factorization.
///
/// With [`LinearSolver::Block`], once a system had to be given to the sparse
/// solver, so are the ones after it that have the same structure. An answer
/// can then differ in its last digits from solving that system alone, within
/// the same error bound.
pub fn solve_with_solver(sys: &System, solver: LinearSolver) -> Result<Solution, SolveError> {
    solve_cached(sys, Checks::All, solver)
}

/// [`solve`] without its last two checks, the condition estimate and the
/// error bound, for a Newton iterate that is only a step towards an
/// answer: the iteration's own convergence test decides whether it is one.
/// Everything else is the same: equilibration, the singular-pivot and
/// non-finite checks, and iterative refinement, so the answer is exactly
/// (bit for bit) the one [`solve`] gives for the same system when [`solve`]
/// accepts it.
///
/// What this returns is not checked well enough to report. A caller that
/// accepts an iterate as its result must solve that iterate's system with
/// [`solve`] and use that answer, or its refusal. (The repeat costs little:
/// it replays the factorization kept from this call.)
pub fn solve_unverified(sys: &System) -> Result<Vec<f64>, SolveError> {
    solve_unverified_with_solver(sys, LinearSolver::Sparse)
}

/// [`solve_unverified`] with a choice of factorization: the counterpart of
/// [`solve_with_solver`].
pub fn solve_unverified_with_solver(
    sys: &System,
    solver: LinearSolver,
) -> Result<Vec<f64>, SolveError> {
    solve_cached(sys, Checks::Refined, solver).map(|s| s.x)
}

/// How much of [`solve`]'s checking to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Checks {
    /// Every check.
    All,
    /// All but the condition estimate and the error bound (see
    /// [`solve_unverified`]).
    Refined,
}

/// [`solve_with_solver`], with the factorization cache, doing `checks`.
fn solve_cached(
    sys: &System,
    checks: Checks,
    solver: LinearSolver,
) -> Result<Solution, SolveError> {
    if sys.n == 0 {
        return Err(SolveError::Empty);
    }
    let _t = timing::enter(Phase::Assemble);
    let last = LAST
        .with(|last| last.borrow_mut().take())
        .and_then(|mut c| match c.pattern.fit(sys) {
            Fit::Same => Some(c),
            // The draft's values are of the terms in their old order.
            Fit::Restamped => Some(Cache { draft: None, ..c }),
            Fit::Different => None,
        });
    let (pattern, last_lu, draft) = match last {
        Some(c) if c.solver == solver => (c.pattern, c.lu, c.draft),
        Some(c) => (c.pattern, None, None),
        None => (Pattern::of(sys), None, None),
    };
    // A structure the block solver gave up on stays with the sparse one.
    let block = solver == LinearSolver::Block
        && !matches!(last_lu, Some(Factors::Sparse(_) | Factors::Extended(_)));
    let first = match solver {
        LinearSolver::Block if !block => LinearSolver::Sparse,
        _ => solver,
    };
    let mut solved = solve_once(sys, checks, &pattern, last_lu, draft, first);
    if block && solved.result.is_err() {
        solved = solve_once(sys, checks, &pattern, None, None, LinearSolver::Sparse);
    }
    if solver != LinearSolver::Extended
        && matches!(
            solved.result,
            Err(SolveError::Singular { .. }
                | SolveError::IllConditioned { .. }
                | SolveError::Inaccurate { .. })
        )
    {
        let mut inaccurate = matches!(solved.result, Err(SolveError::Inaccurate { .. }));
        for (solver, scaling) in [
            (LinearSolver::Extended, Scaling::Once),
            (LinearSolver::Sparse, Scaling::Balanced),
            (LinearSolver::Extended, Scaling::Balanced),
        ] {
            // An answer that depends on the rounding of the values does so in any
            // units, so scaling is no cure for that.
            if inaccurate && scaling == Scaling::Balanced {
                break;
            }
            let again = solve_scaling(sys, checks, &pattern, None, None, solver, scaling);
            if again.result.is_ok() {
                solved = again;
                break;
            }
            inaccurate |= matches!(again.result, Err(SolveError::Inaccurate { .. }));
        }
    }
    LAST.with(|last| {
        *last.borrow_mut() = Some(Cache {
            solver,
            pattern,
            lu: solved.lu,
            draft: solved.draft,
        })
    });
    solved.result
}

/// What [`solve_once`] leaves: the result, and what to keep for the next
/// system (see [`Cache`]).
struct Solved {
    result: Result<Solution, SolveError>,
    lu: Option<Factors>,
    draft: Option<Draft>,
}

/// Solve `sys`, which has structure `pattern`, with one solver. `last_lu`,
/// a factorization by that solver, and `draft` are what the last system
/// with this structure left, if anything.
fn solve_once(
    sys: &System,
    checks: Checks,
    pattern: &Pattern,
    last_lu: Option<Factors>,
    draft: Option<Draft>,
    solver: LinearSolver,
) -> Solved {
    let scaling = Scaling::Once;
    solve_scaling(sys, checks, pattern, last_lu, draft, solver, scaling)
}

/// How to scale the equations and the unknowns before factoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scaling {
    /// By the largest entry of each row, and then of each column.
    Once,
    /// By [`balance`] first.
    Balanced,
}

/// [`solve_once`] with a choice of scaling.
fn solve_scaling(
    sys: &System,
    checks: Checks,
    pattern: &Pattern,
    last_lu: Option<Factors>,
    draft: Option<Draft>,
    solver: LinearSolver,
    scaling: Scaling,
) -> Solved {
    // The full solve of the system just solved unverified: finish checking
    // that answer, which is exactly what solving afresh would refine.
    if checks == Checks::All {
        if let (Some(d), Some(lu)) = (&draft, &last_lu) {
            if d.answers(sys) {
                let d = draft.expect("matched above");
                let result = verify(sys, d.refined, lu);
                return Solved {
                    result: result.map(|(solution, _)| solution),
                    lu: last_lu,
                    draft: None,
                };
            }
        }
    }
    timing::count(Counter::Systems, 1);
    if solver == LinearSolver::Extended {
        timing::count(Counter::Extended, 1);
    }
    let mut lu = None;
    let refined = refine(
        sys,
        pattern.assemble(sys),
        scaling,
        |a: &Csc, rs: &[f64], cs: &[f64]| match solver {
            LinearSolver::Extended => factor_extended(sys, a, (rs, cs), pattern, last_lu),
            _ => factor(a, pattern, last_lu, solver),
        },
        &mut lu,
    );
    let (result, draft) = match (refined, checks) {
        (Err(e), _) => (Err(e), None),
        (Ok(r), Checks::All) => (
            verify(sys, r, lu.as_ref().expect("refining factored")).map(|(s, _)| s),
            None,
        ),
        (Ok(mut r), Checks::Refined) => {
            let lu = lu.as_ref().expect("refining factored");
            if r.x.iter().any(|v| !v.is_finite()) || !r.settled(sys, lu) {
                (
                    Err(SolveError::Inaccurate {
                        error_bound: f64::INFINITY,
                    }),
                    None,
                )
            } else {
                let solution = Solution {
                    x: r.x.clone(),
                    condition: f64::NAN,
                    error_bound: f64::NAN,
                };
                let draft = Draft {
                    vals: sys.vals.clone(),
                    rhs_terms: sys.rhs_terms.clone(),
                    refined: r,
                };
                (Ok(solution), Some(draft))
            }
        }
    };
    Solved { result, lu, draft }
}

/// Time a factorization that chooses its pivots.
fn factoring() -> timing::InPhase {
    timing::count(Counter::Factorizations, 1);
    timing::enter(Phase::Factor)
}

/// Time a factorization with the last one's pivots.
fn refactoring() -> timing::InPhase {
    timing::count(Counter::Refactorizations, 1);
    timing::enter(Phase::Refactor)
}

/// Factor `a`, which has structure `pattern`, with `solver`, reusing what it
/// can of `last_lu`, that solver's factorization of a matrix with the same
/// structure.
fn factor(
    a: &Csc,
    pattern: &Pattern,
    last_lu: Option<Factors>,
    solver: LinearSolver,
) -> Result<Factors, SolveError> {
    if solver == LinearSolver::Block {
        let lu = match last_lu {
            Some(Factors::Block(mut lu)) => {
                let _t = refactoring();
                lu.refactor(a).map(|()| lu)
            }
            _ => {
                let _t = factoring();
                BlockLu::factor(a).map(Box::new)
            }
        };
        // This error is never reported: `solve_cached` goes on to the
        // sparse solver.
        return lu
            .map(Factors::Block)
            .map_err(|block::Declined| SolveError::Inaccurate {
                error_bound: f64::INFINITY,
            });
    }
    if let Some(Factors::Sparse(mut lu)) = last_lu {
        let _t = refactoring();
        if lu.refactor(a)? {
            return Ok(Factors::Sparse(lu));
        }
    }
    let order = pattern.order(a);
    let _t = factoring();
    SparseLu::factor(a, order).map(|lu| Factors::Sparse(Box::new(lu)))
}

/// The factorization of `sys` in double-double, assembled from its terms and
/// equilibrated by `scales` (rows, columns) like `a`, its matrix in `f64`.
fn factor_extended(
    sys: &System,
    a: &Csc,
    scales: (&[f64], &[f64]),
    pattern: &Pattern,
    last_lu: Option<Factors>,
) -> Result<Factors, SolveError> {
    let mut exact: Csc<Double> = pattern.assemble(sys);
    for (c, &cs) in scales.1.iter().enumerate() {
        for k in exact.col_ptr[c]..exact.col_ptr[c + 1] {
            let rs = scales.0[exact.row_idx[k]];
            exact.val[k] = exact.val[k].scale(rs).scale(cs);
        }
    }
    if let Some(Factors::Extended(mut lu)) = last_lu {
        let _t = refactoring();
        if lu.refactor(&exact)? {
            return Ok(Factors::Extended(lu));
        }
    }
    let order = pattern.order(a);
    let _t = factoring();
    let lu = SparseLu::factor(&exact, order)?;
    Ok(Factors::Extended(Box::new(lu)))
}

/// A checked answer with its column scales (see [`solve_with`]), or why
/// there is none.
#[cfg(test)]
type Checked = Result<(Solution, Vec<f64>), SolveError>;

/// The checks of [`solve`] around a given factorization of the
/// equilibrated matrix. `a` is the assembled matrix of `sys`. Also returns
/// the column scales, which turn the answer into the equilibrated units the
/// error bound is relative to, and the factorization, if there was one.
/// ([`solve`] does the same with its cache; the tests use this with other
/// factorizations.)
#[cfg(test)]
fn solve_with<F: Factorization>(
    sys: &System,
    a: Csc,
    factor: impl FnOnce(&Csc) -> Result<F, SolveError>,
) -> (Checked, Option<F>) {
    let mut lu = None;
    let result = refine(
        sys,
        a,
        Scaling::Once,
        |a: &Csc, _: &[f64], _: &[f64]| factor(a),
        &mut lu,
    )
    .and_then(|r| verify(sys, r, lu.as_ref().expect("refining factored")));
    (result, lu)
}

/// The equilibrated matrix, its scales, and the refined answer: what
/// [`refine`] leaves for [`verify`].
struct Refined {
    scaled: Csc,
    rs: Vec<f64>,
    cs: Vec<f64>,
    x: Vec<f64>,
    /// The last refinement correction, if `x` hasn't changed since.
    correction: Option<Vec<f64>>,
}

impl Refined {
    /// Whether refinement got to within [`MAX_RELATIVE_ERROR`], judging by
    /// one more correction. Without that the matrix is too ill-conditioned
    /// for the factorization: a pivot that is mostly rounding error passed as
    /// one. (The block solver can't even see one that is nothing else, as
    /// [`SparseLu`] does.)
    fn settled<F: Factorization>(&mut self, sys: &System, lu: &F) -> bool {
        let _t = timing::enter(Phase::Check);
        // Refinement can stop at its step limit with `x` still changing in
        // the last digits. The correction is kept for `verify`.
        let correction = self
            .correction
            .get_or_insert_with(|| solve_scaled(lu, &self.rs, &self.cs, &sys.residual(&self.x)));
        let max = |v: &[f64]| {
            v.iter()
                .zip(&self.cs)
                .fold(0.0_f64, |m, (v, c)| m.max((v / c).abs()))
        };
        // (`f64::max` passes over NaN.)
        correction.iter().all(|d| d.is_finite())
            && max(correction) <= MAX_RELATIVE_ERROR * max(&self.x)
    }
}

/// `x` scaled into the equilibrated system, solved with `lu`, and scaled
/// back.
fn solve_scaled<F: Factorization>(lu: &F, rs: &[f64], cs: &[f64], rhs: &[f64]) -> Vec<f64> {
    let rb: Vec<f64> = rhs.iter().zip(rs).map(|(v, s)| v * s).collect();
    lu.solve(&rb).iter().zip(cs).map(|(y, s)| y * s).collect()
}

/// Scale the rows and columns of `a` by powers of two until the largest and the
/// smallest entry of each are about as far from 1, and set `rowmax` to the
/// largest of each row. Returns the scales of the rows and of the columns.
fn balance(a: &mut Csc, rowmax: &mut [f64]) -> (Vec<f64>, Vec<f64>) {
    const MOST_SWEEPS: usize = 200;
    /// So that a scaled value stays finite, and its scale too after the last
    /// equilibration.
    const LARGEST: f64 = 450.0;
    let n = rowmax.len();
    let logs: Vec<f64> = a.val.iter().map(|v| v.abs().log2()).collect();
    let mut scales = [vec![0.0_f64; n], vec![0.0_f64; n]];
    for _ in 0..MOST_SWEEPS {
        let mut change = 0.0_f64;
        for side in 0..2 {
            let mut ends = vec![(f64::INFINITY, f64::NEG_INFINITY); n];
            for c in 0..n {
                for k in a.col_ptr[c]..a.col_ptr[c + 1] {
                    if logs[k].is_finite() {
                        let at = [a.row_idx[k], c];
                        let v = logs[k] + scales[1 - side][at[1 - side]];
                        let (low, high) = &mut ends[at[side]];
                        (*low, *high) = (low.min(v), high.max(v));
                    }
                }
            }
            for (s, (low, high)) in scales[side].iter_mut().zip(ends) {
                let new = (-(low + high) / 2.0).clamp(-LARGEST, LARGEST);
                if low.is_finite() {
                    change = change.max((new - *s).abs());
                    *s = new;
                }
            }
        }
        if change < 0.5 {
            break;
        }
    }
    let power = |s: &f64| 2.0_f64.powi(s.round() as i32);
    let [rows, columns] = scales.map(|s| s.iter().map(power).collect::<Vec<f64>>());
    rowmax.fill(0.0);
    for (c, scale) in columns.iter().enumerate() {
        for k in a.col_ptr[c]..a.col_ptr[c + 1] {
            let r = a.row_idx[k];
            a.val[k] = a.val[k] * rows[r] * scale;
            rowmax[r] = larger(rowmax[r], a.val[k].abs());
        }
    }
    (rows, columns)
}

/// The first part of [`solve`]'s checks: the non-finite and singular
/// checks, equilibration, factoring (`factor` gets the equilibrated matrix
/// and its row and column scales; the factorization is left in `keep`) and iterative refinement.
fn refine<F: Factorization>(
    sys: &System,
    a: Csc,
    scaling: Scaling,
    factor: impl FnOnce(&Csc, &[f64], &[f64]) -> Result<F, SolveError>,
    keep: &mut Option<F>,
) -> Result<Refined, SolveError> {
    let n = sys.n;
    let b = sys.rhs.as_slice();
    if n == 0 {
        return Err(SolveError::Empty);
    }

    // Equilibrate: rows first, then columns, by powers of two.
    let mut scaled = a;
    let mut rowmax = vec![0.0_f64; n];
    for (&r, v) in scaled.row_idx.iter().zip(&scaled.val) {
        rowmax[r] = larger(rowmax[r], v.abs());
    }
    // An infinite entry shows in its row's largest, but `max` passes over NaN.
    let all_finite = |v: &[f64]| v.iter().map(|v| v * 0.0).sum::<f64>() == 0.0;
    if !all_finite(b) || !all_finite(&scaled.val) {
        let mut finite: Vec<bool> = b.iter().map(|v| v.is_finite()).collect();
        for (&r, v) in scaled.row_idx.iter().zip(&scaled.val) {
            finite[r] &= v.is_finite();
        }
        if let Some(row) = finite.iter().position(|f| !f) {
            return Err(SolveError::NonFinite { row });
        }
    }
    if let Some(index) = rowmax.iter().position(|&m| m == 0.0) {
        return Err(SolveError::Singular { index });
    }
    let before = (scaling == Scaling::Balanced).then(|| balance(&mut scaled, &mut rowmax));
    let mut rs: Vec<f64> = rowmax.into_iter().map(pow2_recip).collect();
    let mut cs = vec![0.0; n];
    for (c, s) in cs.iter_mut().enumerate() {
        let range = scaled.col_ptr[c]..scaled.col_ptr[c + 1];
        let column = &mut scaled.val[range.clone()];
        let mut m = 0.0_f64;
        for (v, &r) in column.iter_mut().zip(&scaled.row_idx[range]) {
            *v *= rs[r];
            m = larger(m, v.abs());
        }
        if m == 0.0 {
            return Err(SolveError::Singular { index: c });
        }
        *s = pow2_recip(m);
        for v in column {
            *v *= *s;
        }
    }

    if let Some((rows, columns)) = before {
        for (s, b) in rs.iter_mut().zip(rows).chain(cs.iter_mut().zip(columns)) {
            *s *= b;
        }
    }

    timing::size(Size::Equations, n);
    timing::size(Size::MatrixEntries, scaled.val.len());

    let lu: &F = keep.insert(factor(&scaled, &rs, &cs)?);
    let _t = timing::enter(Phase::Solve);
    let solve_scaled = |rhs: &[f64]| solve_scaled(lu, &rs, &cs, rhs);
    let mut x = solve_scaled(b);
    // Iterative refinement with the residual computed in double-double
    // from the stamped terms. Each step corrects x by the error the
    // last solve left, so x converges to within about an ulp of the exact
    // solution in each component; unknowns that are equal in exact
    // arithmetic (two nodes joined by a resistor carrying no current) come
    // out bitwise equal instead of an ulp apart.
    let mut last_step = f64::INFINITY;
    // The last correction computed, if `x` hasn't changed since: it is then
    // exactly the correction the error estimate below needs.
    let mut correction = None;
    for _ in 0..MAX_REFINEMENT_STEPS {
        timing::count(Counter::Refinements, 1);
        let dx = solve_scaled(&sys.residual(&x));
        let step = dx.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if !step.is_finite() || step >= last_step {
            correction = Some(dx);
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
            correction = Some(dx);
            break;
        }
    }

    Ok(Refined {
        scaled,
        rs,
        cs,
        x,
        correction,
    })
}

/// The rest of [`solve`]'s checks on a refined answer: the condition
/// estimate and the error bound. `lu` is the factorization it was refined
/// with.
fn verify<F: Factorization>(
    sys: &System,
    r: Refined,
    lu: &F,
) -> Result<(Solution, Vec<f64>), SolveError> {
    let _t = timing::enter(Phase::Check);
    timing::count(Counter::Checks, 1);
    let Refined {
        scaled,
        rs,
        cs,
        x,
        correction,
    } = r;
    let n = sys.n;
    let solve_scaled = |rhs: &[f64]| solve_scaled(lu, &rs, &cs, rhs);

    let condition = scaled.norm1() * inverse_norm1_estimate(n, lu);
    let max_condition = if lu.extended() {
        MAX_CONDITION_EXTENDED
    } else {
        MAX_CONDITION
    };
    if condition.is_nan() || condition > max_condition {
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
    // - value sensitivity: the effect of rounding every device value, each
    //   device's stamps moving together. With a column of S for each (its
    //   change of the scaled equations), that is || |As^-1 S| 1 ||_inf =
    //   ||S^T As^-T||_1, estimated like the condition number.
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SolveError::Inaccurate {
            error_bound: f64::INFINITY,
        });
    }
    let correction = correction.unwrap_or_else(|| solve_scaled(&sys.residual(&x)));
    let solver_error = 2.0
        * correction
            .iter()
            .zip(&cs)
            .fold(0.0_f64, |m, (d, c)| m.max((d / c).abs()));
    let mut changes = sys.value_sensitivity(&x);
    for s in &mut changes {
        s.size *= VALUE_ROUNDING * f64::EPSILON;
    }
    if lu.extended() {
        // At such condition numbers the rounding of the residual itself, in
        // double-double, can matter too.
        for (s, scale) in changes.iter_mut().zip(sys.residual_scale(&x)) {
            s.size += RESIDUAL_ROUNDING * scale;
        }
    }
    let value_error = norm1_estimate(
        n,
        |z: &[f64]| {
            let w = lu.solve_transpose(z);
            let at = |r: usize| rs[r] * w[r];
            changes
                .iter()
                .map(|s| s.size * (at(s.row) - s.to.map_or(0.0, at)))
                .collect()
        },
        |z: &[f64]| {
            let mut b = vec![0.0; n];
            for (s, z) in changes.iter().zip(z) {
                b[s.row] += rs[s.row] * s.size * z;
                if let Some(to) = s.to {
                    b[to] -= rs[to] * s.size * z;
                }
            }
            lu.solve(&b)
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
    fn power_of_two_scales_are_the_nearest_in_logarithm() {
        let by_logarithm = |m: f64| 2.0_f64.powi(-(m.log2().round().clamp(-1e3, 1e3) as i32));
        let root = std::f64::consts::SQRT_2;
        for exponent in (-1074..1024)
            .step_by(7)
            .chain([-1023, -1022, -1000, 999, 1000])
        {
            let p = 2.0_f64.powi(exponent);
            for d in [
                1.0,
                1.0 + 1e-15,
                1.4,
                root - 1e-8,
                root,
                root + 1e-8,
                1.5,
                1.999,
            ] {
                let m = p * d;
                assert_eq!(pow2_recip(m), by_logarithm(m), "{m:e}");
            }
        }
    }

    #[test]
    fn a_restarted_system_is_a_new_one() {
        let mut s = System::new(2);
        s.conductance(Some(0), Some(1), 1.0);
        s.current(Some(0), Some(1), 2.0);
        s.restart(3);
        assert_eq!(s, System::new(3));
        s.conductance(Some(2), None, 4.0);
        s.add_rhs(Some(2), 1.0);
        assert_eq!((s.matrix().get(2, 2), s.rhs()), (4.0, &[0.0, 0.0, 1.0][..]));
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
    fn derivatives_of_high_order_are_solved() {
        // 1 / (1 + s / w)^n as its chain of derivatives x, s x, s^2 x, ...
        for (s, w, n) in [
            (1e3, 1e6, 10),
            (1e9, 1e6, 10),
            (1e12, 1e9, 12),
            (1e-3, 1e6, 12),
        ] {
            let mut sys = System::new(n);
            for k in 0..n - 1 {
                sys.add(Some(k), Some(k), s);
                sys.add(Some(k), Some(k + 1), -1.0);
            }
            let mut coefficient = 1.0;
            for k in 0..=n {
                let (at, scale) = if k == n { (n - 1, s) } else { (k, 1.0) };
                sys.add(Some(n - 1), Some(at), coefficient * scale);
                coefficient *= (n - k) as f64 / (k + 1) as f64 / w;
            }
            sys.add_rhs(Some(n - 1), 1.0);
            let x = solve(&sys).unwrap().x[0];
            let want = (1.0 + s / w).powi(-(n as i32));
            assert!((x / want - 1.0).abs() < 1e-9, "s = {s}: {x} not {want}");
        }
    }

    #[test]
    fn a_floating_part_is_singular_however_it_is_scaled() {
        for g in [1e-30, 1e-12, 1e12] {
            let mut sys = System::new(3);
            sys.conductance(Some(0), None, 1.0);
            sys.conductance(Some(1), Some(2), g);
            sys.add_rhs(Some(0), 1.0);
            assert!(matches!(solve(&sys), Err(SolveError::Singular { .. })));
        }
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
    use faer::sparse::linalg::SupernodalThreshold;
    use proptest::prelude::*;

    /// [`solve`] with the dense LU in place of the sparse one; every other
    /// step is shared.
    fn solve_with_dense_lu(sys: &System) -> Result<(Solution, Vec<f64>), SolveError> {
        solve_with(sys, sys.assemble(), |a: &Csc| Lu::factor(&a.to_dense())).0
    }

    /// The sparse path of [`solve`], from scratch: no pattern is reused.
    fn solve_with_sparse_lu(sys: &System) -> Result<(Solution, Vec<f64>), SolveError> {
        if sys.n == 0 {
            return Err(SolveError::Empty);
        }
        let a = sys.assemble();
        let order = Ordering::of(&a);
        solve_with(sys, a, |a: &Csc| SparseLu::factor(a, &order)).0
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

    /// What [`solve`] gives for `sys` with nothing kept from another one: the
    /// answer in `f64`, or by the other ways if that is refused, or the first
    /// error.
    fn fresh(sys: &System) -> Result<Solution, SolveError> {
        solve_with_sparse_lu(sys).map(|(s, _)| s).or_else(|e| {
            LAST.with(|last| last.borrow_mut().take());
            solve(sys).map_err(|_| e)
        })
    }

    /// Near a refusal threshold the two factorizations, whose estimates
    /// differ by rounding, may fall on different sides. Anywhere else they
    /// must agree on whether to answer.
    fn near_threshold(s: &Solution) -> bool {
        s.condition > MAX_CONDITION * 1e-3 || s.error_bound > MAX_RELATIVE_ERROR * 1e-3
    }

    /// Both ways faer can work: as it chooses, which on matrices as small
    /// as these is mostly column by column, and always in blocks.
    const THRESHOLDS: [SupernodalThreshold; 2] = [
        SupernodalThreshold::AUTO,
        SupernodalThreshold::FORCE_SUPERNODAL,
    ];

    /// [`solve`] with the block solver, from scratch and with no fallback
    /// to the sparse one.
    fn solve_with_block_lu(sys: &System, threshold: SupernodalThreshold) -> Checked {
        solve_with(sys, sys.assemble(), |a: &Csc| {
            BlockLu::factor_above(a, threshold).map_err(|_| SolveError::Inaccurate {
                error_bound: f64::INFINITY,
            })
        })
        .0
    }

    /// Whether the last solve on this thread left a block factorization.
    fn last_was_block() -> bool {
        LAST.with(|last| {
            matches!(
                last.borrow().as_ref().and_then(|c| c.lu.as_ref()),
                Some(Factors::Block(_))
            )
        })
    }

    /// Compare the sparse and dense results for one system.
    fn compare(sys: &System) -> Result<(), TestCaseError> {
        compare_with_dense(sys, solve_with_sparse_lu(sys))
    }

    /// Compare a result for one system with the dense one.
    fn compare_with_dense(sys: &System, sparse: Checked) -> Result<(), TestCaseError> {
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

        /// The block solver alone: it answers what the dense LU answers,
        /// within both error bounds, and nothing else.
        #[test]
        fn block_matches_dense_on_random_systems((n, stamps) in system()) {
            let sys = build(n, &stamps);
            for threshold in THRESHOLDS {
                compare_with_dense(&sys, solve_with_block_lu(&sys, threshold))?;
            }
        }

        #[test]
        fn block_matches_dense_on_grounded_networks((n, stamps) in grounded_network()) {
            let sys = build(n, &stamps);
            for threshold in THRESHOLDS {
                compare_with_dense(&sys, solve_with_block_lu(&sys, threshold))?;
            }
        }

        /// Asking for the block solver never changes an error: a system it
        /// can't answer gets the sparse solver's result, bit for bit.
        #[test]
        fn block_errors_are_the_sparse_solvers((n, stamps) in system()) {
            let sys = build(n, &stamps);
            LAST.with(|last| last.borrow_mut().take());
            let block = solve_with_solver(&sys, LinearSolver::Block);
            let used_block = last_was_block();
            let sparse = fresh(&sys);
            if !used_block {
                prop_assert_eq!(exact(&block), exact(&sparse));
            } else if sparse.is_err() {
                prop_assert!(near_threshold(&block.unwrap()));
            }
        }

        /// The default solver's answers are the same, bit for bit, whether
        /// or not the block solver ran in between.
        #[test]
        fn the_default_ignores_block_solves(
            (n, stamps) in system(),
            k in magnitude(-6.0, 6.0, true),
        ) {
            let systems = [build(n, &stamps), build(n, &rescaled(&stamps, k))];
            for sys in &systems {
                let _ = solve_unverified_with_solver(&systems[0], LinearSolver::Block);
                prop_assert_eq!(exact(&solve(sys)), exact(&fresh(sys)));
            }
        }

        /// Assembly gives exactly the matrix that adding every stamp into a
        /// dense matrix, in order, gives.
        #[test]
        fn assembly_matches_dense_accumulation((n, stamps) in system()) {
            let sys = build(n, &stamps);
            let mut reference = Matrix::zeros(n);
            let mut probe = System::new(n);
            for st in &stamps {
                let before = probe.term_count();
                apply(&mut probe, st);
                for (r, c, v) in probe.terms(before..probe.term_count()) {
                    reference.add(r, c, v);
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

    /// Nodes 1 and 6 are joined only to each other, and node 6 also to
    /// itself, by a much larger conductance. That one must not hide that
    /// the pair is floating. (Found by the random systems above: each
    /// factorization answered, with its own voltage for the pair.)
    #[test]
    fn a_conductance_from_a_node_to_itself_does_not_ground_it() {
        let stamps = [
            Stamp::Conductance(None, Some(7), 1.0),
            Stamp::Branch(None, Some(8), 7, 1.0),
            Stamp::Conductance(Some(0), Some(3), 1.0),
            Stamp::Conductance(Some(1), Some(6), 3.3433071402455535e-6),
            Stamp::Conductance(Some(7), Some(4), 1.0),
            Stamp::Conductance(Some(9), Some(4), 1.0),
            Stamp::Conductance(None, Some(5), 1.0),
            Stamp::Conductance(Some(2), Some(0), 1.0),
            Stamp::Entry(2, 1, 0.23133352742132116),
            Stamp::Conductance(Some(6), Some(6), 1157.0882126378644),
            Stamp::Entry(7, 2, 1.0),
            Stamp::Entry(2, 8, 300.96354344933417),
            Stamp::Conductance(None, Some(2), 1.0),
        ];
        let sys = build(10, &stamps);
        let singular = |r: Result<(Solution, Vec<f64>), SolveError>| {
            assert!(matches!(r, Err(SolveError::Singular { .. })), "{r:?}");
        };
        singular(solve_with_sparse_lu(&sys));
        singular(solve_with_dense_lu(&sys));
        for threshold in THRESHOLDS {
            assert!(solve_with_block_lu(&sys, threshold).is_err());
        }
    }

    /// A diode's 1 mOhm series resistance (nodes 0 and 1) with only leakage
    /// of 1e-12 S on both sides, driven by 1 V: in `f64`, `1e3 + 1e-12` leaves
    /// too little of the leakage, or, 1000 times smaller, nothing at all.
    fn leaky_pair(leak: f64) -> System {
        let mut s = System::new(4);
        s.branch(Some(2), None, 3);
        s.add_rhs(Some(3), 1.0);
        s.conductance(Some(2), Some(0), leak);
        s.conductance(Some(0), Some(1), 1e3);
        s.conductance(Some(1), None, 3.0 * leak);
        s
    }

    #[test]
    fn a_pair_held_by_leakage_alone_is_solved_with_more_digits() {
        for leak in [1e-12, 1e-15, 1e-20] {
            let sys = leaky_pair(leak);
            assert!(solve_with_sparse_lu(&sys).is_err(), "{leak:e}");
            for solver in [
                LinearSolver::Sparse,
                LinearSolver::Block,
                LinearSolver::Extended,
            ] {
                let s = solve_with_solver(&sys, solver).unwrap();
                for (x, v) in s.x.iter().zip([0.25, 0.25, 1.0]) {
                    assert!((x - v).abs() < 1e-15, "{:?}", s.x);
                }
                assert!((s.x[3] / (-0.75 * leak) - 1.0).abs() < 1e-14, "{:?}", s.x);
            }
        }
    }

    /// More digits don't ground a pair that floats, nor settle an answer that
    /// the rounding of the values decides.
    #[test]
    fn more_digits_do_not_answer_what_the_values_leave_open() {
        assert!(matches!(
            solve_with_solver(&leaky_pair(0.0), LinearSolver::Extended),
            Err(SolveError::Singular { .. })
        ));
        // Two gains whose loop is 1 to within rounding: 0.1 * 10 and 3 / 3.
        for (a, b) in [(0.1, 10.0), (3.0, 1.0 / 3.0), (0.7, 1.0 / 0.7)] {
            let mut s = System::new(2);
            s.add(Some(0), Some(0), 1.0);
            s.add(Some(0), Some(1), -a);
            s.add(Some(1), Some(1), 1.0);
            s.add(Some(1), Some(0), -b);
            s.add_rhs(Some(0), 1.0);
            let r = solve_with_solver(&s, LinearSolver::Extended);
            assert!(r.is_err(), "{a} {b}: {r:?}");
        }
    }

    /// A capacitor's companion in a short step joins two nodes that little
    /// else holds: a large conductance, and a current nearly as large that
    /// flows back. Rounding moves that current at both ends together, which
    /// hardly matters; as a charge added to one end it would.
    #[test]
    fn a_current_rounds_the_same_at_both_ends() {
        let (g, v) = (1e7, 5.0);
        let mut s = System::new(2);
        s.conductance(Some(0), None, 1e-2);
        s.conductance(Some(0), Some(1), g);
        s.conductance(Some(1), None, 1e-6);
        s.current(Some(0), Some(1), g * v);
        let paired = solve(&s).unwrap();
        // The same equations, with nothing said about what belongs together.
        let mut t = System::new(2);
        for (r, terms) in s.group_terms() {
            let terms: Vec<_> = terms.map(|(c, v)| (Some(c), v)).collect();
            t.add_group(Some(r), &terms);
        }
        for &(r, v) in &s.rhs_terms {
            t.add_rhs(Some(r), v);
        }
        assert!(paired.error_bound < 1e-14, "{}", paired.error_bound);
        match solve(&t) {
            Ok(apart) => {
                assert_eq!(apart.x, paired.x);
                assert!(apart.error_bound > 1e-8, "{}", apart.error_bound);
            }
            Err(e) => assert!(matches!(e, SolveError::Inaccurate { .. }), "{e}"),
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

    /// `stamps` with every value multiplied by `k`: the same structure.
    fn rescaled(stamps: &[Stamp], k: f64) -> Vec<Stamp> {
        stamps
            .iter()
            .map(|s| match *s {
                Stamp::Conductance(a, b, g) => Stamp::Conductance(a, b, g * k),
                Stamp::Entry(r, c, v) => Stamp::Entry(r, c, v * k),
                Stamp::Branch(p, m, i, v) => Stamp::Branch(p, m, i, v * k),
                Stamp::Current(f, t, i) => Stamp::Current(f, t, i * k),
            })
            .collect()
    }

    fn bits(a: &Csc) -> (Vec<usize>, Vec<usize>, Vec<u64>) {
        let val = a.val.iter().map(|v| v.to_bits()).collect();
        (a.col_ptr.to_vec(), a.row_idx.to_vec(), val)
    }

    /// A result as text: `{:?}` prints every `f64` so that it reads back
    /// exactly (signed zeros included), so equal text is equal bits.
    fn exact(r: &Result<Solution, SolveError>) -> String {
        format!("{r:?}")
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(1000))]

        /// A pattern taken from one system assembles another with the same
        /// structure into exactly the matrix assembling from scratch gives.
        #[test]
        fn pattern_assembly_is_exact(
            (n, stamps) in system(),
            k in magnitude(-6.0, 6.0, true),
        ) {
            let first = build(n, &stamps);
            let second = build(n, &rescaled(&stamps, k));
            let pattern = Pattern::of(&first);
            prop_assert!(pattern.matches(&first));
            prop_assert!(pattern.matches(&second));
            prop_assert_eq!(bits(&pattern.assemble(&first)), bits(&first.assemble()));
            prop_assert_eq!(bits(&pattern.assemble(&second)), bits(&second.assemble()));
            prop_assert_eq!(
                pattern.order(&first.assemble()),
                &Ordering::of(&second.assemble())
            );
        }

        /// `solve`, reusing the last pattern whenever the structure allows,
        /// gives bit for bit the answer (or error) of solving from scratch,
        /// through changes of values and of structure.
        #[test]
        fn solve_reusing_patterns_is_exact(
            (n, stamps) in system(),
            k in magnitude(-6.0, 6.0, true),
            extra in (0usize..14, 0usize..14, magnitude(-3.0, 3.0, true)),
        ) {
            let (r, c, v) = extra;
            let mut more = stamps.clone();
            more.push(Stamp::Entry(r % n, c % n, v));
            let systems = [
                build(n, &stamps),
                build(n, &rescaled(&stamps, k)),
                build(n, &more),
                build(n, &stamps),
                build(n, &rescaled(&stamps, k)),
            ];
            for sys in &systems {
                let reused = solve(sys);
                prop_assert_eq!(exact(&reused), exact(&fresh(sys)));
            }
        }

        /// An unverified solve gives bit for bit the answer the full solve
        /// gives whenever the full solve answers with the same arithmetic,
        /// and only refuses what the full solve refuses too.
        #[test]
        fn unverified_solves_are_the_checked_answers(
            (n, stamps) in system(),
            k in magnitude(-6.0, 6.0, true),
        ) {
            for sys in [build(n, &stamps), build(n, &rescaled(&stamps, k))] {
                let quick = solve_unverified(&sys);
                let full = solve(&sys);
                match (&quick, &full) {
                    (Ok(q), Ok(f)) => {
                        if solve_with_sparse_lu(&sys).is_ok() {
                            prop_assert_eq!(exact_x(q), exact_x(&f.x));
                        } else {
                            // The check asked for more digits. An unverified
                            // solve with as many agrees with it.
                            let q = solve_unverified_with_solver(&sys, LinearSolver::Extended);
                            prop_assert_eq!(exact_x(&q.unwrap()), exact_x(&f.x));
                        }
                    }
                    // A non-finite answer is refused by both, though the
                    // full solve may name ill-conditioning first.
                    (Err(SolveError::Inaccurate { .. }), Err(_)) => {}
                    (Err(e), _) => prop_assert_eq!(Err(e.clone()), full.map(|_| ())),
                    (Ok(_), Err(_)) => {}
                }
            }
        }

        /// A full solve after an unverified one of another system (same
        /// structure, other values) doesn't take the other system's answer.
        #[test]
        fn a_draft_only_answers_its_own_system(
            (n, stamps) in system(),
            k in magnitude(-6.0, 6.0, true),
        ) {
            let first = build(n, &stamps);
            let second = build(n, &rescaled(&stamps, k));
            let _ = solve_unverified(&first);
            prop_assert_eq!(exact(&solve(&second)), exact(&fresh(&second)));
        }

        /// Replaying a factorization on new values gives bit for bit the
        /// factors a fresh factorization gives, or declines; either way
        /// the solves are the fresh ones.
        #[test]
        fn refactoring_is_exact_or_declines(
            (n, stamps) in grounded_network(),
            k in magnitude(-6.0, 6.0, true),
            r in 0usize..14,
            v in magnitude(-3.0, 3.0, true),
        ) {
            let first = build(n, &stamps).assemble();
            let order = Ordering::of(&first);
            let lu = SparseLu::factor(&first, &order).unwrap();
            // Rescaled values keep the pivot sequence; one entry changed
            // much may not.
            let mut changed = build(n, &rescaled(&stamps, k)).assemble();
            let rescaled_a = changed.clone();
            let at = r % changed.val.len();
            changed.val[at] *= v;
            for second in [&first, &rescaled_a, &changed] {
                let fresh = SparseLu::factor(second, &order);
                let mut again = lu.clone();
                match again.refactor(second) {
                    Ok(true) => {
                        let fresh = fresh.expect("the replay found no singular pivot");
                        prop_assert_eq!(
                            factors(&again),
                            factors(&fresh)
                        );
                    }
                    Ok(false) => {}
                    Err(e) => prop_assert_eq!(Err(e), fresh.map(|_| ())),
                }
            }
            prop_assert!(lu.clone().refactor(&first).unwrap());
        }

        /// The block solver reusing its plan on new values gives bit for bit
        /// what it gives from scratch, and an unverified answer is the
        /// checked one.
        #[test]
        fn block_refactoring_is_exact(
            (n, stamps) in grounded_network(),
            k in magnitude(-6.0, 6.0, true),
        ) {
            LAST.with(|last| last.borrow_mut().take());
            for sys in [build(n, &stamps), build(n, &rescaled(&stamps, k))] {
                let quick = solve_unverified_with_solver(&sys, LinearSolver::Block);
                let full = solve_with_solver(&sys, LinearSolver::Block);
                let fresh = solve_with_block_lu(&sys, SupernodalThreshold::AUTO).map(|(s, _)| s);
                if !last_was_block() {
                    // Handed to the sparse solver, as is what comes after.
                    break;
                }
                prop_assert_eq!(exact(&full), exact(&fresh));
                prop_assert_eq!(exact_x(&quick.unwrap()), exact_x(&full.unwrap().x));
            }
        }

        /// The block solver's solves and transpose solves are backward
        /// stable, with ideal sources in the network: some nodes and all
        /// source currents are then solved outside the factorization.
        #[test]
        fn block_solves_are_backward_stable(
            (n, stamps) in grounded_network(),
            sources in prop::collection::vec((any::<bool>(), -2.0..2.0f64), 1..4),
        ) {
            // Source `i` drives node `i`, from ground or from node `i - 1`,
            // so they never form a loop.
            let sources = &sources[..sources.len().min(n)];
            let mut stamps = stamps;
            for (i, &(grounded, v)) in sources.iter().enumerate() {
                let from = if grounded { None } else { i.checked_sub(1) };
                stamps.push(Stamp::Branch(Some(i), from, n + i, v));
            }
            let a = build(n + sources.len(), &stamps).assemble();
            for threshold in THRESHOLDS {
                let mut lu = BlockLu::factor_above(&a, threshold).unwrap();
                prop_assert!(lu.core_size() < a.n);
                backward_stable(&a, &lu)?;
                // Again, reusing the plan and the memory.
                let first = lu.solve(&vec![1.0; a.n]);
                lu.refactor(&a).unwrap();
                prop_assert_eq!(exact_x(&lu.solve(&vec![1.0; a.n])), exact_x(&first));
            }
        }

        /// The sparse factorization's solves and transpose solves are
        /// backward stable: each answer exactly solves a system within a
        /// small relative distance of the real one.
        #[test]
        fn sparse_solves_are_backward_stable((n, stamps) in grounded_network()) {
            let a = build(n, &stamps).assemble();
            let lu = SparseLu::factor(&a, &Ordering::of(&a)).unwrap();
            backward_stable(&a, &lu)?;
        }
    }

    /// Whether `lu`'s solves with `a` and its transpose each exactly solve a
    /// system within a small relative distance of the real one.
    fn backward_stable(a: &Csc, lu: &impl Factorization) -> Result<(), TestCaseError> {
        let n = a.n;
        let dense = a.to_dense();
        let mut dense_t = Matrix::zeros(n);
        for r in 0..n {
            for c in 0..n {
                dense_t.add(c, r, dense.get(r, c));
            }
        }
        let b: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 / 7.0).collect();
        let inf = |v: &[f64]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let norm = |m: &Matrix| {
            (0..n)
                .map(|r| (0..n).map(|c| m.get(r, c).abs()).sum::<f64>())
                .fold(0.0, f64::max)
        };
        for (m, x) in [(&dense, lu.solve(&b)), (&dense_t, lu.solve_transpose(&b))] {
            let r: Vec<f64> = m.mul(&x).iter().zip(&b).map(|(ax, b)| ax - b).collect();
            let tol = 1e-11 * (norm(m) * inf(&x) + inf(&b));
            prop_assert!(inf(&r) <= tol, "residual {:e} > {tol:e}", inf(&r));
        }
        Ok(())
    }

    fn exact_x(x: &[f64]) -> Vec<u64> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    /// A factorization's values and pivot sequence, as bits.
    fn factors(lu: &SparseLu) -> (Vec<usize>, Vec<u64>, Vec<u64>, Vec<u64>) {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        (
            lu.pivot_row.clone(),
            bits(&lu.l_val),
            bits(&lu.u_val),
            bits(&lu.u_diag),
        )
    }

    /// A tree of grounded sources comes out of the matrix whole, from both
    /// ends of the order, and only the nodes that need solving are left.
    #[test]
    fn grounded_sources_are_eliminated_as_singletons() {
        // Sources 0 -> ground (current 4) and 1 -> 0 (current 5), then
        // resistors 1 - 2 - 3 - ground and 2 - ground.
        let mut s = System::new(6);
        s.conductance(Some(1), Some(2), 1.0);
        s.conductance(Some(2), Some(3), 2.0);
        s.conductance(Some(3), None, 3.0);
        s.conductance(Some(2), None, 0.5);
        s.branch(Some(1), Some(0), 5);
        s.branch(Some(0), None, 4);
        s.add_rhs(Some(4), 5.0);
        s.add_rhs(Some(5), -1.0);
        let a = s.assemble();
        let found = Singletons::of(&a);
        assert_eq!(found.col_left, [false, false, true, true, false, false]);
        assert_eq!(found.row_left, found.col_left);
        // Current 5 is also in node 0's equation, until current 4 takes it.
        assert_eq!(found.columns, [4, 5]);
        assert_eq!(found.rows, [0, 1]);
        let order = Ordering::of(&a);
        assert_eq!(order.perm[..2], [4, 5]);
        assert_eq!(order.perm[4..], [1, 0]);
        let lu = SparseLu::factor(&a, &order).unwrap();
        for (c, r) in [(5, 1), (4, 0), (1, 5), (0, 4)] {
            let step = order.perm.iter().position(|&p| p == c).unwrap();
            assert_eq!(lu.pivot_row[step], r, "pivot row of column {c}");
        }
        let x = solve(&s).unwrap().x;
        assert_eq!((x[0], x[1]), (5.0, 4.0));
    }

    /// When the rows and columns left are different unknowns (here a sense
    /// source's current is left with the equation of the node it holds),
    /// the order is still a permutation and the answer is right.
    #[test]
    fn singletons_that_leave_unlike_rows_and_columns() {
        // Node 0 is held at 0 V by the sense source with current 2; node
        // 1 gets twice that current, and feeds node 0 through a resistor.
        let mut s = System::new(3);
        s.branch(Some(0), None, 2);
        s.conductance(Some(0), Some(1), 1.0);
        s.conductance(Some(1), None, 1.0);
        s.add(Some(1), Some(2), 2.0);
        s.add_rhs(Some(1), 8.0);
        let found = Singletons::of(&s.assemble());
        assert_eq!(found.col_left, [false, true, true]);
        assert_eq!(found.row_left, [true, true, false]);
        let mut perm = Ordering::of(&s.assemble()).perm;
        perm.sort_unstable();
        assert_eq!(perm, [0, 1, 2]);
        // i = v1 (into the sense source), and 2 v1 + 2 i = 8.
        assert_eq!(solve(&s).unwrap().x, [0.0, 2.0, 2.0]);
    }

    /// `branches` branches hanging off one shared node, as rectifiers on one
    /// source are.
    fn star(branches: usize) -> System {
        let n = 1 + 2 * branches;
        let mut s = System::new(n + 1);
        // A source on node 0 through branch current n.
        s.branch(Some(0), None, n);
        s.add_rhs(Some(n), 1.0);
        for k in 0..branches {
            let (a, b) = (Some(1 + 2 * k), Some(2 + 2 * k));
            s.conductance(Some(0), a, 0.1);
            s.conductance(a, b, 1e-3 * (1 + k % 7) as f64);
            s.conductance(b, None, 1e-3);
        }
        s
    }

    /// The block solver takes a node held by an ideal source, and the
    /// source's current, out of the matrix it factors, so that the node
    /// doesn't join all its branches into one block.
    #[test]
    fn the_block_solver_takes_out_source_held_nodes() {
        let s = star(200);
        let lu = BlockLu::factor(&s.assemble()).unwrap();
        assert_eq!(lu.core_size(), 400);
        let block = solve_with_solver(&s, LinearSolver::Block).unwrap();
        assert!(last_was_block());
        let sparse = solve(&s).unwrap();
        for (b, s) in block.x.iter().zip(&sparse.x) {
            assert!((b - s).abs() <= 4.0 * f64::EPSILON * s.abs(), "{b} vs {s}");
        }
    }

    /// An answer refinement was still polishing when it hit its step limit
    /// counts as settled; one whose next correction is large or not finite
    /// doesn't.
    #[test]
    fn settled_judges_the_next_correction() {
        let s = star(20);
        let mut lu = None;
        let factor = |a: &Csc, _: &[f64], _: &[f64]| Ok(BlockLu::factor(a).unwrap());
        let mut r = refine(&s, s.assemble(), Scaling::Once, factor, &mut lu)
            .ok()
            .unwrap();
        let lu = lu.unwrap();
        r.correction = None;
        assert!(r.settled(&s, &lu));
        assert!(r.correction.is_some());
        r.correction.as_mut().unwrap()[3] = f64::NAN;
        assert!(!r.settled(&s, &lu));
        r.x[3] += 1e-3;
        r.correction = None;
        assert!(!r.settled(&s, &lu));
    }

    /// A circuit with nothing left to factor: a source and its load.
    #[test]
    fn the_block_solver_solves_a_circuit_with_no_core() {
        let mut s = System::new(2);
        s.branch(Some(0), None, 1);
        s.add_rhs(Some(1), 10.0);
        s.conductance(Some(0), None, 1e-3);
        assert_eq!(BlockLu::factor(&s.assemble()).unwrap().core_size(), 0);
        let x = solve_with_solver(&s, LinearSolver::Block).unwrap().x;
        assert!(last_was_block());
        assert_eq!(x, solve(&s).unwrap().x);
    }

    /// A mesh, large enough for blocks of several columns, against the
    /// sparse solver.
    #[test]
    fn block_and_sparse_agree_on_a_mesh() {
        let side = 40;
        let n = side * side;
        let mut s = System::new(n + 1);
        for i in 0..side {
            for j in 0..side {
                let k = i * side + j;
                if j + 1 < side {
                    s.conductance(Some(k), Some(k + 1), 1e-3 * (1 + k % 5) as f64);
                }
                if i + 1 < side {
                    s.conductance(Some(k), Some(k + side), 1e-3 * (1 + k % 3) as f64);
                }
            }
        }
        s.conductance(Some(n - 1), None, 1e-3);
        s.branch(Some(0), None, n);
        s.add_rhs(Some(n), 1.0);
        let sparse = solve(&s).unwrap();
        for threshold in THRESHOLDS {
            let (block, _) = solve_with_block_lu(&s, threshold).unwrap();
            for (b, s) in block.x.iter().zip(&sparse.x) {
                assert!((b - s).abs() <= 1e-13 * s.abs(), "{b} vs {s}");
            }
        }
    }

    /// The factorization must fill in linearly with the branches on a
    /// shared node, not as their square.
    #[test]
    fn a_shared_node_does_not_fill_in() {
        let s = star(200);
        let a = s.assemble();
        let lu = SparseLu::factor(&a, &Ordering::of(&a)).unwrap();
        let (l, u) = lu.nnz();
        let nnz = a.row_idx.len();
        assert!(l + u <= 3 * nnz, "L {l} + U {u} entries for {nnz} in A");
        let x = solve(&s).unwrap().x;
        assert!((x[0] - 1.0).abs() < 1e-12, "{}", x[0]);
    }

    /// Diagonal pivots are preferred when they are within the tolerance of
    /// the largest candidate, and refused when they aren't.
    #[test]
    fn pivoting_prefers_the_diagonal_within_the_tolerance() {
        // Rows 0 to 3 are on the diagonal at steps 5, 6, 7 and 4.
        let place = [5, 6, 7, 4];
        let x = [0.5, 1.0, 1e-4, 2e-3];
        let pick = |cand: &[usize], j, floor| choose_pivot(cand, &x, &place, j, floor);
        assert_eq!(pick(&[0, 1, 2], 5, 0.0), Some(0));
        assert_eq!(pick(&[0, 1, 2, 3], 5, 0.0), Some(0));
        // Without a large enough diagonal, the first in the order that is
        // large enough, not the largest.
        assert_eq!(pick(&[1, 0, 2], 7, 0.0), Some(1));
        assert_eq!(pick(&[0, 1, 2, 3], 7, 0.0), Some(3));
        assert_eq!(pick(&[1, 2], 7, 0.0), Some(0));
        // One at roundoff level is never preferred.
        assert_eq!(pick(&[0, 1, 2, 3], 5, 0.6), Some(1));
        // If all are, it is the largest; NaN is taken. (Both are refused.)
        assert_eq!(pick(&[0, 1, 2], 5, 2.0), Some(1));
        let nan = [1.0, f64::NAN, 1.0, 1.0];
        assert_eq!(choose_pivot(&[0, 1, 2], &nan, &place, 5, 0.0), Some(1));
        assert_eq!(pick(&[], 5, 0.0), None);
    }

    /// The same matrix from the same stamps in another order: a transistor
    /// whose drain and source trade places.
    #[test]
    fn restamping_keeps_the_factorization() {
        let circuit = |swapped: bool, gm: f64| {
            let (gate, drain, source) = (Some(0), Some(1), Some(2));
            let mut s = System::new(3);
            s.conductance(gate, None, 1.0);
            s.conductance(gate, drain, 0.1);
            s.conductance(drain, None, 1.0);
            s.conductance(source, None, 2.0);
            let (from, to) = if swapped {
                (source, drain)
            } else {
                (drain, source)
            };
            s.controlled(from, to, [(gate, to, gm), (from, to, 0.3)].into_iter());
            s.current(None, gate, 1.0);
            s.current(None, drain, 1.0);
            s
        };
        LAST.with(|last| last.borrow_mut().take());
        let mut work = Work::NONE;
        for (swapped, gm) in [(false, 0.5), (true, 0.6), (true, 0.7), (false, 0.5)] {
            let sys = circuit(swapped, gm);
            take_work();
            let unverified = solve_unverified(&sys).unwrap();
            let checked = solve(&sys);
            let more = take_work();
            work.orderings += more.orderings;
            work.fresh_factorizations += more.fresh_factorizations;
            assert_eq!(
                exact(&checked),
                exact(&solve_with_sparse_lu(&sys).map(|(s, _)| s)),
                "{swapped} {gm}"
            );
            assert_eq!(exact_x(&unverified), exact_x(&checked.unwrap().x));
        }
        assert_eq!((work.orderings, work.fresh_factorizations), (1, 1));
        // The same values in other places are another system: the answer
        // kept from one is not given for the other.
        let mut s = System::new(2);
        s.add(Some(0), Some(0), 1.0);
        s.add(Some(1), Some(1), 2.0);
        s.add_rhs(Some(0), 1.0);
        s.add_rhs(Some(1), 1.0);
        let mut t = System::new(2);
        t.add(Some(1), Some(1), 1.0);
        t.add(Some(0), Some(0), 2.0);
        t.add_rhs(Some(0), 1.0);
        t.add_rhs(Some(1), 1.0);
        assert_eq!(solve_unverified(&s).unwrap(), [1.0, 0.5]);
        assert_eq!(solve(&t).unwrap().x, [0.5, 1.0]);
    }

    #[test]
    fn a_pattern_only_matches_the_same_structure() {
        let mut s = System::new(2);
        s.conductance(Some(0), Some(1), 1.0);
        s.conductance(Some(1), None, 2.0);
        let mut pattern = Pattern::of(&s);
        // The same stamps with other values match.
        let mut t = System::new(2);
        t.conductance(Some(0), Some(1), 5.0);
        t.conductance(Some(1), None, 7.0);
        assert!(pattern.matches(&t));
        // So does adding to the right-hand side, which isn't structure.
        t.current(None, Some(0), 1.0);
        assert!(pattern.matches(&t));
        // One more term, the same terms in another order, or another size
        // don't.
        t.add(Some(0), Some(0), 1.0);
        assert!(!pattern.matches(&t));
        let mut u = System::new(2);
        u.conductance(Some(1), None, 2.0);
        u.conductance(Some(0), Some(1), 1.0);
        assert!(!pattern.matches(&u));
        let mut w = System::new(3);
        w.conductance(Some(0), Some(1), 1.0);
        w.conductance(Some(1), None, 2.0);
        assert!(!pattern.matches(&w));
        // It can be refitted where the matrix's entries are in the same
        // places, and not where one is new or missing.
        assert_eq!(pattern.fit(&t), Fit::Restamped);
        assert_eq!(pattern.fit(&t), Fit::Same);
        assert_eq!(pattern.fit(&u), Fit::Restamped);
        assert_eq!(bits(&pattern.assemble(&u)), bits(&u.assemble()));
        assert_eq!(pattern.fit(&w), Fit::Different);
        let mut less = System::new(2);
        less.conductance(Some(1), None, 2.0);
        assert_eq!(pattern.fit(&less), Fit::Different);
        assert_eq!(pattern.fit(&u), Fit::Same);
        let mut pattern = Pattern::of(&less);
        assert_eq!(pattern.fit(&u), Fit::Different);
    }

    #[test]
    fn equality_is_per_equation() {
        // The same stamps, interleaved differently across equations, make
        // the same system; a different order within an equation doesn't.
        let mut a = System::new(2);
        a.add(Some(0), Some(0), 1.0);
        a.add(Some(1), Some(1), 2.0);
        a.add(Some(0), Some(1), 3.0);
        let mut b = System::new(2);
        b.add(Some(1), Some(1), 2.0);
        b.add(Some(0), Some(0), 1.0);
        b.add(Some(0), Some(1), 3.0);
        assert_eq!(a, b);
        let mut c = System::new(2);
        c.add(Some(0), Some(1), 3.0);
        c.add(Some(0), Some(0), 1.0);
        c.add(Some(1), Some(1), 2.0);
        assert_ne!(a, c);
    }

    #[test]
    fn reset_returns_to_the_mark_exactly() {
        let mut s = System::new(2);
        s.conductance(Some(0), Some(1), 0.1);
        s.current(None, Some(0), 0.3);
        let before = s.clone();
        let m = s.mark();
        s.conductance(Some(1), None, 0.7);
        s.current(None, Some(1), 0.2);
        s.current(None, Some(0), 1e-17);
        assert_eq!(s.matrix().get(1, 1), 0.1 + 0.7);
        s.reset(&m);
        assert_eq!(s, before);
        assert_eq!(s.rhs()[0].to_bits(), before.rhs()[0].to_bits());
        assert_eq!(s.matrix(), before.matrix());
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
