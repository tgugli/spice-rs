//! A linear system solved over and over with other values, for speed: factored
//! and solved once, with nothing refined, estimated or bounded.
//!
//! [`crate::solve`] refuses a system whose answer it can't vouch for. A
//! [`Quick`] only notices one that it couldn't solve at all: a singular pivot,
//! or an answer that doesn't satisfy the equations. What an ill-conditioned
//! matrix makes of rounding, it doesn't see.
//!
//! What saves the most is that little changes from one Newton iteration to
//! the next. Only the devices that moved are stamped again
//! ([`Quick::replace`]), and only the columns of the factors that depend on
//! them are calculated again.

use crate::{
    col_of, larger, pow2_recip, refactoring, row_of, Csc, Factorization, Ordering, Pattern, Place,
    SolveError, SparseLu, System,
};
use spice_timing::{self as timing, Counter, Phase, Size};
use std::rc::Rc;

/// The largest error left in an equation that an answer is accepted with,
/// relative to the largest unknown, with equations and unknowns scaled to
/// coefficients of about 1. Rounding leaves about 1e-16 for each term, unless
/// the pivots have become too small for the values they are used with.
const MOST_LEFT: f64 = 1e-11;

/// Where the terms of one part of the system end.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct End {
    terms: usize,
    rhs: usize,
}

/// The system, its structure and its factors.
#[derive(Default)]
pub struct Quick {
    n: usize,
    /// Every matrix term of the parts that aren't blocks, and the entry of the
    /// matrix it is added to.
    places: Vec<Place>,
    slots: Vec<u32>,
    vals: Vec<f64>,
    /// Their right-hand-side terms.
    rhs: Vec<(usize, f64)>,
    /// The blocks' terms: the entry of the matrix that each is added to, where in
    /// its [`Block`] it comes from, and its value.
    block_slots: Vec<u32>,
    block_from: Vec<u8>,
    block_vals: Vec<f64>,
    /// The same for the right-hand side. Every block has [`ENDS`].
    block_rows: Vec<u32>,
    block_rhs: Vec<f64>,
    /// Which part is which block.
    blocks: Vec<Option<BlockPart>>,
    /// Where each part ends. The first one is there for good until the next
    /// [`Quick::load`], and the others can be replaced.
    ends: Vec<End>,
    /// The first part's sums (see [`Fixed`]).
    fixed: Vec<f64>,
    fixed_rhs: Vec<f64>,
    /// What those start from (see [`Quick::keep`]).
    kept: Vec<f64>,
    kept_rhs: Vec<f64>,
    /// The whole matrix, and its right-hand side.
    sums: Vec<f64>,
    b: Vec<f64>,
    /// `None` until the first solve, or once the structure has changed.
    solver: Option<Solver>,
}

/// The most ends a [`Block`] has.
pub const ENDS: usize = 5;

/// The linearized currents of one device with up to [`ENDS`] ends, summed up
/// end by end. That makes them few enough to be put in the matrix quickly,
/// however many currents there are.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Block {
    /// By row, the end whose equation it is in, and then by column.
    matrix: [[f64; ENDS]; ENDS],
    rhs: [f64; ENDS],
}

impl Block {
    /// Add a current from end `from` through the device to end `to`. It is `amps`
    /// where the device was evaluated. Each of `controls` is a voltage that it
    /// depends on: its two ends (positive first), its value there, and the
    /// current's derivative. `sign` is -1 for a device that is evaluated with
    /// every voltage and current negated.
    #[inline]
    pub fn current(
        &mut self,
        (from, to): (usize, usize),
        sign: f64,
        amps: f64,
        controls: impl Iterator<Item = (usize, usize, f64, f64)>,
    ) {
        let mut constant = amps;
        for (pos, neg, v, g) in controls {
            constant -= g * v;
            self.matrix[from][pos] += g;
            self.matrix[from][neg] -= g;
            self.matrix[to][pos] -= g;
            self.matrix[to][neg] += g;
        }
        self.rhs[from] -= sign * constant;
        self.rhs[to] += sign * constant;
    }
}

/// Where a part that is a block has its terms.
#[derive(Clone)]
struct BlockPart {
    terms: std::ops::Range<usize>,
    rows: usize,
    /// The entries of the block that must be zero, as the matrix has none
    /// there: a bit each.
    none: u32,
}

/// The entry of the matrix that a term is added to.
#[derive(Debug, Clone, Copy)]
pub struct Entry(u32);

/// The same for the right-hand side.
#[derive(Debug, Clone, Copy)]
pub struct Row(u32);

/// The first part of a [`Quick`]: its sums, each list with one more for what is
/// added at ground and doesn't count.
pub struct Fixed<'a> {
    pattern: Option<&'a Pattern>,
    matrix: &'a mut [f64],
    rhs: &'a mut [f64],
}

impl Fixed<'_> {
    /// Where a term of equation `row` in unknown `col` goes: good until the next
    /// [`Quick::load`].
    ///
    /// # Panics
    ///
    /// If the system that was loaded had no term there.
    pub fn entry(&self, row: Option<usize>, col: Option<usize>) -> Entry {
        let (Some(row), Some(col)) = (row, col) else {
            return Entry((self.matrix.len() - 1) as u32);
        };
        let p = self.pattern.expect("a system was loaded");
        Entry(p.entry(row, col).expect("a term was there") as u32)
    }

    /// Where a term of the right-hand side of equation `row` goes.
    pub fn row(&self, row: Option<usize>) -> Row {
        Row(row.unwrap_or(self.rhs.len() - 1) as u32)
    }

    #[inline]
    pub fn add(&mut self, at: Entry, v: f64) {
        self.matrix[at.0 as usize] += v;
    }

    #[inline]
    pub fn add_rhs(&mut self, at: Row, v: f64) {
        self.rhs[at.0 as usize] += v;
    }
}

/// The factors of a matrix with one structure.
struct Solver {
    pattern: Pattern,
    order: Ordering,
    /// The matrix that was factored last, scaled.
    scaled: Csc,
    /// The scale of each row, column and entry: powers of two, from the
    /// values at the last factorization from scratch.
    rows: Vec<f64>,
    cols: Vec<f64>,
    scale: Vec<f64>,
    /// `None` if the last attempt failed.
    lu: Option<SparseLu>,
    /// Which columns of the matrix have changed since.
    changed: Vec<bool>,
}

impl System {
    /// Where the terms stamped so far end.
    pub fn end(&self) -> End {
        End {
            terms: self.vals.len(),
            rhs: self.rhs_terms.len(),
        }
    }

    /// Undo every stamp, in a time that only depends on how many there are. For
    /// a system that only [`Quick::replace`] is to read.
    pub fn clear(&mut self) {
        for &(r, _) in &self.rhs_terms {
            self.rhs[r] = 0.0;
        }
        self.rhs_terms.clear();
        self.places.clear();
        self.vals.clear();
        self.groups.clear();
        self.group_pairs.clear();
        self.rhs_pairs.clear();
        self.dense.take();
    }
}

impl Pattern {
    /// The index of the matrix's entry in equation `row` and unknown `col`.
    fn entry(&self, row: usize, col: usize) -> Option<usize> {
        let start = self.col_ptr[col];
        let column = &self.row_idx[start..self.col_ptr[col + 1]];
        column.binary_search(&row).ok().map(|at| start + at)
    }
}

impl Quick {
    /// Take all of `sys`, whose parts end at `ends`. Each of the parts after the
    /// first that has nodes in `blocks` is one: it is replaced with
    /// [`Quick::replace_block`], and has to be before the next solve.
    pub fn load(&mut self, sys: &System, ends: &[End], blocks: &[Option<&[Option<usize>]>]) {
        let _t = timing::enter(Phase::Assemble);
        assert_eq!(ends.last(), Some(&sys.end()), "the parts are all of it");
        self.n = sys.n;
        self.find_slots(sys);
        self.kept = vec![0.0; self.sums_len() + 1];
        self.kept_rhs = vec![0.0; self.n + 1];
        let first = ends[0];
        let mut new = self.fixed();
        for (&place, &v) in sys.places[..first.terms].iter().zip(&sys.vals) {
            let at = new.entry(Some(row_of(place)), Some(col_of(place)));
            new.add(at, v);
        }
        for &(r, v) in &sys.rhs_terms[..first.rhs] {
            new.rhs[r] += v;
        }
        self.keep_parts(sys, ends, blocks);
    }

    /// Set up the parts after the first.
    fn keep_parts(&mut self, sys: &System, ends: &[End], blocks: &[Option<&[Option<usize>]>]) {
        let slots = std::mem::take(&mut self.slots);
        self.places.clear();
        self.vals.clear();
        self.rhs.clear();
        self.block_slots.clear();
        self.block_from.clear();
        self.block_rows.clear();
        self.blocks.clear();
        self.ends.clear();
        self.ends.push(End::default());
        for (k, part) in ends.windows(2).enumerate() {
            if let Some(nodes) = blocks.get(k).copied().flatten() {
                self.add_block(nodes);
            } else {
                let terms = part[0].terms..part[1].terms;
                self.places.extend_from_slice(&sys.places[terms.clone()]);
                self.vals.extend_from_slice(&sys.vals[terms.clone()]);
                self.slots.extend_from_slice(&slots[terms]);
                let rhs = part[0].rhs..part[1].rhs;
                self.rhs.extend_from_slice(&sys.rhs_terms[rhs]);
                self.blocks.push(None);
            }
            self.ends.push(End {
                terms: self.vals.len(),
                rhs: self.rhs.len(),
            });
        }
        self.block_vals = vec![0.0; self.block_slots.len()];
        self.block_rhs = vec![0.0; self.block_rows.len()];
    }

    /// Find where the next part goes, a block between `nodes`.
    fn add_block(&mut self, nodes: &[Option<usize>]) {
        let node = |k: usize| nodes.get(k).copied().flatten();
        let pattern = &self.solver.as_ref().expect("a system was loaded").pattern;
        let start = self.block_slots.len();
        let mut none = 0;
        for row in 0..ENDS {
            for col in 0..ENDS {
                // (Ground has neither an equation nor an unknown.)
                let (Some(r), Some(c)) = (node(row), node(col)) else {
                    continue;
                };
                let from = row * ENDS + col;
                match pattern.entry(r, c) {
                    Some(at) => {
                        self.block_slots.push(at as u32);
                        self.block_from.push(from as u8);
                    }
                    None => none |= 1 << from,
                }
            }
        }
        self.blocks.push(Some(BlockPart {
            terms: start..self.block_slots.len(),
            rows: self.block_rows.len(),
            none,
        }));
        let rows = (0..ENDS).map(|k| node(k).unwrap_or(self.n) as u32);
        self.block_rows.extend(rows);
    }

    /// [`Quick::replace`] for a part that is a block. Returns `false` if it has
    /// something where the matrix that was loaded has no entry.
    #[inline]
    pub fn replace_block(&mut self, k: usize, block: &Block) -> bool {
        let part = self.blocks[k - 1].as_ref().expect("the part is a block");
        let matrix = block.matrix.as_flattened();
        let mut none = part.none;
        while none != 0 {
            if matrix[none.trailing_zeros() as usize] != 0.0 {
                return false;
            }
            none &= none - 1;
        }
        let vals = &mut self.block_vals[part.terms.clone()];
        for (v, &from) in vals.iter_mut().zip(&self.block_from[part.terms.clone()]) {
            *v = matrix[from as usize];
        }
        self.block_rhs[part.rows..part.rows + ENDS].copy_from_slice(&block.rhs);
        true
    }

    fn sums_len(&self) -> usize {
        self.solver.as_ref().map_or(0, |s| s.scaled.val.len())
    }

    /// Let [`Quick::fixed`] start from what the first part is now, until the
    /// next [`Quick::load`].
    pub fn keep(&mut self) {
        self.kept.clone_from(&self.fixed);
        self.kept_rhs.clone_from(&self.fixed_rhs);
    }

    /// The first part, to be set again: from zero, or from what was there at the
    /// last [`Quick::keep`].
    pub fn fixed(&mut self) -> Fixed<'_> {
        self.fixed.clone_from(&self.kept);
        self.fixed_rhs.clone_from(&self.kept_rhs);
        Fixed {
            pattern: self.solver.as_ref().map(|s| &s.pattern),
            matrix: &mut self.fixed,
            rhs: &mut self.fixed_rhs,
        }
    }

    /// Find where the terms go, in the structure there is if it still fits and
    /// otherwise in a new one.
    fn find_slots(&mut self, sys: &System) {
        let slots = |p: &Pattern| p.slots.iter().map(|&k| k as u32).collect();
        if let Some(s) = &mut self.solver {
            if s.pattern.place(sys) {
                self.slots = slots(&s.pattern);
                return;
            }
        }
        let pattern = Pattern::of(sys);
        self.slots = slots(&pattern);
        let val: Vec<f64> = vec![0.0; pattern.row_idx.len()];
        self.solver = Some(Solver {
            order: pattern.order(&sys.assemble()).clone(),
            rows: Vec::new(),
            cols: Vec::new(),
            scale: Vec::new(),
            lu: None,
            changed: vec![false; self.n],
            scaled: Csc {
                n: self.n,
                col_ptr: Rc::clone(&pattern.col_ptr),
                row_idx: Rc::clone(&pattern.row_idx),
                val,
            },
            pattern,
        });
    }

    /// Replace part `k` with all of `sys`. (The first part is 0, and has
    /// [`Quick::fixed`] instead.) Returns `false`, having done nothing, if its
    /// terms are not in the same places: then everything has to be loaded again.
    pub fn replace(&mut self, k: usize, sys: &System) -> bool {
        let (from, to) = (self.ends[k - 1], self.ends[k]);
        let (terms, rhs) = (from.terms..to.terms, from.rhs..to.rhs);
        if self.places[terms.clone()] != sys.places || rhs.len() != sys.rhs_terms.len() {
            return false;
        }
        self.vals[terms].copy_from_slice(&sys.vals);
        self.rhs[rhs].copy_from_slice(&sys.rhs_terms);
        true
    }

    /// The solution.
    pub fn solve(&mut self) -> Result<Vec<f64>, SolveError> {
        timing::count(Counter::Systems, 1);
        let assembling = timing::enter(Phase::Assemble);
        self.sums.clone_from(&self.fixed);
        for (&slot, v) in self.slots.iter().zip(&self.vals) {
            self.sums[slot as usize] += v;
        }
        for (&slot, v) in self.block_slots.iter().zip(&self.block_vals) {
            self.sums[slot as usize] += v;
        }
        self.b.clone_from(&self.fixed_rhs);
        for &(r, v) in &self.rhs {
            self.b[r] += v;
        }
        for (&r, v) in self.block_rows.iter().zip(&self.block_rhs) {
            self.b[r as usize] += v;
        }
        self.sums.pop();
        self.b.pop();
        if self.n == 0 {
            return Err(SolveError::Empty);
        }
        let solver = self.solver.as_mut().expect("a system was loaded");
        timing::size(Size::Equations, self.n);
        timing::size(Size::MatrixEntries, self.sums.len());
        let known = solver.take_values(&self.sums);
        drop(assembling);
        if !known || !solver.update()? {
            solver.factor(&self.sums)?;
        }
        let _t = timing::enter(Phase::Solve);
        let x = solver.solve(&self.b);
        if solver.satisfies(&self.sums, &self.b, &x) {
            Ok(x)
        } else {
            solver.lu = None;
            Err(SolveError::Inaccurate {
                error_bound: f64::INFINITY,
            })
        }
    }
}

impl Solver {
    /// Make `sums` the matrix, noting which columns that changes. Returns
    /// `false` if there are no factors to update.
    fn take_values(&mut self, sums: &[f64]) -> bool {
        if self.lu.is_none() {
            return false;
        }
        let a = &mut self.scaled;
        for (c, changed) in self.changed.iter_mut().enumerate() {
            let column = a.col_ptr[c]..a.col_ptr[c + 1];
            let new = sums[column.clone()].iter().zip(&self.scale[column.clone()]);
            let mut same = true;
            for (old, (v, s)) in a.val[column].iter_mut().zip(new) {
                let v = v * s;
                same &= v == *old;
                *old = v;
            }
            *changed = !same;
        }
        true
    }

    /// Bring the factors up to date, if their pivots are still good.
    fn update(&mut self) -> Result<bool, SolveError> {
        let _t = refactoring();
        let lu = self.lu.as_mut().expect("there are factors to update");
        let updated = lu.refactor_columns(&self.scaled, &mut self.changed);
        if !matches!(updated, Ok(true)) {
            self.lu = None;
        }
        updated
    }

    /// Scale and factor `sums` from scratch.
    fn factor(&mut self, sums: &[f64]) -> Result<(), SolveError> {
        let a = &mut self.scaled;
        let n = a.n;
        self.rows = vec![0.0; n];
        for (&r, v) in a.row_idx.iter().zip(sums) {
            self.rows[r] = larger(self.rows[r], v.abs());
        }
        let good = |m: f64| m > 0.0 && m.is_finite();
        if let Some(index) = self.rows.iter().position(|&m| !good(m)) {
            return Err(SolveError::Singular { index });
        }
        for m in &mut self.rows {
            *m = pow2_recip(*m);
        }
        self.cols = vec![0.0; n];
        self.scale = vec![0.0; sums.len()];
        for c in 0..n {
            let column = a.col_ptr[c]..a.col_ptr[c + 1];
            let largest = column
                .clone()
                .map(|k| (sums[k] * self.rows[a.row_idx[k]]).abs())
                .fold(0.0, larger);
            if !good(largest) {
                return Err(SolveError::Singular { index: c });
            }
            self.cols[c] = pow2_recip(largest);
            for k in column {
                self.scale[k] = self.rows[a.row_idx[k]] * self.cols[c];
                a.val[k] = sums[k] * self.scale[k];
            }
        }
        let _t = crate::factoring();
        self.lu = Some(SparseLu::factor(a, &self.order)?);
        Ok(())
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let lu = self.lu.as_ref().expect("it was factored");
        let scaled: Vec<f64> = b.iter().zip(&self.rows).map(|(b, s)| b * s).collect();
        let mut x = lu.solve(&scaled);
        for (x, s) in x.iter_mut().zip(&self.cols) {
            *x *= s;
        }
        x
    }

    /// Whether `x` solves the matrix `sums` with right-hand side `b`, but for
    /// rounding: a backward error of [`MOST_LEFT`] in the scaled equations.
    fn satisfies(&self, sums: &[f64], b: &[f64], x: &[f64]) -> bool {
        let a = &self.scaled;
        let mut left = b.to_vec();
        let mut largest = 0.0;
        for (c, (&x, s)) in x.iter().zip(&self.cols).enumerate() {
            largest = larger(largest, (x / s).abs());
            let column = a.col_ptr[c]..a.col_ptr[c + 1];
            for (&r, v) in a.row_idx[column.clone()].iter().zip(&sums[column]) {
                left[r] -= v * x;
            }
        }
        // (A NaN fails too.)
        let small = |(left, s): (&f64, &f64)| (left * s).abs() <= MOST_LEFT * largest;
        left.iter().zip(&self.rows).all(small)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 12;

    /// A ladder of [`N`] nodes, the last with a way to ground.
    fn ladder(sys: &mut System, g: f64) {
        for k in 0..N {
            sys.conductance(Some(k), (k + 1 < N).then_some(k + 1), g + k as f64);
        }
        sys.add_rhs(Some(0), 1.0);
    }

    /// The conductance `g` from node `k` of the ladder to the next.
    fn between(fixed: &mut Fixed, k: usize, g: f64) {
        let ends = [k, k + 1].map(|k| (k < N).then_some(k));
        for r in 0..2 {
            for c in 0..2 {
                let at = fixed.entry(ends[r], ends[c]);
                fixed.add(at, if r == c { g } else { -g });
            }
        }
    }

    /// A source at node `k` that another node controls.
    fn device(sys: &mut System, k: usize, gm: f64, amps: f64) {
        let (at, from) = (Some(k), Some((k + 5) % N));
        sys.add(at, at, gm / 3.0);
        sys.add(at, from, gm);
        sys.add_rhs(at, amps);
    }

    fn whole(g: f64, gms: &[f64; 3]) -> (System, Vec<End>) {
        let mut sys = System::new(N);
        ladder(&mut sys, g);
        let mut ends = vec![sys.end()];
        for (k, &gm) in gms.iter().enumerate() {
            device(&mut sys, 4 * k, gm, gm / 2.0);
            ends.push(sys.end());
        }
        (sys, ends)
    }

    fn assert_solves(quick: &mut Quick, sys: &System) {
        let want = crate::solve(sys).unwrap().x;
        let got = quick.solve().unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-12 * w.abs().max(1e-3), "{g} vs {w}");
        }
    }

    #[test]
    fn replaced_parts_are_solved_as_if_everything_were_new() {
        let mut gms = [0.1, 0.2, 0.3];
        let (sys, ends) = whole(2.0, &gms);
        let mut quick = Quick::default();
        quick.load(&sys, &ends, &[]);
        assert_solves(&mut quick, &sys);
        assert_solves(&mut quick, &sys);
        // Every device in turn, with values that end up far from those that the
        // pivots were chosen for.
        let mut one = System::new(N);
        for round in 0..12 {
            let k = round % 3;
            gms[k] *= if k == 1 { -20.0 } else { 7.0 };
            one.clear();
            device(&mut one, 4 * k, gms[k], gms[k] / 2.0);
            assert!(quick.replace(k + 1, &one));
            assert_solves(&mut quick, &whole(2.0, &gms).0);
        }
    }

    #[test]
    fn a_block_goes_where_its_nodes_are() {
        // Nodes 3 and 4 are connected in the ladder, and the third end is
        // ground.
        let nodes = [Some(3), Some(4), None];
        let whole = |g: f64| {
            let mut sys = System::new(N);
            ladder(&mut sys, 2.0);
            let first = sys.end();
            // `g` times the voltage from node 3 to ground goes from node 4 to 3.
            sys.add(nodes[1], nodes[0], g);
            sys.add(nodes[0], nodes[0], -g);
            sys.add_rhs(nodes[1], -0.1);
            sys.add_rhs(nodes[0], 0.1);
            let ends = vec![first, sys.end()];
            (sys, ends)
        };
        let block = |g: f64| {
            let mut block = Block::default();
            // (Evaluated where the voltage is 2 V.)
            let controls = [(0, 2, 2.0, g)].into_iter();
            block.current((1, 0), 1.0, 0.1 + 2.0 * g, controls);
            block
        };
        let (sys, ends) = whole(0.3);
        let mut quick = Quick::default();
        quick.load(&sys, &ends, &[Some(&nodes)]);
        for g in [0.3, -0.7, 4.0] {
            assert!(quick.replace_block(1, &block(g)));
            assert_solves(&mut quick, &whole(g).0);
        }
        // Nothing connects nodes 3 and 9, so the matrix has no place for it.
        quick.load(&sys, &ends, &[Some(&[Some(3), Some(9), None])]);
        assert!(!quick.replace_block(1, &block(0.3)));
        assert!(quick.replace_block(1, &block(0.0)));
    }

    #[test]
    fn the_first_part_can_be_set_again() {
        let gms = [0.1, 0.2, 0.3];
        let (sys, ends) = whole(2.0, &gms);
        let mut quick = Quick::default();
        quick.load(&sys, &ends, &[]);
        // What is kept is there every time. (Ground doesn't count.)
        let mut fixed = quick.fixed();
        for k in 0..N {
            between(&mut fixed, k, k as f64);
        }
        quick.keep();
        for g in [2.0, 5.0, 0.1] {
            let mut fixed = quick.fixed();
            for k in 0..N {
                between(&mut fixed, k, g);
            }
            for row in [Some(0), None] {
                let row = fixed.row(row);
                fixed.add_rhs(row, 1.0);
            }
            assert_solves(&mut quick, &whole(g, &gms).0);
        }
    }

    #[test]
    fn a_part_with_other_terms_is_refused() {
        let gms = [0.1, 0.2, 0.3];
        let (sys, ends) = whole(2.0, &gms);
        let mut quick = Quick::default();
        quick.load(&sys, &ends, &[]);
        let mut one = System::new(N);
        device(&mut one, 1, 0.5, 1.0);
        assert!(!quick.replace(1, &one));
        assert_solves(&mut quick, &sys);
        // Another structure can be loaded over it.
        let mut other = System::new(N);
        ladder(&mut other, 1.0);
        let end = other.end();
        quick.load(&other, &[end], &[]);
        assert_solves(&mut quick, &other);
    }

    #[test]
    fn a_singular_matrix_is_an_error_and_can_be_replaced() {
        let mut quick = Quick::default();
        let part = |g: f64| {
            let mut sys = System::new(2);
            sys.conductance(Some(0), Some(1), 1.0);
            sys.add_rhs(Some(0), 1.0);
            let first = sys.end();
            sys.conductance(Some(1), None, g);
            let ends = [first, sys.end()];
            (sys, ends)
        };
        let (sys, ends) = part(1.0);
        quick.load(&sys, &ends, &[]);
        assert_eq!(quick.solve().unwrap(), [2.0, 1.0]);
        for (g, x) in [(0.0, None), (0.5, Some([3.0, 2.0]))] {
            let mut one = System::new(2);
            one.conductance(Some(1), None, g);
            assert!(quick.replace(1, &one));
            assert_eq!(quick.solve().ok().as_deref(), x.as_ref().map(|x| &x[..]));
        }
    }
}
