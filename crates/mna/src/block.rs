//! The block (supernodal) solver, [`LinearSolver::Block`]: faer's sparse LU
//! behind the same [`Factorization`] interface as [`SparseLu`].
//!
//! It groups columns with similar structure and works on them with dense
//! kernels, which pays off when a factorization fills in heavily, as on
//! resistor meshes and supply grids. On chain-like circuits, whose factors
//! stay sparse, faer goes column by column instead, and is slower than
//! [`SparseLu`], which replays its last factorization.
//!
//! Unknowns that need no factorization are taken out first (see
//! [`Singletons`]). A node held by an ideal source has a known voltage:
//! its source's equation has one unknown in it. faer plans for every row
//! exchange pivoting could make, so such a node, when it feeds thousands of
//! devices, would otherwise become one huge dense block. The rows and
//! columns taken out leave the matrix block triangular, so nothing is
//! approximated:
//!
//! - an equation with one unknown left gives that unknown, before the rest
//!   is solved ([`BlockLu::before`]);
//! - an unknown in one equation only (the current of that source) follows
//!   from that equation once the rest is solved ([`BlockLu::after`]).
//!
//! What remains (the core) is factored by faer with partial pivoting.
//!
//! [`LinearSolver::Block`]: crate::LinearSolver::Block
//! [`SparseLu`]: crate::SparseLu
//! [`Singletons`]: crate::Singletons

use std::cell::RefCell;

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::sparse::linalg::lu::{
    factorize_symbolic_lu, LuRef, LuSymbolicParams, NumericLu, SymbolicLu,
};
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par};

use crate::{Csc, Factorization, Singletons};

/// The block solver can't factor this matrix: a pivot is zero, or faer ran
/// out of memory or index range. It carries no reason, because the caller
/// gives such a system to the sparse solver, whose answer or error counts.
#[derive(Debug)]
pub(crate) struct Declined;

/// A pivot outside the core, at `(row, col)` of the matrix.
#[derive(Debug, Clone, Copy)]
struct Pivot {
    row: usize,
    col: usize,
    val: f64,
    /// The index of its entry in the matrix's values.
    entry: usize,
}

/// A matrix entry outside the core that isn't a pivot, in a known column.
#[derive(Debug, Clone, Copy)]
struct Coupling {
    row: usize,
    val: f64,
    /// The index of the entry in the matrix's values.
    entry: usize,
}

/// A factorization by the block solver.
pub(crate) struct BlockLu {
    n: usize,
    /// Equations with one unknown left, in the order they were taken out.
    /// Each one's other entries are in columns of earlier ones.
    before: Vec<Pivot>,
    /// Unknowns with one equation left, in the order they were taken out.
    /// Each one's other entries are in rows of earlier ones.
    after: Vec<Pivot>,
    /// Per column, its entries outside the core other than its pivot:
    /// `couplings[coupling_ptr[c]..coupling_ptr[c + 1]]`.
    coupling_ptr: Vec<usize>,
    couplings: Vec<Coupling>,
    /// The core's rows and columns, as rows and columns of the matrix.
    core_rows: Vec<usize>,
    core_cols: Vec<usize>,
    core: Csc,
    /// Per core entry, the index of its entry in the matrix's values.
    core_entries: Vec<usize>,
    /// The core's factorization; `None` if there is no core.
    lu: Option<CoreLu>,
}

/// faer's factorization of the core.
struct CoreLu {
    symbolic: SymbolicLu<usize>,
    numeric: NumericLu<usize, f64>,
    factor_mem: MemBuffer,
    solve_mem: RefCell<MemBuffer>,
}

impl BlockLu {
    /// Factor `a`. faer works in blocks when it predicts enough fill for
    /// that to pay off, and column by column otherwise.
    pub(crate) fn factor(a: &Csc) -> Result<BlockLu, Declined> {
        BlockLu::factor_above(a, SupernodalThreshold::AUTO)
    }

    /// [`BlockLu::factor`] with the predicted work per entry above which
    /// faer works in blocks. (The tests force it to, on small matrices.)
    pub(crate) fn factor_above(
        a: &Csc,
        threshold: SupernodalThreshold,
    ) -> Result<BlockLu, Declined> {
        let mut lu = BlockLu::plan(a, threshold)?;
        lu.refactor(a)?;
        Ok(lu)
    }

    /// Everything that depends only on where `a` has entries.
    fn plan(a: &Csc, threshold: SupernodalThreshold) -> Result<BlockLu, Declined> {
        let n = a.n;
        let single = Singletons::of(a);
        // The row each column was taken out with.
        let mut partner = vec![usize::MAX; n];
        for (r, &c) in single.partner.iter().enumerate() {
            if c != usize::MAX {
                partner[c] = r;
            }
        }
        let pivots = |cols: &[usize]| -> Vec<Pivot> {
            cols.iter()
                .map(|&col| {
                    let row = partner[col];
                    let range = a.col_ptr[col]..a.col_ptr[col + 1];
                    let k = a.row_idx[range.clone()]
                        .binary_search(&row)
                        .expect("a singleton has an entry in its partner");
                    Pivot {
                        row,
                        col,
                        val: 0.0,
                        entry: range.start + k,
                    }
                })
                .collect()
        };
        let (before, after) = (pivots(&single.rows), pivots(&single.columns));
        let left = |left: &[bool]| (0..n).filter(|&i| left[i]).collect::<Vec<usize>>();
        let (core_rows, core_cols) = (left(&single.row_left), left(&single.col_left));
        // The core's number for each row in it.
        let mut row_at = vec![0; n];
        for (k, &r) in core_rows.iter().enumerate() {
            row_at[r] = k;
        }

        let mut coupling_ptr = vec![0];
        let mut couplings = Vec::new();
        let mut core_entries = Vec::new();
        let (mut col_ptr, mut row_idx) = (vec![0], Vec::new());
        for c in 0..n {
            let range = a.col_ptr[c]..a.col_ptr[c + 1];
            for (&row, entry) in a.row_idx[range.clone()].iter().zip(range) {
                if single.row_left[row] && single.col_left[c] {
                    // Core rows are numbered in order, so they stay sorted.
                    row_idx.push(row_at[row]);
                    core_entries.push(entry);
                } else if row != partner[c] {
                    couplings.push(Coupling {
                        row,
                        val: 0.0,
                        entry,
                    });
                }
            }
            coupling_ptr.push(couplings.len());
            if single.col_left[c] {
                col_ptr.push(row_idx.len());
            }
        }
        let core = Csc {
            n: core_cols.len(),
            col_ptr: col_ptr.into(),
            row_idx: row_idx.into(),
            val: vec![0.0; core_entries.len()],
        };
        let lu = if core.n > 0 {
            Some(CoreLu::plan(&core, threshold)?)
        } else {
            None
        };
        Ok(BlockLu {
            n,
            before,
            after,
            coupling_ptr,
            couplings,
            core_rows,
            core_cols,
            core,
            core_entries,
            lu,
        })
    }

    /// Factor `a`, which must have its entries where the matrix this was
    /// planned for has them. Row exchanges are chosen afresh, so the result
    /// is the one [`BlockLu::factor`] gives. After an error `self` is
    /// unusable.
    pub(crate) fn refactor(&mut self, a: &Csc) -> Result<(), Declined> {
        debug_assert_eq!(a.n, self.n);
        for p in self.before.iter_mut().chain(&mut self.after) {
            p.val = a.val[p.entry];
            // The matrix is block triangular, so this makes it singular.
            if p.val == 0.0 {
                return Err(Declined);
            }
        }
        for c in &mut self.couplings {
            c.val = a.val[c.entry];
        }
        for (v, &entry) in self.core.val.iter_mut().zip(&self.core_entries) {
            *v = a.val[entry];
        }
        match &mut self.lu {
            Some(lu) => lu.factor(&self.core),
            None => Ok(()),
        }
    }

    fn couplings(&self, col: usize) -> &[Coupling] {
        &self.couplings[self.coupling_ptr[col]..self.coupling_ptr[col + 1]]
    }

    /// The number of unknowns faer factors for.
    #[cfg(test)]
    pub(crate) fn core_size(&self) -> usize {
        self.core.n
    }
}

fn as_faer(a: &Csc) -> SparseColMatRef<'_, usize, f64> {
    // The constructor checks the structure (pointers, index bounds, sorted
    // rows), so a bug here panics instead of factoring garbage.
    let symbolic = SymbolicSparseColMatRef::new_checked(a.n, a.n, &a.col_ptr, None, &a.row_idx);
    SparseColMatRef::new(symbolic, &a.val)
}

impl CoreLu {
    fn plan(core: &Csc, threshold: SupernodalThreshold) -> Result<CoreLu, Declined> {
        let params = LuSymbolicParams {
            supernodal_flop_ratio_threshold: threshold,
            ..Default::default()
        };
        let symbolic =
            factorize_symbolic_lu(as_faer(core).symbolic(), params).map_err(|_| Declined)?;
        let mem = |req: StackReq| MemBuffer::try_new(req).map_err(|_| Declined);
        let factor_mem =
            mem(symbolic.factorize_numeric_lu_scratch::<f64>(Par::Seq, Default::default()))?;
        let solve_mem = mem(symbolic
            .solve_in_place_scratch::<f64>(1, Par::Seq)
            .or(symbolic.solve_transpose_in_place_scratch::<f64>(1, Par::Seq)))?;
        Ok(CoreLu {
            symbolic,
            numeric: NumericLu::new(),
            factor_mem,
            solve_mem: RefCell::new(solve_mem),
        })
    }

    fn factor(&mut self, core: &Csc) -> Result<(), Declined> {
        self.symbolic
            .factorize_numeric_lu(
                &mut self.numeric,
                as_faer(core),
                Par::Seq,
                MemStack::new(&mut self.factor_mem),
                Default::default(),
            )
            .map(|_| ())
            .map_err(|_| Declined)
    }

    /// Solve with the core, or its transpose, in place.
    fn solve(&self, x: &mut [f64], transpose: bool) {
        // `numeric` was filled by `factor`, with `symbolic`.
        let lu = LuRef::new_unchecked(&self.symbolic, &self.numeric);
        let n = x.len();
        let x = MatMut::from_column_major_slice_mut(x, n, 1);
        let mut mem = self.solve_mem.borrow_mut();
        let stack = MemStack::new(&mut mem);
        if transpose {
            lu.solve_transpose_in_place_with_conj(Conj::No, x, Par::Seq, stack);
        } else {
            lu.solve_in_place_with_conj(Conj::No, x, Par::Seq, stack);
        }
    }
}

impl Factorization for BlockLu {
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        // `b` loses each unknown's terms as the unknown is found.
        let mut b = b.to_vec();
        let mut x = vec![0.0; self.n];
        let found = |col: usize, v: f64, b: &mut [f64]| {
            for c in self.couplings(col) {
                b[c.row] -= c.val * v;
            }
        };
        for p in &self.before {
            x[p.col] = b[p.row] / p.val;
            found(p.col, x[p.col], &mut b);
        }
        if let Some(lu) = &self.lu {
            let mut y: Vec<f64> = self.core_rows.iter().map(|&r| b[r]).collect();
            lu.solve(&mut y, false);
            for (&c, v) in self.core_cols.iter().zip(y) {
                x[c] = v;
                found(c, v, &mut b);
            }
        }
        for p in self.after.iter().rev() {
            x[p.col] = b[p.row] / p.val;
            found(p.col, x[p.col], &mut b);
        }
        x
    }

    fn solve_transpose(&self, b: &[f64]) -> Vec<f64> {
        // Column `c` of the matrix is equation `c` of the transpose, and
        // the order is reversed.
        let mut x = vec![0.0; self.n];
        let rest = |col: usize, x: &[f64]| -> f64 {
            let known: f64 = self.couplings(col).iter().map(|c| c.val * x[c.row]).sum();
            b[col] - known
        };
        for p in &self.after {
            x[p.row] = rest(p.col, &x) / p.val;
        }
        if let Some(lu) = &self.lu {
            let mut y: Vec<f64> = self.core_cols.iter().map(|&c| rest(c, &x)).collect();
            lu.solve(&mut y, true);
            for (&r, v) in self.core_rows.iter().zip(y) {
                x[r] = v;
            }
        }
        for p in self.before.iter().rev() {
            x[p.row] = rest(p.col, &x) / p.val;
        }
        x
    }
}
