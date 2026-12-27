//! Double-double arithmetic, for systems that `f64` can't factor
//! ([`crate::LinearSolver::Extended`]).
//!
//! A number is the unevaluated sum of two `f64`s, which gives about 32
//! digits. An operation has a relative error of a few units of 2^-104.

use std::ops::{AddAssign, Div, Mul, SubAssign};

/// What [`crate::SparseLu`] needs of the numbers it calculates with.
pub(crate) trait Scalar:
    Copy
    + Default
    + From<f64>
    + AddAssign
    + SubAssign
    + Mul<Output = Self>
    + Div<Output = Self>
    + std::fmt::Debug
{
    /// The rounding error of an operation, relative.
    const EPSILON: f64;
    fn to_f64(self) -> f64;
    /// This times `k`, a power of two.
    fn scale(self, k: f64) -> Self;
}

impl Scalar for f64 {
    const EPSILON: f64 = f64::EPSILON;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn scale(self, k: f64) -> f64 {
        self * k
    }
}

/// `hi + lo`, with `|lo|` at most half an ulp of `hi`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Double {
    pub hi: f64,
    pub lo: f64,
}

/// `a + b` and its rounding error, exactly.
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// The same, when `|a| >= |b|`.
#[inline(always)]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

/// `a * b` and its rounding error, exactly (Dekker). Fused multiply-add
/// would be a function call in a build for any x86-64.
#[inline(always)]
fn two_product(a: f64, b: f64) -> (f64, f64) {
    #[inline(always)]
    fn split(a: f64) -> (f64, f64) {
        let t = 134_217_729.0 * a; // 2^27 + 1
        let hi = t - (t - a);
        (hi, a - hi)
    }
    let p = a * b;
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

impl From<f64> for Double {
    fn from(hi: f64) -> Double {
        Double { hi, lo: 0.0 }
    }
}

impl AddAssign for Double {
    #[inline(always)]
    fn add_assign(&mut self, b: Double) {
        let (s, e) = two_sum(self.hi, b.hi);
        let (t, f) = two_sum(self.lo, b.lo);
        let (s, e) = quick_two_sum(s, e + t);
        let (hi, lo) = quick_two_sum(s, e + f);
        *self = Double { hi, lo };
    }
}

impl SubAssign for Double {
    #[inline(always)]
    fn sub_assign(&mut self, b: Double) {
        *self += Double {
            hi: -b.hi,
            lo: -b.lo,
        };
    }
}

impl Mul for Double {
    type Output = Double;
    #[inline(always)]
    fn mul(self, b: Double) -> Double {
        let (p, e) = two_product(self.hi, b.hi);
        let (hi, lo) = quick_two_sum(p, e + (self.hi * b.lo + self.lo * b.hi));
        Double { hi, lo }
    }
}

impl Div for Double {
    type Output = Double;
    #[inline(always)]
    fn div(self, b: Double) -> Double {
        // Long division, one f64 of quotient at a time.
        let mut r = self;
        let q1 = r.hi / b.hi;
        r -= b * q1.into();
        let q2 = r.hi / b.hi;
        r -= b * q2.into();
        let q3 = r.hi / b.hi;
        let (hi, lo) = quick_two_sum(q1, q2);
        let mut q = Double { hi, lo };
        q += q3.into();
        q
    }
}

impl Scalar for Double {
    const EPSILON: f64 = f64::EPSILON * f64::EPSILON;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self.hi
    }
    #[inline(always)]
    fn scale(self, k: f64) -> Double {
        Double {
            hi: self.hi * k,
            lo: self.lo * k,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_keeps_thirty_digits() {
        // 1/3 to 32 digits: three of them are 1 to within a few 2^-104.
        let third = Double::from(1.0) / 3.0.into();
        let mut left = Double::from(1.0);
        left -= third * 3.0.into();
        assert!(third.lo != 0.0 && left.hi.abs() < 1e-31, "{left:?}");
        // A small number survives being added to a large one.
        let mut sum = Double::from(1e3);
        sum += 1e-20.into();
        sum -= 1e3.into();
        assert_eq!(sum, 1e-20.into());
        // (1 + 2^-40)^2 needs 81 bits.
        let e = 2.0_f64.powi(-40);
        let mut square = Double::from(1.0 + e) * (1.0 + e).into();
        square -= (1.0 + 2.0 * e).into();
        assert_eq!(square, (e * e).into());
    }
}
