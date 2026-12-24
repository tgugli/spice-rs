//! Numbers that carry their derivatives along, so that a long model only has
//! to be written once, for its values.

#![allow(clippy::suspicious_arithmetic_impl)]

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// A value and its derivatives with respect to three voltages.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Dual {
    pub v: f64,
    pub d: [f64; 3],
}

impl Dual {
    /// The voltage `k` itself.
    #[inline]
    pub fn var(v: f64, k: usize) -> Dual {
        let mut d = [0.0; 3];
        d[k] = 1.0;
        Dual { v, d }
    }

    /// `f(self)`, given `f` and its derivative here.
    #[inline]
    fn chain(self, f: f64, slope: f64) -> Dual {
        Dual {
            v: f,
            d: self.d.map(|d| slope * d),
        }
    }

    #[inline]
    pub fn sqrt(self) -> Dual {
        let r = self.v.sqrt();
        self.chain(r, 0.5 / r)
    }

    #[inline]
    pub fn exp(self) -> Dual {
        let e = self.v.exp();
        self.chain(e, e)
    }

    #[inline]
    pub fn ln(self) -> Dual {
        self.chain(self.v.ln(), 1.0 / self.v)
    }

    /// `ln(1 + self)`.
    #[inline]
    pub fn ln_1p(self) -> Dual {
        self.chain(self.v.ln_1p(), 1.0 / (1.0 + self.v))
    }

    #[inline]
    pub fn powf(self, p: f64) -> Dual {
        self.chain(self.v.powf(p), p * self.v.powf(p - 1.0))
    }

    /// `1 / self`.
    #[inline]
    pub fn recip(self) -> Dual {
        let r = 1.0 / self.v;
        self.chain(r, -r * r)
    }

    /// The same value and derivatives with a slightly different value, for
    /// taking off rounding errors.
    #[inline]
    pub fn with_value(self, v: f64) -> Dual {
        Dual { v, ..self }
    }
}

impl From<f64> for Dual {
    #[inline]
    fn from(v: f64) -> Dual {
        Dual { v, d: [0.0; 3] }
    }
}

impl Neg for Dual {
    type Output = Dual;
    #[inline]
    fn neg(self) -> Dual {
        self.chain(-self.v, -1.0)
    }
}

impl Add for Dual {
    type Output = Dual;
    #[inline]
    fn add(self, o: Dual) -> Dual {
        Dual {
            v: self.v + o.v,
            d: std::array::from_fn(|k| self.d[k] + o.d[k]),
        }
    }
}

impl Sub for Dual {
    type Output = Dual;
    #[inline]
    fn sub(self, o: Dual) -> Dual {
        Dual {
            v: self.v - o.v,
            d: std::array::from_fn(|k| self.d[k] - o.d[k]),
        }
    }
}

impl Mul for Dual {
    type Output = Dual;
    #[inline]
    fn mul(self, o: Dual) -> Dual {
        Dual {
            v: self.v * o.v,
            d: std::array::from_fn(|k| self.d[k] * o.v + self.v * o.d[k]),
        }
    }
}

impl Div for Dual {
    type Output = Dual;
    #[inline]
    fn div(self, o: Dual) -> Dual {
        let v = self.v / o.v;
        Dual {
            v,
            d: std::array::from_fn(|k| (self.d[k] - v * o.d[k]) / o.v),
        }
    }
}

impl Add<f64> for Dual {
    type Output = Dual;
    #[inline]
    fn add(self, o: f64) -> Dual {
        self.chain(self.v + o, 1.0)
    }
}

impl Sub<f64> for Dual {
    type Output = Dual;
    #[inline]
    fn sub(self, o: f64) -> Dual {
        self.chain(self.v - o, 1.0)
    }
}

impl Mul<f64> for Dual {
    type Output = Dual;
    #[inline]
    fn mul(self, o: f64) -> Dual {
        self.chain(self.v * o, o)
    }
}

impl Div<f64> for Dual {
    type Output = Dual;
    #[inline]
    fn div(self, o: f64) -> Dual {
        self.chain(self.v / o, 1.0 / o)
    }
}

impl Add<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn add(self, o: Dual) -> Dual {
        o + self
    }
}

impl Sub<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn sub(self, o: Dual) -> Dual {
        o.chain(self - o.v, -1.0)
    }
}

impl Mul<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn mul(self, o: Dual) -> Dual {
        o * self
    }
}

impl Div<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn div(self, o: Dual) -> Dual {
        o.recip() * self
    }
}

impl AddAssign for Dual {
    #[inline]
    fn add_assign(&mut self, o: Dual) {
        *self = *self + o;
    }
}

impl SubAssign for Dual {
    #[inline]
    fn sub_assign(&mut self, o: Dual) {
        *self = *self - o;
    }
}

/// The upper of two straight lines meeting at 0, with their corner rounded:
/// `(x + sqrt(x² + c)) / 2`.
#[inline]
pub fn smooth(x: Dual, c: Dual) -> Dual {
    let r = (x * x + c).sqrt();
    if x.v < 0.0 {
        // The sum would lose the digits of a small result.
        0.5 * c / (r - x)
    } else {
        0.5 * (x + r)
    }
}

/// `sqrt(a² + x) - a`, for `x` not negative.
#[inline]
pub fn root_rise(a: f64, x: Dual) -> Dual {
    let r = (a * a + x).sqrt();
    if a > 0.0 {
        // The difference would lose the digits of a small result.
        x / (r + a)
    } else {
        r - a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both stay exact where the terms they are defined with nearly cancel.
    #[test]
    fn small_results_keep_their_digits() {
        let y = smooth(Dual::var(-1e4, 0), 1e-3.into());
        assert!((y.v / 2.5e-8 - 1.0).abs() < 1e-10, "{y:?}");
        assert!((y.d[0] / 2.5e-12 - 1.0).abs() < 1e-10, "{y:?}");
        let y = root_rise(1e4, Dual::var(1e-3, 0));
        assert!((y.v / 5e-8 - 1.0).abs() < 1e-10, "{y:?}");
        assert!((y.d[0] / 5e-5 - 1.0).abs() < 1e-10, "{y:?}");
        // And on their other side, down to 0.
        assert_eq!(smooth(3.0.into(), 16.0.into()).v, 4.0);
        assert_eq!(root_rise(-2.0, 0.0.into()).v, 4.0);
        assert_eq!(root_rise(2.0, 0.0.into()).v, 0.0);
    }

    #[test]
    fn derivatives_match_finite_differences() {
        let f = |x: f64, y: f64| {
            let (x, y) = (Dual::var(x, 0), Dual::var(y, 1));
            let a = (x * y + 2.0).sqrt() - 0.3 / x;
            let b = (a / (y - 0.1)).exp() * (1.0 - y).recip();
            b + a.ln() * 3.0 - (x / 2.0).powf(1.7) + (-(y * y)).exp().ln_1p()
        };
        let (x, y, h) = (1.3, 0.7, 1e-6);
        let at = f(x, y);
        for (k, up, down) in [(0, f(x + h, y), f(x - h, y)), (1, f(x, y + h), f(x, y - h))] {
            let slope = (up.v - down.v) / (2.0 * h);
            assert!(
                (at.d[k] - slope).abs() < 1e-7 * slope.abs(),
                "{k}: {at:?} {slope}"
            );
        }
        assert_eq!(at.d[2], 0.0);
    }
}
