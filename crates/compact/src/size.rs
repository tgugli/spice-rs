//! How a model's parameters depend on the channel's size.

/// Declares the parameters that depend on the channel's size: each is `x +
/// lx / L + wx / W + px / (L W)`. `$c` is what their defaults can depend on.
#[macro_export]
macro_rules! sized {
    ($c:ident: $defaults:ty; $($field:ident $key:literal $default:expr;)*) => {
        /// The parameters with size terms: for each, itself and its `L`, `W`
        /// and `P` coefficients.
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub(crate) struct Coefficients { $(pub(crate) $field: [f64; 4],)* }

        /// The same parameters for one channel size.
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub(crate) struct Sized { $(pub(crate) $field: f64,)* }

        impl Coefficients {
            fn read(p: &mut $crate::Params, $c: &$defaults) -> Result<Coefficients, $crate::DeviceError> {
                Ok(Coefficients { $($field: [
                    p.given($key)?.unwrap_or($default),
                    p.given(concat!("l", $key))?.unwrap_or(0.0),
                    p.given(concat!("w", $key))?.unwrap_or(0.0),
                    p.given(concat!("p", $key))?.unwrap_or(0.0),
                ],)* })
            }

            /// At the reciprocal length, width and area `inv`.
            fn at(&self, inv: [f64; 3]) -> Sized {
                let at = |c: [f64; 4]| c[0] + c[1] * inv[0] + c[2] * inv[1] + c[3] * inv[2];
                Sized { $($field: at(self.$field),)* }
            }
        }
    };
}

/// How a channel's drawn length or width shrinks: `INT + L / l^LN + W / w^WN
/// + WL / (l^LN w^WN)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shrink {
    pub int: f64,
    pub l: f64,
    pub ln: f64,
    pub w: f64,
    pub wn: f64,
    pub wl: f64,
}

impl Shrink {
    pub fn at(&self, l: f64, w: f64) -> f64 {
        let (a, b) = (l.powf(self.ln), w.powf(self.wn));
        self.int + self.l / a + self.w / b + self.wl / (a * b)
    }
}
