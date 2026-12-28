//! Numbers as text, as ngspice's `wrdata` writes them with 15 digits:
//! `1.000000000000000e+01`.
//!
//! That is 16 significant digits, one short of what an exact `f64` round trip
//! can need, so a value read back may differ by up to 5e-16 relative: far below
//! every tolerance in `tests/acceptance/tolerances.toml`.

/// The digits after the first.
const DIGITS: i32 = 15;
/// 10 to the power of [`DIGITS`].
const FIRST: u64 = 1_000_000_000_000_000;
/// The largest power of ten that a `u128` holds.
const MOST_TENS: i32 = 38;

const TENS: [u128; MOST_TENS as usize + 1] = {
    let mut tens = [1; MOST_TENS as usize + 1];
    let mut k = 1;
    while k < tens.len() {
        tens[k] = 10 * tens[k - 1];
        k += 1;
    }
    tens
};

/// Write `x` at the end of `out`. (A transient run writes millions of them,
/// which takes the standard library's formatting several times longer.)
pub fn write(x: f64, out: &mut Vec<u8>) {
    let Some((digits, exponent)) = round(x.abs()) else {
        return write_any(x, out);
    };
    if x.is_sign_negative() {
        out.push(b'-');
    }
    // First digit, point, digits, e, sign, exponent.
    let mut text = *b"0.000000000000000e+00";
    const HALF: u64 = 100_000_000;
    text[1..9].copy_from_slice(&eight((digits / HALF) as u32));
    text[9..17].copy_from_slice(&eight((digits % HALF) as u32));
    (text[0], text[1]) = (text[1], b'.');
    if exponent < 0 {
        text[18] = b'-';
    }
    let size = exponent.unsigned_abs() as u8;
    (text[19], text[20]) = (b'0' + size / 10, b'0' + size % 10);
    out.extend_from_slice(&text);
}

/// The eight digits of `n`, which has no more, as text. All at once: halves of
/// it are split into halves again, side by side in one number.
#[inline]
fn eight(n: u32) -> [u8; 8] {
    // Two numbers of four digits, four of two, and eight of one, the first in
    // the lowest bits. The divisions are multiplications that are exact for
    // numbers this small.
    let (n, first) = (u64::from(n), u64::from(n / 10_000));
    let fours = first | (n - 10_000 * first) << 32;
    let hundreds = (fours * 10_486) >> 20 & 0x7f_0000_007f;
    let twos = hundreds | (fours - 100 * hundreds) << 16;
    let tens = (twos * 103) >> 10 & 0x000f_000f_000f_000f;
    let ones = tens | (twos - 10 * tens) << 8;
    (ones + 0x3030_3030_3030_3030).to_le_bytes()
}

/// The 16 digits of `x`, which isn't negative, as a whole number, and the power
/// of ten of the first one. `None` for numbers this doesn't cover: very large or
/// small ones, and those halfway between two results.
#[inline]
fn round(x: f64) -> Option<(u64, i32)> {
    if x == 0.0 {
        return Some((0, 0));
    }
    let bits = x.to_bits();
    let power = (bits >> 52) as i32 - 1075;
    // (A subnormal number is far out of range.)
    let mantissa = u128::from(bits & ((1 << 52) - 1) | 1 << 52);
    // x = mantissa 2^power. An estimate of its power of ten, which is right or
    // one too small: 1233 / 4096 is a little less than log10(2).
    let mut exponent = ((power + 52) * 1233) >> 12;
    loop {
        let tens = DIGITS - exponent;
        if !(0..=MOST_TENS).contains(&tens) || !(-180..0).contains(&power) {
            return None;
        }
        // The exact product, in two parts of 64 and 128 bits.
        let ten = TENS[tens as usize];
        let low = mantissa * (ten & u128::from(u64::MAX));
        let high = mantissa * (ten >> 64) + (low >> 64);
        let low = low as u64;
        // Divided by 2^shift: the whole part, and whether the rest is less than,
        // equal to or more than half.
        let shift = -power as u32;
        let (whole, rest) = if shift <= 64 {
            let rest = u128::from(low) << (128 - 64) << (64 - shift);
            (
                (high << (64 - shift)) | u128::from(low.checked_shr(shift).unwrap_or(0)),
                rest,
            )
        } else {
            let left = shift - 64;
            let rest = (high << (128 - left)) | u128::from(low != 0);
            (high >> left, rest)
        };
        if whole >= 10 * u128::from(FIRST) {
            exponent += 1;
            continue;
        }
        const HALF: u128 = 1 << 127;
        if whole < u128::from(FIRST) || rest == HALF {
            return None;
        }
        let digits = whole as u64 + u64::from(rest > HALF);
        // (Rounding up can give one digit more.)
        return Some(if digits == 10 * FIRST {
            (FIRST, exponent + 1)
        } else {
            (digits, exponent)
        });
    }
}

/// [`write`] for any number.
fn write_any(x: f64, out: &mut Vec<u8>) {
    let text = format!("{x:.15e}");
    let (digits, exponent) = text.split_once('e').expect("{:e} always has an exponent");
    let exponent: i32 = exponent.parse().expect("{:e} exponent is an integer");
    let sign = if exponent < 0 { '-' } else { '+' };
    out.extend_from_slice(format!("{digits}e{sign}{:02}", exponent.abs()).as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn both(x: f64) -> [String; 2] {
        [write, write_any].map(|write| {
            let mut out = Vec::new();
            write(x, &mut out);
            String::from_utf8(out).unwrap()
        })
    }

    #[test]
    fn eight_digits() {
        for n in (0..100_000_000)
            .step_by(997)
            .chain([99_999_999, 9_999, 10_000])
        {
            assert_eq!(eight(n), *format!("{n:08}").as_bytes(), "{n}");
        }
    }

    #[test]
    fn every_number_is_written_as_the_standard_library_rounds_it() {
        let mut numbers = vec![
            0.0,
            1.0,
            0.5,
            10.0,
            1.8,
            9.999999999999999,
            1e-4_f64.next_down(),
            1_f64.next_down(),
            1e15,
            4503599627370495.5,
            4503599627370496.0,
            1e16,
            1e-23,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
            // Halfway between two results.
            1.0000000000000002e15 / 8.0,
            1125899906842623.9,
        ];
        numbers.extend((-60..60).map(|k| 10f64.powi(k)));
        numbers.extend((-160..70).map(|k| 2f64.powi(k)));
        // And many of every size.
        let mut random = 1_u64;
        for _ in 0..200_000 {
            random = random
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let exponent = 1023 - 100 + (random >> 40) % 160;
            numbers.push(f64::from_bits(
                exponent << 52 | random.rotate_left(17) >> 12,
            ));
        }
        let mut quick = 0;
        for x in numbers {
            for x in [x, -x] {
                let [ours, theirs] = both(x);
                assert_eq!(ours, theirs, "{x:e}");
            }
            quick += usize::from(round(x).is_some());
        }
        // Most of them, or this only tests the standard library.
        assert!(quick > 100_000, "{quick}");
    }
}
