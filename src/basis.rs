//! The 8 × 8 basis of the separable transform of `the SHQ format description` §6.2.
//!
//! The inverse DCT of §6.2 and the forward DCT of §4.2 share one basis, so it is
//! evaluated once here: the decoder reads it through [`table`], and the encoder can
//! read the same values instead of evaluating the formula per coefficient. The values
//! are kept in double precision and are the very `cos()` results §6.2 describes, so a
//! caller that reads this table computes exactly what it computed when it called the
//! formula per coefficient.

use std::sync::LazyLock;

/// The side of a block, in samples: `B` is `SIZE × SIZE` (§4.1).
pub(crate) const SIZE: usize = 8;

/// `B[x][u]` for every `x` and `u`, laid out as `TABLE[u][x]` so that one row of the
/// table is the eight weights a single frequency applies to the eight samples.
///
/// `B[x][u] = C(u)/2 · cos((2x + 1)·u·π/16)` with `C(0) = 1/√2` and `C(u) = 1`
/// otherwise (§6.2), evaluated in double precision as §6.2 requires. The table is
/// built on first use because `cos()` is not a constant expression.
static TABLE: LazyLock<[[f64; SIZE]; SIZE]> =
    LazyLock::new(|| std::array::from_fn(|u| std::array::from_fn(|x| evaluate(x, u))));

/// The shared basis, laid out as `TABLE[u][x]` (§6.2).
///
/// Frequency index `u` (or `v`) selects the row; sample index `x` (or `y`) selects the
/// entry inside it. Taking the reference once per transform keeps the table's lazy
/// initialisation off the per-coefficient path.
pub(crate) fn table() -> &'static [[f64; SIZE]; SIZE] {
    &TABLE
}

/// `B[x][u] = C(u)/2 · cos((2x + 1)·u·π/16)` with `C(0) = 1/√2`, in double precision
/// (§6.2).
fn evaluate(x: usize, u: usize) -> f64 {
    let scale = if u == 0 {
        core::f64::consts::FRAC_1_SQRT_2
    } else {
        1.0
    };

    scale / 2.0 * ((2.0 * x as f64 + 1.0) * u as f64 * core::f64::consts::PI / 16.0).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first row and column §6.2 fixes: `B[x][0] = 1/(2√2)` for every `x`, and
    /// `B[0][u] = C(u)/2 · cos(u·π/16)`.
    #[test]
    fn basis_matches_the_documented_values() {
        let table = table();

        for &value in &table[0] {
            assert!((value - core::f64::consts::FRAC_1_SQRT_2 / 2.0).abs() < 1e-15);
        }

        assert!((table[1][0] - 0.5 * (core::f64::consts::PI / 16.0).cos()).abs() < 1e-15);
        assert!((table[2][0] - 0.5 * (2.0 * core::f64::consts::PI / 16.0).cos()).abs() < 1e-15);
    }

    /// §6.2's formula, written out independently of [`evaluate`], so a transposed or
    /// rounded table fails here.
    fn formula(x: usize, u: usize) -> f64 {
        let scale = if u == 0 {
            core::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };

        scale / 2.0 * ((2.0 * x as f64 + 1.0) * u as f64 * core::f64::consts::PI / 16.0).cos()
    }

    /// The table must be `B[x][u] = formula(x, u)` at `TABLE[u][x]`, in double
    /// precision.
    #[test]
    fn table_equals_the_double_precision_formula() {
        let table = table();

        for (u, row) in table.iter().enumerate() {
            for (x, &value) in row.iter().enumerate() {
                assert_eq!(value, formula(x, u), "u = {u}, x = {x}");
            }
        }
    }

    /// Every column of `B` is a unit vector and columns are mutually orthogonal, which
    /// is what makes the forward and inverse transforms of §6.2 inverses.
    #[test]
    fn columns_are_orthonormal() {
        let table = table();

        for left in 0..SIZE {
            for right in 0..SIZE {
                let dot: f64 = (0..SIZE).map(|y| table[left][y] * table[right][y]).sum();
                let expected = if left == right { 1.0 } else { 0.0 };

                assert!(
                    (dot - expected).abs() < 1e-15,
                    "columns {left} and {right} dot to {dot}, expected {expected}"
                );
            }
        }
    }
}
