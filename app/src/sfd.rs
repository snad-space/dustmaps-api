//! Memory-mapped reader for the SFD E(B-V) map.
//!
//! The map is a pair of Lambert zenithal equal-area (ZEA) images, one per
//! Galactic hemisphere, sampled with bilinear interpolation.

use std::{path::Path, sync::Arc};

use ndarray::{ArrayView2, Axis, Ix3};

use crate::geometry::{Galactic, icrs_to_galactic};
use crate::npy::{MappedNpy, NpyError};

pub const SFD_FILE: &str = "sfd_ebv.npy";
/// Side of each hemisphere image, in pixels.
pub const SFD_SIZE: usize = 4096;
// Hemisphere images in storage order.
const NORTH: usize = 0;
const SOUTH: usize = 1;
/// Pixels from the pole to the Galactic equator (`LAM_SCAL` in the FITS header).
const SCALE: f64 = 2048.0;
/// Zero-based pixel coordinate of the pole (`CRPIX - 1` in the FITS header).
const POLE_PIXEL: f64 = 2047.5;

#[derive(Debug)]
pub struct SfdMap {
    npy: MappedNpy<Ix3>,
}

impl SfdMap {
    /// Open and validate a memory-mapped SFD NPY file.
    pub fn open(path: impl AsRef<Path>) -> Result<Arc<Self>, NpyError> {
        let npy = MappedNpy::open(path, Ix3(2, SFD_SIZE, SFD_SIZE))?;
        Ok(Arc::new(Self { npy }))
    }

    pub fn query(&self, ra_deg: f64, dec_deg: f64) -> Result<f32, NpyError> {
        let (hemisphere, x, y) = galactic_to_pixel(icrs_to_galactic(ra_deg, dec_deg));
        let view = self.npy.view()?;
        Ok(bilinear(view.index_axis(Axis(0), hemisphere), x, y))
    }
}

/// Project onto a hemisphere image, returning `(hemisphere, x, y)` with
/// zero-based pixel coordinates.
fn galactic_to_pixel(galactic: Galactic) -> (usize, f64, f64) {
    let (hemisphere, sign) = if galactic.b_deg >= 0.0 {
        (NORTH, 1.0)
    } else {
        (SOUTH, -1.0)
    };
    // sqrt(1 - sin|b|), written to stay accurate near the poles.
    let half_colatitude = f64::to_radians(90.0 - f64::abs(galactic.b_deg)) / 2.0;
    let radius = SCALE * std::f64::consts::SQRT_2 * f64::sin(half_colatitude);
    let (sin_l, cos_l) = f64::sin_cos(f64::to_radians(galactic.l_deg));
    (
        hemisphere,
        POLE_PIXEL + radius * cos_l,
        POLE_PIXEL - sign * radius * sin_l,
    )
}

/// Bilinear interpolation, clamping positions outside the image to its edge.
fn bilinear(image: ArrayView2<'_, f32>, x: f64, y: f64) -> f32 {
    let (rows, cols) = image.dim();
    let (x0, x1, tx) = interpolation_nodes(x, cols);
    let (y0, y1, ty) = interpolation_nodes(y, rows);
    let at = |row: usize, col: usize| f64::from(image[[row, col]]);
    let lower = at(y0, x0) * (1.0 - tx) + at(y0, x1) * tx;
    let upper = at(y1, x0) * (1.0 - tx) + at(y1, x1) * tx;
    (lower * (1.0 - ty) + upper * ty) as f32
}

fn interpolation_nodes(position: f64, size: usize) -> (usize, usize, f64) {
    let last = size - 1;
    let position = position.clamp(0.0, last as f64);
    let lower = position.floor() as usize;
    (lower, usize::min(lower + 1, last), position - lower as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array3, array};

    #[test]
    fn projection_matches_fits_header_orientation() {
        let cases = [
            (0.0, 90.0, NORTH, 2047.5, 2047.5),
            (0.0, 0.0, NORTH, 4095.5, 2047.5),
            (90.0, 0.0, NORTH, 2047.5, -0.5),
            (123.0, -90.0, SOUTH, 2047.5, 2047.5),
            (180.0, -1e-12, SOUTH, -0.5, 2047.5),
            (90.0, -1e-12, SOUTH, 2047.5, 4095.5),
        ];
        for (l_deg, b_deg, hemisphere, x, y) in cases {
            let actual = galactic_to_pixel(Galactic { l_deg, b_deg });
            assert_eq!(actual.0, hemisphere, "l={l_deg} b={b_deg}");
            assert!(f64::abs(actual.1 - x) < 1e-9, "l={l_deg} b={b_deg}");
            assert!(f64::abs(actual.2 - y) < 1e-9, "l={l_deg} b={b_deg}");
        }
    }

    #[test]
    fn bilinear_interpolates_and_clamps() {
        let image = array![[0.0_f32, 1.0], [2.0, 3.0]];
        assert_eq!(bilinear(image.view(), 0.5, 0.0), 0.5);
        assert_eq!(bilinear(image.view(), 0.0, 0.5), 1.0);
        assert_eq!(bilinear(image.view(), 0.5, 0.5), 1.5);
        assert_eq!(bilinear(image.view(), -0.5, -0.5), 0.0);
        assert_eq!(bilinear(image.view(), 1.5, 1.5), 3.0);
    }

    #[test]
    fn open_rejects_wrong_shape_with_typed_error() {
        let path =
            std::env::temp_dir().join(format!("dustmaps-api-sfd-test-{}.npy", std::process::id()));
        ndarray_npy::write_npy(&path, &Array3::<f32>::zeros((2, 3, 3))).expect("write fixture");

        let error = SfdMap::open(&path).expect_err("wrong shape must fail");
        assert!(matches!(&error, NpyError::WrongShape { actual, .. } if actual == &[2, 3, 3]));
        std::fs::remove_file(path).expect("remove fixture");
    }
}
