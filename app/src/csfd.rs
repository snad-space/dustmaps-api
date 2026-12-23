//! Memory-mapped reader for the CSFD E(B-V) map.

use std::{path::Path, sync::Arc};

use ndarray::Ix1;
use thiserror::Error;

use crate::geometry::icrs_to_ring_pixel;
use crate::npy::{MappedNpy, NpyError};

pub const CSFD_FILE: &str = "csfd_ebv.npy";
pub const CSFD_NSIDE: u32 = 2048;
pub const CSFD_NPIX: usize = 12 * (CSFD_NSIDE as usize).pow(2);

#[derive(Debug, Error)]
pub enum CsfdError {
    #[error(transparent)]
    Npy(#[from] NpyError),
    #[error("CSFD pixel {0} is out of range")]
    PixelOutOfRange(u64),
}

#[derive(Debug)]
pub struct CsfdMap {
    npy: MappedNpy<Ix1>,
}

impl CsfdMap {
    /// Open and validate a memory-mapped CSFD NPY file.
    pub fn open(path: impl AsRef<Path>) -> Result<Arc<Self>, CsfdError> {
        let npy = MappedNpy::open(path, Ix1(CSFD_NPIX))?;
        Ok(Arc::new(Self { npy }))
    }

    pub fn query(&self, ra_deg: f64, dec_deg: f64) -> Result<f32, CsfdError> {
        let pixel = icrs_to_ring_pixel(CSFD_NSIDE, ra_deg, dec_deg);
        self.npy
            .view()?
            .get(pixel as usize)
            .copied()
            .ok_or(CsfdError::PixelOutOfRange(pixel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn open_rejects_wrong_shape_with_typed_error() {
        let path =
            std::env::temp_dir().join(format!("dustmaps-api-csfd-test-{}.npy", std::process::id()));
        ndarray_npy::write_npy(&path, &array![1.0_f32, 2.0]).expect("write fixture");

        let error = CsfdMap::open(&path).expect_err("wrong shape must fail");
        assert!(matches!(
            &error,
            CsfdError::Npy(NpyError::WrongShape { actual, expected, .. })
                if actual == &[2] && expected == &[CSFD_NPIX]
        ));
        std::fs::remove_file(path).expect("remove fixture");
    }
}
