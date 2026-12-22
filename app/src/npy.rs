//! Memory-mapped `f32` NPY arrays shared by the 2D map readers.

use std::{
    fs::File,
    marker::PhantomData,
    path::{Path, PathBuf},
};

use memmap2::{Advice, Mmap};
use ndarray::{ArrayView, Dimension};
use ndarray_npy::ViewNpyExt;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum NpyError {
    #[error("failed to open {path}: {source}")]
    Open {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to mmap {path}: {source}")]
    Mmap {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid NPY {path}: {source}")]
    Invalid {
        path: PathBuf,
        #[source]
        source: ndarray_npy::ViewNpyError,
    },
    #[error("NPY {path} has shape {actual:?}, expected {expected:?}")]
    WrongShape {
        path: PathBuf,
        actual: Vec<usize>,
        expected: Vec<usize>,
    },
}

#[derive(Debug)]
pub struct MappedNpy<D> {
    mmap: Mmap,
    path: PathBuf,
    dimension: PhantomData<D>,
}

impl<D: Dimension> MappedNpy<D> {
    /// Memory-map an NPY file and validate its dtype and shape.
    pub fn open(path: impl AsRef<Path>, expected: D) -> Result<Self, NpyError> {
        let path = path.as_ref().to_owned();
        let file = File::open(&path).map_err(|source| NpyError::Open {
            path: path.clone(),
            source,
        })?;
        // The map files are read-only and never modified while the server runs.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|source| NpyError::Mmap {
            path: path.clone(),
            source,
        })?;
        // Queries land on scattered pixel offsets, so sequential readahead
        // would waste I/O and page-cache space.
        if let Err(source) = mmap.advise(Advice::Random) {
            tracing::warn!(path = %path.display(), %source, "madvise(MADV_RANDOM) failed");
        }
        let npy = Self {
            mmap,
            path,
            dimension: PhantomData,
        };
        let actual = npy.view()?.raw_dim();
        if actual != expected {
            return Err(NpyError::WrongShape {
                path: npy.path,
                actual: actual.slice().to_vec(),
                expected: expected.slice().to_vec(),
            });
        }
        Ok(npy)
    }

    pub fn view(&self) -> Result<ArrayView<'_, f32, D>, NpyError> {
        ArrayView::view_npy(&self.mmap).map_err(|source| NpyError::Invalid {
            path: self.path.clone(),
            source,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Ix1, array};

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "dustmaps-api-npy-{name}-{}.npy",
            std::process::id()
        ))
    }

    #[test]
    fn open_reads_matching_array() {
        let path = temp_path("valid");
        ndarray_npy::write_npy(&path, &array![1.0_f32, 2.0]).expect("write fixture");
        let npy = MappedNpy::open(&path, Ix1(2)).expect("valid map");
        assert_eq!(npy.view().expect("valid view"), array![1.0_f32, 2.0]);
        std::fs::remove_file(path).expect("remove fixture");
    }

    #[test]
    fn open_rejects_wrong_dtype() {
        let path = temp_path("dtype");
        ndarray_npy::write_npy(&path, &array![1.0_f64, 2.0]).expect("write fixture");
        let error = MappedNpy::open(&path, Ix1(2)).expect_err("wrong dtype must fail");
        assert!(matches!(&error, NpyError::Invalid { .. }));
        std::fs::remove_file(path).expect("remove fixture");
    }

    #[test]
    fn open_reports_missing_file() {
        let error =
            MappedNpy::open(temp_path("missing"), Ix1(2)).expect_err("missing file must fail");
        assert!(matches!(&error, NpyError::Open { .. }));
    }
}
