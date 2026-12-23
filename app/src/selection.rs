//! Selection of the maps to serve.

use std::path::{Path, PathBuf};

use strum::VariantArray;
use thiserror::Error;

use crate::bayestar::{BAYESTAR_BESTFIT_FILE, BAYESTAR_LOOKUP_FILE};
use crate::csfd::CSFD_FILE;

#[derive(Debug, Clone, Copy, PartialEq, Eq, VariantArray)]
pub enum MapName {
    Csfd,
    Bayestar2019,
}

impl MapName {
    fn files(self) -> &'static [&'static str] {
        match self {
            Self::Csfd => &[CSFD_FILE],
            Self::Bayestar2019 => &[BAYESTAR_LOOKUP_FILE, BAYESTAR_BESTFIT_FILE],
        }
    }

    /// Whether any file of the map exists. An incomplete map counts, so that
    /// loading it fails instead of silently leaving the map out.
    fn is_available(self, data_dir: &Path) -> bool {
        self.files().iter().any(|file| data_dir.join(file).exists())
    }
}

#[derive(Debug, PartialEq, Eq, Error)]
#[error("no maps found in {0}")]
pub struct NoneAvailable(PathBuf);

/// Select the maps available in `data_dir`.
pub fn select(data_dir: &Path) -> Result<Vec<MapName>, NoneAvailable> {
    let maps: Vec<_> = MapName::VARIANTS
        .iter()
        .copied()
        .filter(|map| map.is_available(data_dir))
        .collect();
    if maps.is_empty() {
        return Err(NoneAvailable(data_dir.to_owned()));
    }
    Ok(maps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_available_maps() {
        let dir = std::env::temp_dir().join(format!("dustmaps-api-select-{}", std::process::id()));
        std::fs::create_dir(&dir).expect("create fixture");
        assert_eq!(select(&dir), Err(NoneAvailable(dir.clone())));
        std::fs::write(dir.join(BAYESTAR_LOOKUP_FILE), "").expect("write fixture");
        assert_eq!(select(&dir), Ok(vec![MapName::Bayestar2019]));
        std::fs::write(dir.join(CSFD_FILE), "").expect("write fixture");
        assert_eq!(select(&dir), Ok(vec![MapName::Csfd, MapName::Bayestar2019]));
        std::fs::remove_dir_all(dir).expect("remove fixture");
    }
}
