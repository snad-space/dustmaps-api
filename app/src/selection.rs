//! Selection of the maps to serve.

use std::path::{Path, PathBuf};

use strum::{EnumString, VariantArray, VariantNames};
use thiserror::Error;

use crate::bayestar::{BAYESTAR_BESTFIT_FILE, BAYESTAR_LOOKUP_FILE};
use crate::csfd::CSFD_FILE;
use crate::sfd::SFD_FILE;

/// A map, named after its API endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumString, VariantArray, VariantNames)]
#[strum(serialize_all = "lowercase")]
pub enum MapName {
    Csfd,
    Sfd,
    Bayestar2019,
}

impl MapName {
    fn files(self) -> &'static [&'static str] {
        match self {
            Self::Csfd => &[CSFD_FILE],
            Self::Sfd => &[SFD_FILE],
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
pub enum SelectionError {
    #[error("unknown map {0:?} in DUSTMAPS_MAPS, expected a comma-separated list of: {known}", known = <MapName as VariantNames>::VARIANTS.join(", "))]
    Unknown(String),
    #[error("no maps found in {0}")]
    NoneAvailable(PathBuf),
}

/// Parse a comma-separated list of map names; an empty value selects the maps
/// available in `data_dir`.
pub fn select(value: &str, data_dir: &Path) -> Result<Vec<MapName>, SelectionError> {
    if value.trim().is_empty() {
        let maps: Vec<_> = <MapName as VariantArray>::VARIANTS
            .iter()
            .copied()
            .filter(|map| map.is_available(data_dir))
            .collect();
        if maps.is_empty() {
            return Err(SelectionError::NoneAvailable(data_dir.to_owned()));
        }
        return Ok(maps);
    }
    value
        .split(',')
        .map(str::trim)
        .map(|name| {
            name.parse()
                .map_err(|_| SelectionError::Unknown(name.into()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_selects_available_maps() {
        let dir = std::env::temp_dir().join(format!("dustmaps-api-select-{}", std::process::id()));
        std::fs::create_dir(&dir).expect("create fixture");
        assert_eq!(
            select("", &dir),
            Err(SelectionError::NoneAvailable(dir.clone()))
        );
        std::fs::write(dir.join(BAYESTAR_LOOKUP_FILE), "").expect("write fixture");
        assert_eq!(select("", &dir), Ok(vec![MapName::Bayestar2019]));
        std::fs::write(dir.join(CSFD_FILE), "").expect("write fixture");
        assert_eq!(
            select(" ", &dir),
            Ok(vec![MapName::Csfd, MapName::Bayestar2019])
        );
        std::fs::remove_dir_all(dir).expect("remove fixture");
    }

    #[test]
    fn parses_list() {
        let dir = Path::new("unused");
        assert_eq!(select("csfd", dir), Ok(vec![MapName::Csfd]));
        assert_eq!(
            select("bayestar2019, csfd", dir),
            Ok(vec![MapName::Bayestar2019, MapName::Csfd])
        );
    }

    #[test]
    fn rejects_incorrect_values() {
        for value in ["nope", "csfd,nope", "csfd,", ",", "CSFD"] {
            let error = select(value, Path::new("unused")).expect_err("must fail");
            assert!(matches!(&error, SelectionError::Unknown(_)), "{value:?}");
            assert!(error.to_string().contains("csfd, sfd, bayestar2019"));
        }
    }
}
