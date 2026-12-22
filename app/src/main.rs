use std::{
    env,
    error::Error,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
};

use app::AppState;
use selection::MapName;
use tracing_subscriber::{EnvFilter, fmt, layer::SubscriberExt, util::SubscriberInitExt};

mod app;
mod bayestar;
mod csfd;
pub mod geometry;
mod npy;
mod selection;
mod sfd;

const DEFAULT_LISTEN_ADDR: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 80);

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("dustmaps_api=info,tower_http=info"));
    tracing_subscriber::registry()
        .with(filter)
        .with(fmt::layer())
        .init();
}

fn load_maps(maps: &[MapName], data_dir: &Path) -> Result<AppState, Box<dyn Error>> {
    let mut state = AppState::default();
    for map in maps {
        match map {
            MapName::Csfd => {
                state.csfd = Some(csfd::CsfdMap::open(data_dir.join(csfd::CSFD_FILE))?);
            }
            MapName::Sfd => {
                state.sfd = Some(sfd::SfdMap::open(data_dir.join(sfd::SFD_FILE))?);
            }
            MapName::Bayestar2019 => {
                state.bayestar = Some(bayestar::BayestarMap::open(
                    data_dir.join(bayestar::BAYESTAR_LOOKUP_FILE),
                    data_dir.join(bayestar::BAYESTAR_BESTFIT_FILE),
                )?);
            }
        }
    }
    Ok(state)
}

#[tokio::main]
async fn main() {
    init_tracing();

    let data_dir = env::var_os("DUSTMAPS_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/data"));
    let maps = env::var_os("DUSTMAPS_MAPS").unwrap_or_default();
    let maps = selection::select(&maps.to_string_lossy(), &data_dir).unwrap_or_else(|error| {
        eprintln!("failed to select maps: {error}");
        std::process::exit(1);
    });
    let state = load_maps(&maps, &data_dir).unwrap_or_else(|error| {
        eprintln!("failed to load maps: {error}");
        std::process::exit(1);
    });

    let listen_addr = env::var("DUSTMAPS_LISTEN_ADDR")
        .map(|value| {
            value.parse().unwrap_or_else(|error| {
                eprintln!("invalid DUSTMAPS_LISTEN_ADDR {value:?}: {error}");
                std::process::exit(1);
            })
        })
        .unwrap_or(DEFAULT_LISTEN_ADDR);

    let listener = tokio::net::TcpListener::bind(listen_addr)
        .await
        .unwrap_or_else(|error| {
            eprintln!("failed to bind {listen_addr}: {error}");
            std::process::exit(1);
        });
    tracing::info!(address = %listen_addr, ?maps, "dustmaps API listening");

    axum::serve(listener, app::router_with_state(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("server failed");
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    tokio::select! {
        _ = ctrl_c => tracing::info!("received Ctrl+C"),
        _ = terminate => tracing::info!("received SIGTERM"),
    }
}
