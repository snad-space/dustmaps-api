use std::sync::Arc;

use axum::{
    Router,
    extract::{Query, State},
    http::StatusCode,
    response::{Html, Json},
    routing::get,
};
use serde::{Deserialize, Serialize};
use tower_http::trace::TraceLayer;

use crate::bayestar::BayestarMap;
use crate::csfd::CsfdMap;
use crate::sfd::SfdMap;

const INDEX_HTML: &str = include_str!("assets/index.html");
const HELP_HTML: &str = include_str!("assets/help.html");

#[derive(Clone, Default)]
pub struct AppState {
    pub csfd: Option<Arc<CsfdMap>>,
    pub sfd: Option<Arc<SfdMap>>,
    pub bayestar: Option<Arc<BayestarMap>>,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[allow(dead_code)]
pub fn router() -> Router {
    router_with_state(AppState::default())
}

#[allow(dead_code)]
pub fn router_with_csfd(csfd: Arc<CsfdMap>) -> Router {
    router_with_state(AppState {
        csfd: Some(csfd),
        ..AppState::default()
    })
}

/// Build the router; endpoints of maps that are `None` answer with HTTP 503.
pub fn router_with_state(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/help", get(help))
        .route("/api/v1/health", get(health))
        .route("/api/v1/csfd", get(csfd))
        .route("/api/v1/sfd", get(sfd))
        .route("/api/v1/bayestar2019", get(bayestar2019))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn help() -> Html<&'static str> {
    Html(HELP_HTML)
}

async fn health(State(_state): State<AppState>) -> (StatusCode, Json<HealthResponse>) {
    (StatusCode::OK, Json(HealthResponse { status: "ok" }))
}

#[derive(Debug, Deserialize)]
struct PositionQuery {
    ra: f64,
    dec: f64,
}

#[derive(Debug, Deserialize)]
struct BayestarQuery {
    ra: f64,
    dec: f64,
    distance: f64,
}

#[derive(Debug, Serialize)]
struct EbvResponse {
    ebv: Option<f32>,
}

#[derive(Debug, Serialize)]
struct ErrorResponse {
    error: String,
}

fn validate_coordinates(ra: f64, dec: f64) -> Result<(), (StatusCode, Json<ErrorResponse>)> {
    if !f64::is_finite(ra) || !f64::is_finite(dec) || f64::abs(dec) > 90.0 {
        return Err(bad_request(
            "ra and dec must be finite, with -90 <= dec <= 90",
        ));
    }
    Ok(())
}

async fn csfd(
    State(state): State<AppState>,
    Query(query): Query<PositionQuery>,
) -> Result<Json<EbvResponse>, (StatusCode, Json<ErrorResponse>)> {
    query_2d("CSFD", state.csfd, query, |map, ra, dec| map.query(ra, dec)).await
}

async fn sfd(
    State(state): State<AppState>,
    Query(query): Query<PositionQuery>,
) -> Result<Json<EbvResponse>, (StatusCode, Json<ErrorResponse>)> {
    query_2d("SFD", state.sfd, query, |map, ra, dec| map.query(ra, dec)).await
}

/// Validate a position and look it up in a 2D map on the blocking pool.
async fn query_2d<M, E>(
    name: &str,
    map: Option<Arc<M>>,
    PositionQuery { ra, dec }: PositionQuery,
    lookup: fn(&M, f64, f64) -> Result<f32, E>,
) -> Result<Json<EbvResponse>, (StatusCode, Json<ErrorResponse>)>
where
    M: Send + Sync + 'static,
    E: std::error::Error + Send + 'static,
{
    validate_coordinates(ra, dec)?;
    let Some(map) = map else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse {
                error: format!("{name} map is not configured"),
            }),
        ));
    };
    let ebv = tokio::task::spawn_blocking(move || lookup(&map, ra, dec))
        .await
        .map_err(internal_error)?
        .map_err(internal_error)?;
    Ok(Json(EbvResponse { ebv: Some(ebv) }))
}

fn internal_error(error: impl std::error::Error) -> (StatusCode, Json<ErrorResponse>) {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(ErrorResponse {
            error: error.to_string(),
        }),
    )
}

async fn bayestar2019(
    State(state): State<AppState>,
    Query(query): Query<BayestarQuery>,
) -> Result<Json<EbvResponse>, (StatusCode, Json<ErrorResponse>)> {
    validate_coordinates(query.ra, query.dec)?;
    if !f64::is_finite(query.distance) || query.distance <= 0.0 {
        return Err(bad_request(
            "ra and dec must be finite, -90 <= dec <= 90, and distance must be positive",
        ));
    }
    let Some(map) = state.bayestar else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse {
                error: "Bayestar map is not configured".into(),
            }),
        ));
    };
    let result =
        tokio::task::spawn_blocking(move || map.query(query.ra, query.dec, query.distance))
            .await
            .map_err(|error| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: error.to_string(),
                    }),
                )
            })?
            .map_err(|error| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: error.to_string(),
                    }),
                )
            })?;
    Ok(Json(EbvResponse { ebv: result }))
}

fn bad_request(error: impl Into<String>) -> (StatusCode, Json<ErrorResponse>) {
    (
        StatusCode::BAD_REQUEST,
        Json(ErrorResponse {
            error: error.into(),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    #[tokio::test]
    async fn index_returns_html() {
        let response = router()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("request succeeds");

        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            response.headers()["content-type"]
                .to_str()
                .unwrap()
                .starts_with("text/html")
        );
    }

    #[tokio::test]
    async fn help_returns_html() {
        let response = router()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/help")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("request succeeds");

        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            response.headers()["content-type"]
                .to_str()
                .unwrap()
                .starts_with("text/html")
        );
    }

    #[tokio::test]
    async fn health_returns_ok_json() {
        let response = router()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/v1/health")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("request succeeds");

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "application/json");
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            r#"{"status":"ok"}"#
        );
    }

    #[tokio::test]
    async fn csfd_rejects_invalid_declination() {
        let response = router()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/v1/csfd?ra=0&dec=91")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("request succeeds");

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn csfd_reports_unconfigured_map() {
        let response = router()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/v1/csfd?ra=0&dec=0")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("request succeeds");

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn sfd_rejects_invalid_declination() {
        let response = router()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/v1/sfd?ra=0&dec=91")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("request succeeds");

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn sfd_reports_unconfigured_map() {
        let response = router()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/v1/sfd?ra=0&dec=0")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("request succeeds");

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn bayestar_rejects_non_positive_distance() {
        let response = router()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/v1/bayestar2019?ra=0&dec=0&distance=0")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("request succeeds");

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}
