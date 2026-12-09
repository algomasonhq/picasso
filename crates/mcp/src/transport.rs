//! Running the server: stdio for clients that start Picasso themselves,
//! streamable HTTP for clients that connect to a running one.

use std::net::SocketAddr;
use std::sync::Arc;

use picasso_service::Service;
use rmcp::ServiceExt;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};

use crate::server::PicassoMcp;

/// Serves one client on stdin/stdout until it disconnects.
pub async fn serve_stdio(service: Arc<Service>) -> anyhow::Result<()> {
    let running = PicassoMcp::new(service)
        .serve(rmcp::transport::stdio())
        .await?;
    running.waiting().await?;
    Ok(())
}

/// Serves clients at `http://<addr>/mcp` until the returned future is
/// dropped, which also ends the sessions. Each client gets its own session
/// (and last recipe); all share the GPU and its loaded model.
pub async fn serve_http(service: Arc<Service>, addr: SocketAddr) -> anyhow::Result<()> {
    let config = StreamableHttpServerConfig::default();
    let _end_sessions = config.cancellation_token.clone().drop_guard();
    let mcp = StreamableHttpService::new(
        move || Ok(PicassoMcp::new(service.clone())),
        Arc::new(LocalSessionManager::default()),
        config,
    );
    let router = axum::Router::new().route_service("/mcp", mcp);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("MCP server: http://{}/mcp", listener.local_addr()?);
    axum::serve(listener, router).await?;
    Ok(())
}
