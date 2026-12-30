//! Generic async TCP server loop shared by both Wyoming services.
//!
//! * Accepts connections up to `max_connections` concurrently (excess connections wait for a
//!   permit up to `request_timeout`, then are dropped).
//! * Each connection runs the service-provided handler future.
//! * On shutdown (SIGINT/SIGTERM in `serve`, or the injected future in `serve_with_shutdown`)
//!   stops accepting, gives in-flight connections `shutdown_grace` to finish, then aborts them.

use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinSet;

pub type BoxFuture = Pin<Box<dyn Future<Output = ()> + Send>>;
pub type ConnectionHandler = Arc<dyn Fn(TcpStream) -> BoxFuture + Send + Sync>;

#[derive(Debug, Clone, Copy)]
pub struct ServerConfig {
    pub max_connections: usize,
    pub request_timeout: Duration,
    pub shutdown_grace: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            max_connections: 4,
            request_timeout: Duration::from_secs(30),
            shutdown_grace: Duration::from_secs(5),
        }
    }
}

/// Resolve `BIND_ADDR` (default `0.0.0.0`) and `PORT` (default `default_port`) into a socket address.
pub fn bind_addr_from_env(default_port: u16) -> Result<SocketAddr, String> {
    let host = crate::config::env_string("BIND_ADDR", "0.0.0.0");
    let port: u16 = crate::config::env_parse("PORT", default_port)?;
    let addr_text = format!("{host}:{port}");
    addr_text
        .parse::<SocketAddr>()
        .map_err(|_| format!("invalid BIND_ADDR/PORT combination: {addr_text:?}"))
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut term = match signal(SignalKind::terminate()) {
            Ok(s) => s,
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
                return;
            }
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = term.recv() => {},
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Run the accept loop until SIGINT/SIGTERM; returns after draining connections.
pub async fn serve(
    listener: TcpListener,
    cfg: ServerConfig,
    handler: ConnectionHandler,
) -> std::io::Result<()> {
    serve_with_shutdown(listener, cfg, handler, shutdown_signal()).await
}

/// Same as [`serve`] with an injectable shutdown future (used by tests).
pub async fn serve_with_shutdown(
    listener: TcpListener,
    cfg: ServerConfig,
    handler: ConnectionHandler,
    shutdown: impl Future<Output = ()>,
) -> std::io::Result<()> {
    let sem = Arc::new(tokio::sync::Semaphore::new(cfg.max_connections.max(1)));
    let mut tasks: JoinSet<()> = JoinSet::new();
    let mut shutting_down = false;
    let deadline = tokio::time::Instant::now() + cfg.shutdown_grace;
    tokio::pin!(shutdown);

    loop {
        if shutting_down && tasks.is_empty() {
            break;
        }
        let accept = listener.accept();
        tokio::pin!(accept);

        tokio::select! {
            biased;
            _ = &mut shutdown, if !shutting_down => {
                log::info!("shutdown requested, stopping accept loop");
                shutting_down = true;
            }
            res = &mut accept, if !shutting_down => {
                match res {
                    Ok((stream, peer)) => {
                        let handler = handler.clone();
                        let sem = sem.clone();
                        let timeout = cfg.request_timeout;
                        tasks.spawn(async move {
                            match tokio::time::timeout(timeout, sem.acquire_owned()).await {
                                Ok(Ok(_permit)) => {
                                    log::debug!("accepted connection from {peer}");
                                    handler(stream).await;
                                    log::debug!("connection from {peer} closed");
                                }
                                Ok(Err(_)) => {}
                                Err(_) => {
                                    log::debug!("dropping connection from {peer}: server at capacity");
                                }
                            }
                        });
                    }
                    Err(e) => {
                        log::warn!("accept failed: {e}");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }
            }
            joined = tasks.join_next(), if !tasks.is_empty() => {
                if let Some(Err(e)) = joined
                    && !e.is_cancelled()
                {
                    log::warn!("connection task failed: {e}");
                }
            }
            _ = tokio::time::sleep_until(deadline), if shutting_down => {
                log::warn!("shutdown grace period elapsed with {} active connection(s)", tasks.len());
                break;
            }
        }
    }

    drop(listener);
    if !tasks.is_empty() {
        tasks.abort_all();
        while tasks.join_next().await.is_some() {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn serves_and_stops_on_shutdown_future() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler: ConnectionHandler = Arc::new(|mut stream| {
            Box::pin(async move {
                let mut buf = [0u8; 16];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let _ = stream.write_all(&buf[..n]).await;
            })
        });
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let cfg = ServerConfig {
            shutdown_grace: Duration::from_millis(500),
            ..Default::default()
        };
        let server = tokio::spawn(serve_with_shutdown(listener, cfg, handler, async move {
            let _ = rx.await;
        }));
        let mut client = TcpStream::connect(addr).await.unwrap();
        client.write_all(b"ping").await.unwrap();
        let mut buf = [0u8; 4];
        client.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"ping");
        drop(client);
        let _ = tx.send(());
        let res = tokio::time::timeout(Duration::from_secs(5), server).await;
        assert!(res.is_ok(), "server did not shut down");
    }

    #[tokio::test]
    async fn aborts_hung_connection_after_grace() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler: ConnectionHandler =
            Arc::new(|_stream| Box::pin(async move { futures_pending().await }));
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let cfg = ServerConfig {
            shutdown_grace: Duration::from_millis(200),
            ..Default::default()
        };
        let server = tokio::spawn(serve_with_shutdown(listener, cfg, handler, async move {
            let _ = rx.await;
        }));
        let _client = TcpStream::connect(addr).await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        let _ = tx.send(());
        let res = tokio::time::timeout(Duration::from_secs(2), server).await;
        assert!(res.is_ok(), "server did not abort hung connection");
    }

    async fn futures_pending() {
        std::future::pending::<()>().await
    }

    #[tokio::test]
    async fn connection_limit_is_enforced() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler: ConnectionHandler = Arc::new(|mut stream| {
            Box::pin(async move {
                let mut buf = [0u8; 4];
                let _ = stream.read_exact(&mut buf).await;
                let _ = stream.write_all(b"done").await;
            })
        });
        let (_tx, rx) = tokio::sync::oneshot::channel::<()>();
        let cfg = ServerConfig {
            max_connections: 1,
            request_timeout: Duration::from_millis(200),
            shutdown_grace: Duration::from_millis(100),
        };
        let server = tokio::spawn(serve_with_shutdown(listener, cfg, handler, async move {
            let _ = rx.await;
        }));
        let mut c1 = TcpStream::connect(addr).await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        // Second connection cannot get a permit within request_timeout and is dropped.
        let mut c2 = TcpStream::connect(addr).await.unwrap();
        tokio::time::sleep(Duration::from_millis(400)).await;
        let mut buf = [0u8; 4];
        let n = c2.read(&mut buf).await.unwrap_or(0);
        assert_eq!(n, 0, "second connection should have been closed");
        c1.write_all(b"ping").await.unwrap();
        let mut out = [0u8; 4];
        c1.read_exact(&mut out).await.unwrap();
        assert_eq!(&out, b"done");
        server.abort();
    }
}
