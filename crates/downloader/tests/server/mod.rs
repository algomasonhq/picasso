//! A tiny HTTP/1.1 server for download tests.
//!
//! - `/file` serves `body`, honouring `Range: bytes=N-` unless `ignore_range`;
//!   the first response is cut after `cut_after` bytes if set.
//! - anything else answers 403.
//! - `/away` redirects to `/file` on another origin (`localhost` vs `127.0.0.1`).

use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seen {
    pub path: String,
    pub range: Option<String>,
    pub auth: bool,
}

#[derive(Default)]
pub struct Options {
    pub cut_after: Option<usize>,
    pub ignore_range: bool,
}

pub struct Server {
    pub port: u16,
    pub seen: Arc<Mutex<Vec<Seen>>>,
}

impl Server {
    pub async fn start(body: Vec<u8>, options: Options) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(State {
            body,
            options,
            seen: seen.clone(),
            cut_done: Mutex::new(false),
            port,
        });
        tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                tokio::spawn(handle(stream, state.clone()));
            }
        });
        Self { port, seen }
    }

    pub fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    pub fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

struct State {
    body: Vec<u8>,
    options: Options,
    seen: Arc<Mutex<Vec<Seen>>>,
    cut_done: Mutex<bool>,
    port: u16,
}

async fn handle(mut stream: TcpStream, state: Arc<State>) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = stream.read(&mut chunk).await.unwrap();
        if n == 0 {
            return;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let head = String::from_utf8_lossy(&buf).to_string();
    let path = head.split_whitespace().nth(1).unwrap_or("/").to_owned();
    let header = |name: &str| {
        head.lines()
            .find_map(|l| {
                l.split_once(':')
                    .filter(|(k, _)| k.eq_ignore_ascii_case(name))
            })
            .map(|(_, v)| v.trim().to_owned())
    };
    let range = header("range");
    state.seen.lock().unwrap().push(Seen {
        path: path.clone(),
        range: range.clone(),
        auth: header("authorization").is_some(),
    });

    if path == "/away" {
        let location = format!("http://localhost:{}/file", state.port);
        let reply = format!(
            "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(reply.as_bytes()).await;
        return;
    }

    if path != "/file" {
        let _ = stream
            .write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await;
        return;
    }

    let start = range.filter(|_| !state.options.ignore_range).and_then(|r| {
        r.strip_prefix("bytes=")?
            .strip_suffix('-')?
            .parse::<usize>()
            .ok()
    });
    let total = state.body.len();
    let (status, from) = match start {
        Some(s) => ("206 Partial Content", s),
        None => ("200 OK", 0),
    };
    let slice = &state.body[from..];
    let mut reply = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n",
        slice.len()
    );
    if start.is_some() {
        let _ = write!(
            reply,
            "Content-Range: bytes {from}-{}/{total}\r\n",
            total - 1
        );
    }
    reply += "\r\n";
    let _ = stream.write_all(reply.as_bytes()).await;

    let cut = {
        let mut done = state.cut_done.lock().unwrap();
        let cut = state.options.cut_after.filter(|_| !*done);
        *done = true;
        cut
    };
    let send = cut.map_or(slice, |n| &slice[..n.min(slice.len())]);
    let _ = stream.write_all(send).await;
    let _ = stream.shutdown().await;
}
