//! Downloader against a local server: resume, corruption, redirects, tokens.

mod server;

use picasso_domain::Sha256;
use picasso_downloader::{DownloadError, Downloader, Job, part_path};
use server::{Options, Seen, Server};
use sha2::Digest;

fn body() -> Vec<u8> {
    (0..300_000u32).flat_map(u32::to_le_bytes).collect()
}

fn sha(bytes: &[u8]) -> Sha256 {
    Sha256::parse(&hex::encode(sha2::Sha256::digest(bytes))).unwrap()
}

fn job(url: String, dir: &tempfile::TempDir, sha256: Option<Sha256>) -> Job {
    Job {
        url,
        token: Some("secret".into()),
        dest: dir.path().join("models").join("a.safetensors"),
        sha256,
    }
}

#[tokio::test]
async fn downloads_and_verifies() {
    let body = body();
    let server = Server::start(body.clone(), Options::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let job = job(server.url("/file"), &dir, Some(sha(&body)));
    let mut last = None;

    let path = Downloader::new()
        .unwrap()
        .download(&job, |p| last = Some(p))
        .await
        .unwrap();

    assert_eq!(std::fs::read(&path).unwrap(), body);
    assert!(!part_path(&job.dest).exists());
    let last = last.unwrap();
    assert_eq!(
        (last.done, last.total),
        (body.len() as u64, Some(body.len() as u64))
    );
}

#[tokio::test]
async fn interrupted_download_resumes_with_range() {
    let body = body();
    let server = Server::start(
        body.clone(),
        Options {
            cut_after: Some(400_000),
            ..Options::default()
        },
    )
    .await;
    let dir = tempfile::tempdir().unwrap();
    let job = job(server.url("/file"), &dir, Some(sha(&body)));
    let downloader = Downloader::new().unwrap();

    // One call: the dropped connection is retried from where it stopped.
    let path = downloader.download(&job, |_| {}).await.unwrap();
    assert_eq!(std::fs::read(path).unwrap(), body);
    let seen = server.seen();
    assert_eq!(seen.len(), 2);
    // The cut can reach the client before every sent byte is read.
    let from: u64 = seen[1].range.as_deref().unwrap()["bytes=".len()..]
        .trim_end_matches('-')
        .parse()
        .unwrap();
    assert!(from > 0 && from <= 400_000, "{from}");
}

#[tokio::test]
async fn restarts_when_server_ignores_range() {
    let body = body();
    let options = Options {
        cut_after: Some(100_000),
        ignore_range: true,
    };
    let server = Server::start(body.clone(), options).await;
    let dir = tempfile::tempdir().unwrap();
    let job = job(server.url("/file"), &dir, Some(sha(&body)));
    let downloader = Downloader::new().unwrap();

    let path = downloader.download(&job, |_| {}).await.unwrap();
    assert_eq!(std::fs::read(path).unwrap(), body);
}

#[tokio::test]
async fn corrupt_file_is_deleted_and_reported() {
    let server = Server::start(body(), Options::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let job = job(server.url("/file"), &dir, Some(sha(b"something else")));

    let err = Downloader::new()
        .unwrap()
        .download(&job, |_| {})
        .await
        .unwrap_err();

    assert!(matches!(err, DownloadError::HashMismatch { .. }), "{err}");
    assert!(!part_path(&job.dest).exists());
    assert!(!job.dest.exists());
}

#[tokio::test]
async fn token_is_not_sent_to_redirect_target_on_another_host() {
    let body = body();
    let server = Server::start(body.clone(), Options::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let job = job(server.url("/away"), &dir, Some(sha(&body)));

    Downloader::new()
        .unwrap()
        .download(&job, |_| {})
        .await
        .unwrap();

    let seen = server.seen();
    assert_eq!(
        seen[0],
        Seen {
            path: "/away".into(),
            range: None,
            auth: true
        }
    );
    assert_eq!(
        seen[1],
        Seen {
            path: "/file".into(),
            range: None,
            auth: false
        }
    );
}

#[tokio::test]
async fn refusal_says_a_token_is_needed() {
    let server = Server::start(body(), Options::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let job = job(server.url("/private"), &dir, None);

    let err = Downloader::new()
        .unwrap()
        .download(&job, |_| {})
        .await
        .unwrap_err();

    assert!(err.needs_token(), "{err}");
    assert_eq!(err.to_string(), "127.0.0.1 answered HTTP 403");
}

#[tokio::test]
async fn corrupt_resumed_part_restarts_from_scratch() {
    let body = body();
    let server = Server::start(body.clone(), Options::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let job = job(server.url("/file"), &dir, Some(sha(&body)));
    std::fs::create_dir_all(job.dest.parent().unwrap()).unwrap();
    std::fs::write(part_path(&job.dest), vec![0xAB; 50_000]).unwrap();

    let path = Downloader::new()
        .unwrap()
        .download(&job, |_| {})
        .await
        .unwrap();

    assert_eq!(std::fs::read(path).unwrap(), body);
    let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();
    assert_eq!(ranges, [Some("bytes=50000-".to_owned()), None]);
}
