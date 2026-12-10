//! Opens HTTP responses, following redirects by hand so the token only
//! ever goes to the host it was meant for (downloads redirect to signed CDN URLs).

use reqwest::header::{CONTENT_RANGE, LOCATION, RANGE};
use reqwest::{Response, StatusCode, Url};

use crate::error::DownloadError;
use crate::job::Job;

const MAX_REDIRECTS: usize = 8;

/// Where a file really is once redirects are followed.
#[derive(Clone, Debug)]
pub struct Source {
    /// The final URL (often a signed CDN link).
    pub url: Url,
    /// The job's token, kept only when `url` is on the job's own origin.
    pub token: Option<String>,
    /// Full size, when the server serves byte ranges (and so allows parallel pieces).
    pub ranged_size: Option<u64>,
}

/// GET `job.url` from byte `offset` (0 = whole file), after redirects.
pub async fn open(
    http: &reqwest::Client,
    job: &Job,
    offset: u64,
) -> Result<Response, DownloadError> {
    follow(http, job, (offset > 0).then(|| format!("bytes={offset}-"))).await
}

/// Follows `job.url` to the file with a one-byte range request, learning its
/// final URL and whether (and at what size) it can be fetched in pieces.
pub async fn probe(http: &reqwest::Client, job: &Job) -> Result<Source, DownloadError> {
    let response = follow(http, job, Some("bytes=0-0".to_owned())).await?;
    if !response.status().is_success() {
        return Err(status_error(&response));
    }
    let ranged_size = (response.status() == StatusCode::PARTIAL_CONTENT)
        .then(|| total_of(&response))
        .flatten();
    let url = response.url().clone();
    let token = job
        .token
        .clone()
        .filter(|_| Url::parse(&job.url).is_ok_and(|start| start.origin() == url.origin()));
    Ok(Source {
        url,
        token,
        ranged_size,
    })
}

/// GET bytes `start..=end` of `source`. Anything but a 206 is an error; a
/// refusal at this point usually means the signed link expired.
pub async fn piece(
    http: &reqwest::Client,
    source: &Source,
    start: u64,
    end: u64,
) -> Result<Response, DownloadError> {
    let mut request = http
        .get(source.url.clone())
        .header(RANGE, format!("bytes={start}-{end}"));
    if let Some(token) = &source.token {
        request = request.bearer_auth(token);
    }
    let response = request.send().await?;
    match response.status() {
        StatusCode::PARTIAL_CONTENT => Ok(response),
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN | StatusCode::GONE => {
            Err(DownloadError::Expired {
                host: host(&source.url),
            })
        }
        _ => Err(status_error(&response)),
    }
}

async fn follow(
    http: &reqwest::Client,
    job: &Job,
    range: Option<String>,
) -> Result<Response, DownloadError> {
    let mut url = Url::parse(&job.url).map_err(|_| DownloadError::Redirect {
        host: job.url.clone(),
    })?;
    let origin = url.origin();
    for _ in 0..MAX_REDIRECTS {
        let mut request = http.get(url.clone());
        if let Some(range) = &range {
            request = request.header(RANGE, range);
        }
        if let Some(token) = &job.token
            && url.origin() == origin
        {
            request = request.bearer_auth(token);
        }
        let response = request.send().await?;
        if !response.status().is_redirection() {
            return Ok(response);
        }
        let bad = || DownloadError::Redirect { host: host(&url) };
        let location = response
            .headers()
            .get(LOCATION)
            .and_then(|v| v.to_str().ok())
            .ok_or_else(bad)?;
        url = url.join(location).map_err(|_| bad())?;
    }
    Err(DownloadError::Redirect { host: host(&url) })
}

/// The size after the `/` of `Content-Range: bytes 0-0/12345`.
fn total_of(response: &Response) -> Option<u64> {
    response
        .headers()
        .get(CONTENT_RANGE)?
        .to_str()
        .ok()?
        .rsplit_once('/')?
        .1
        .trim()
        .parse()
        .ok()
}

pub fn status_error(response: &Response) -> DownloadError {
    DownloadError::Status {
        status: response.status().as_u16(),
        host: host(response.url()),
    }
}

/// Host for error messages (paths of signed URLs carry secrets).
pub fn host(url: &Url) -> String {
    url.host_str().unwrap_or("?").to_owned()
}
