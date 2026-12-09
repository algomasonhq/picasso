//! Opens the HTTP response, following redirects by hand so the token only
//! ever goes to the host it was meant for (downloads redirect to signed CDN URLs).

use reqwest::header::{LOCATION, RANGE};
use reqwest::{Response, Url};

use crate::error::DownloadError;
use crate::job::Job;

const MAX_REDIRECTS: usize = 8;

/// GET `job.url` from byte `offset` (0 = whole file), after redirects.
pub async fn open(
    http: &reqwest::Client,
    job: &Job,
    offset: u64,
) -> Result<Response, DownloadError> {
    let mut url = Url::parse(&job.url).map_err(|_| DownloadError::Redirect {
        host: job.url.clone(),
    })?;
    let origin = url.origin();
    for _ in 0..MAX_REDIRECTS {
        let mut request = http.get(url.clone());
        if offset > 0 {
            request = request.header(RANGE, format!("bytes={offset}-"));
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

/// Host for error messages (paths of signed URLs carry secrets).
pub fn host(url: &Url) -> String {
    url.host_str().unwrap_or("?").to_owned()
}
