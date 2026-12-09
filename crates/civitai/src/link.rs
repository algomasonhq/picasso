//! Civitai image links → image id.

/// Domains that serve Civitai image pages; all use the same image ids.
const HOSTS: &[&str] = &["civitai.com", "civitai.red", "civitai.green"];

/// A parsed Civitai image link.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageLink {
    /// The site the link pointed at, e.g. `civitai.red`.
    pub host: String,
    /// The image id.
    pub image_id: u64,
}

/// Text that is not a Civitai image link.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("not a Civitai image link: \"{0}\" (expected https://civitai.com/images/<id>)")]
pub struct LinkError(pub String);

/// Parses links like `https://civitai.red/images/123456?foo`.
pub fn parse_image_link(text: &str) -> Result<ImageLink, LinkError> {
    let err = || LinkError(text.to_owned());
    let trimmed = text.trim();
    let rest = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    let rest = rest.strip_prefix("www.").unwrap_or(rest);
    let (host, path) = rest.split_once('/').ok_or_else(err)?;
    if !HOSTS.contains(&host) {
        return Err(err());
    }
    let id_part = path.strip_prefix("images/").ok_or_else(err)?;
    let digits: String = id_part.chars().take_while(char::is_ascii_digit).collect();
    let image_id = digits.parse().map_err(|_| err())?;
    Ok(ImageLink {
        host: host.to_owned(),
        image_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_all_civitai_domains() {
        for (url, host) in [
            ("https://civitai.red/images/123456", "civitai.red"),
            ("http://www.civitai.com/images/123456/", "civitai.com"),
            ("civitai.green/images/123456?postId=1", "civitai.green"),
        ] {
            let link = parse_image_link(url).unwrap();
            assert_eq!(
                (link.host.as_str(), link.image_id),
                (host, 123_456),
                "{url}"
            );
        }
    }

    #[test]
    fn rejects_other_links() {
        for url in [
            "https://example.com/images/1",
            "https://civitai.com/models/123",
            "https://civitai.com/images/",
            "nonsense",
        ] {
            assert!(parse_image_link(url).is_err(), "{url}");
        }
    }
}
