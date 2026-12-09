//! Resources the metadata names only by file name (ComfyUI images), found on
//! Civitai after the regular lookups.

use crate::api::CivitaiApi;
use crate::draft::{kind_from_str, same_name};
use crate::resolve::{ResolvedResource, from_version};

/// Fills in unresolved resources: first from the versions Civitai links to
/// the image, then by searching Civitai for the file name (used only when
/// exactly one version has a file of that name). Lookup failures leave the
/// resource unresolved; it can still match a local file by name.
pub(crate) async fn find_by_name<A: CivitaiApi>(
    api: &A,
    image_id: Option<u64>,
    resources: &mut Vec<ResolvedResource>,
) {
    if resources.iter().all(found) {
        return;
    }
    if let Some(id) = image_id {
        linked(api, id, resources).await;
    }
    searched(api, resources).await;
}

fn found(r: &ResolvedResource) -> bool {
    r.model.civitai_version_id.is_some()
}

/// The image page's versions take the place of a resource with the same
/// file name, else of the only unresolved one of their kind (a renamed
/// file), else are added.
async fn linked<A: CivitaiApi>(api: &A, image_id: u64, resources: &mut Vec<ResolvedResource>) {
    let Ok(links) = api.image_resources(image_id).await else {
        return;
    };
    for link in links {
        let id = link.model_version_id;
        if resources
            .iter()
            .any(|r| r.model.civitai_version_id == Some(id))
        {
            continue;
        }
        let Ok(Some(v)) = api.model_version(id).await else {
            continue;
        };
        let Some(kind) = kind_from_str(&v.model.kind) else {
            continue;
        };
        let open: Vec<usize> = (0..resources.len())
            .filter(|&i| !found(&resources[i]) && resources[i].kind == kind)
            .collect();
        let named = open.iter().copied().find(|&i| {
            let name = &resources[i].model.name;
            v.files.iter().any(|f| same_name(&f.name, name))
        });
        let slot = named.or(match open[..] {
            [only] => Some(only),
            _ => None,
        });
        match slot {
            Some(i) => resources[i] = from_version(kind, resources[i].weight, &v),
            None => resources.push(from_version(kind, None, &v)),
        }
    }
}

async fn searched<A: CivitaiApi>(api: &A, resources: &mut [ResolvedResource]) {
    for r in resources.iter_mut().filter(|r| !found(r)) {
        let Ok(ids) = api.versions_by_file_name(r.kind, &r.model.name).await else {
            continue;
        };
        let [id] = ids[..] else {
            continue;
        };
        if let Ok(Some(v)) = api.model_version(id).await {
            *r = from_version(r.kind, r.weight, &v);
        }
    }
}
