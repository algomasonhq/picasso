//! Borrow a picture's look (IP-Adapter, SD 1.5 and SDXL).

use picasso_domain::{Look, ModelFamily, Part};
use picasso_engine::{DglInput, Generated, ImageRequest, ModelSetup};

use super::{Script, part_path};
use crate::error::ServiceError;
use crate::generate::GenerateProgress;
use crate::generate::source::to_engine_rgb;
use crate::render::Prepared;
use crate::service::Service;

impl Service {
    /// Renders the prepared request with `look`'s picture guiding it.
    pub(crate) async fn render_look(
        &self,
        prepared: &Prepared,
        family: ModelFamily,
        look: &Look,
        on_progress: &mut impl FnMut(GenerateProgress),
    ) -> Result<Generated, ServiceError> {
        let source = script(&prepared.setup, family, &prepared.request, look.strength)?;
        let path = look.image.clone();
        let picture = tokio::task::spawn_blocking(move || image::open(&path).map(|p| p.to_rgb8()))
            .await?
            .map_err(|e| ServiceError::Io(format!("look picture: {e}")))?;
        let request = &prepared.request;
        let inputs = vec![
            (
                "picture".to_owned(),
                DglInput::Picture(to_engine_rgb(picture)),
            ),
            ("prompt".to_owned(), DglInput::Text(request.prompt.clone())),
            (
                "negative_prompt".to_owned(),
                DglInput::Text(request.negative.clone()),
            ),
        ];
        Ok(self
            .gpu()?
            .script(source, inputs, |p| on_progress(GenerateProgress::from(p)))
            .await?)
    }
}

/// The script: the picture read by CLIP vision, projected by the adapter
/// into both prompts.
fn script(
    setup: &ModelSetup,
    family: ModelFamily,
    request: &ImageRequest,
    strength: f64,
) -> Result<String, ServiceError> {
    let mut s = Script::new(setup, family, request, "picture, prompt, negative_prompt")?;
    s.var("vision_path", &part_path(setup, Part::ClipVision)?);
    s.var("adapter_path", &part_path(setup, Part::IpAdapter)?);
    let f = s.family;
    s.line("vision = load_vision_encoder(vision_path)");
    s.line(&format!(
        "adapter = ip_adapter::load(adapter_path, family = \"{f}\")"
    ));
    s.line("embedding = encode_vision(vision, picture, pooled = true)");
    s.line("positive_look = ip_adapter::project(adapter, embedding)");
    s.line("negative_look = ip_adapter::project(adapter, tensor::zeros_like(embedding))");
    for (side, text) in [("positive", "prompt"), ("negative", "negative_prompt")] {
        let encoded = Script::encode(request, text);
        s.line(&format!(
            "{side}_condition = ip_adapter::apply({encoded}, adapter, {side}_look, strength = {strength})"
        ));
        s.line(&format!("{side} = predictor(model, {side}_condition)"));
    }
    Ok(s.finish(request))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scripted::test_support::{picture, request, setup};
    use picasso_engine::Dgl;

    #[test]
    fn the_script_compiles_with_its_inputs() {
        let setup = setup(vec![
            (Part::ClipVision, "clip_vision_h.safetensors".into()),
            (Part::IpAdapter, "ip-adapter_sdxl_vit-h.safetensors".into()),
        ]);
        let source = script(&setup, ModelFamily::Sdxl, &request(), 0.6).unwrap();
        let inputs = [
            ("picture", DglInput::Picture(picture())),
            ("prompt", DglInput::Text("a fox".into())),
            ("negative_prompt", DglInput::Text(String::new())),
        ];
        Dgl::check(&source, &inputs).unwrap_or_else(|e| panic!("{e}\n{source}"));
    }
}
