//! Draw the person in a few portraits (PhotoMaker v1, SDXL).

use picasso_domain::{ModelFamily, Part, Person};
use picasso_engine::{DglInput, Generated, ImageRequest, ModelSetup};

use super::{Script, part_path};
use crate::error::ServiceError;
use crate::generate::GenerateProgress;
use crate::generate::source::to_engine_rgb;
use crate::render::Prepared;
use crate::service::Service;

/// The word PhotoMaker puts the person's face on.
const TRIGGER: &str = "img";
/// Words for a person the trigger follows ("a woman img, …").
const CLASS_WORDS: [&str; 12] = [
    "woman", "man", "girl", "boy", "person", "lady", "guy", "child", "kid", "baby", "female",
    "male",
];
/// Share of the steps drawn from the prompt alone before the face comes in:
/// later keeps more of the prompt's style, earlier more of the face.
const STYLE_PERCENT: u32 = 10;
/// The most portraits used.
pub(crate) const MAX_PORTRAITS: usize = 4;

impl Service {
    /// Renders the prepared request with `person`'s face.
    pub(crate) async fn render_person(
        &self,
        prepared: &Prepared,
        family: ModelFamily,
        person: &Person,
        on_progress: &mut impl FnMut(GenerateProgress),
    ) -> Result<Generated, ServiceError> {
        let paths: Vec<_> = person.images.iter().take(MAX_PORTRAITS).cloned().collect();
        let source = script(&prepared.setup, family, &prepared.request, paths.len())?;
        let portraits = tokio::task::spawn_blocking(move || {
            paths
                .iter()
                .map(|p| image::open(p).map(|i| to_engine_rgb(i.to_rgb8())))
                .collect::<Result<Vec<_>, _>>()
        })
        .await?
        .map_err(|e| ServiceError::Io(format!("portrait: {e}")))?;
        let request = &prepared.request;
        let mut inputs: Vec<_> = portraits
            .into_iter()
            .enumerate()
            .map(|(i, p)| (format!("portrait_{i}"), DglInput::Picture(p)))
            .collect();
        inputs.push((
            "prompt".into(),
            DglInput::Text(with_trigger(&request.prompt)),
        ));
        inputs.push((
            "negative_prompt".into(),
            DglInput::Text(request.negative.clone()),
        ));
        Ok(self
            .gpu()?
            .script(source, inputs, |p| on_progress(GenerateProgress::from(p)))
            .await?)
    }
}

/// The script: portraits encoded into the trigger word's tokens; the first
/// steps follow the prompt alone, the rest the face too.
fn script(
    setup: &ModelSetup,
    family: ModelFamily,
    request: &ImageRequest,
    portraits: usize,
) -> Result<String, ServiceError> {
    let names: Vec<String> = (0..portraits).map(|i| format!("portrait_{i}")).collect();
    let params = format!("{}, prompt, negative_prompt", names.join(", "));
    let mut s = Script::new(setup, family, request, &params)?;
    s.var("photomaker_path", &part_path(setup, Part::PhotoMaker)?);
    let f = s.family;
    let (w, h) = (request.width, request.height);
    let clip_skip = request.clip_skip.map_or(-1, i64::from);
    s.line(&format!(
        "photomaker = photomaker::load(photomaker_path, family = \"{f}\")"
    ));
    s.line("face_model = apply_lora(model, load_lora(photomaker_path))");
    // One portrait gives one token column, which the tensor drops as a
    // trailing 1; the prompt encoder wants [2048, portraits].
    s.line(&format!(
        "tokens = tensor::reshape(photomaker::encode_images(photomaker, [{}]), [2048, {portraits}])",
        names.join(", ")
    ));
    s.line(&format!(
        "conditions = photomaker::encode_prompt(text, prompt, tokens, width = {w}, height = {h}, clip_skip = {clip_skip})"
    ));
    s.line("face = photomaker::apply(conditions.condition, photomaker, tokens, conditions.mask)");
    s.line(&format!(
        "positive = switch_predictor(predictor(face_model, conditions.plain), predictor(face_model, face), after_steps = {})",
        request.steps * STYLE_PERCENT / 100
    ));
    let negative = Script::encode(request, "negative_prompt");
    s.line(&format!("negative = predictor(face_model, {negative})"));
    Ok(s.finish(request))
}

/// The prompt with PhotoMaker's trigger after the first word for a person,
/// or "a person img, " in front when it has none.
fn with_trigger(prompt: &str) -> String {
    let lower = prompt.to_lowercase();
    let word_end = lower
        .match_indices(|c: char| c.is_alphabetic())
        .map(|(i, _)| i)
        .filter(|&i| i == 0 || !lower[..i].ends_with(char::is_alphabetic))
        .find_map(|start| {
            let word: String = lower[start..]
                .chars()
                .take_while(|c| c.is_alphabetic())
                .collect();
            CLASS_WORDS
                .contains(&word.as_str())
                .then(|| start + word.len())
        });
    match word_end {
        Some(end) if !lower[end..].trim_start().starts_with(TRIGGER) => {
            format!("{} {TRIGGER}{}", &prompt[..end], &prompt[end..])
        }
        Some(_) => prompt.to_owned(),
        None => format!("a person {TRIGGER}, {prompt}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scripted::test_support::{picture, request, setup};
    use picasso_engine::Dgl;

    #[test]
    fn the_script_compiles_with_its_inputs() {
        let setup = setup(vec![(Part::PhotoMaker, "photomaker-v1.safetensors".into())]);
        let source = script(&setup, ModelFamily::Sdxl, &request(), 2).unwrap();
        let inputs = [
            ("portrait_0", DglInput::Picture(picture())),
            ("portrait_1", DglInput::Picture(picture())),
            ("prompt", DglInput::Text("a man img".into())),
            ("negative_prompt", DglInput::Text(String::new())),
        ];
        Dgl::check(&source, &inputs).unwrap_or_else(|e| panic!("{e}\n{source}"));
    }

    #[test]
    fn the_trigger_follows_the_first_word_for_a_person() {
        assert_eq!(
            with_trigger("A Woman in red, city"),
            "A Woman img in red, city"
        );
        assert_eq!(
            with_trigger("portrait of a man img"),
            "portrait of a man img"
        );
        assert_eq!(with_trigger("mankind, a boy"), "mankind, a boy img");
        assert_eq!(
            with_trigger("astronaut on mars"),
            "a person img, astronaut on mars"
        );
    }
}
