//! Small recipe edits shared by every front end.

use crate::recipe::Recipe;
use crate::resource::{LoraRef, ModelRef};

/// A LoRA name matched none or several of the recipe's LoRAs.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LoraMatchError {
    #[error("no LoRA in the recipe matches \"{0}\"")]
    None(String),
    #[error("\"{0}\" matches several LoRAs: {names}", names = .1.join(", "))]
    Several(String, Vec<String>),
}

impl Recipe {
    /// Adds a LoRA, or changes the weight of the same file if already there.
    /// A new LoRA's trigger words are added to the prompt unless already in
    /// it; removing the LoRA takes them out again.
    pub fn set_lora(&mut self, model: ModelRef, weight: f64, triggers: &[String]) {
        let same = |l: &&mut LoraRef| same_file(&l.model, &model);
        if let Some(existing) = self.loras.iter_mut().find(same) {
            existing.weight = weight;
            return;
        }
        let triggers_added = append_words(&mut self.prompt.positive, triggers);
        self.loras.push(LoraRef {
            model,
            weight,
            triggers_added,
        });
    }

    /// Removes the one LoRA whose name contains `query` (case-insensitive);
    /// an exact name wins over partial matches. Returns its name.
    pub fn remove_lora(&mut self, query: &str) -> Result<String, LoraMatchError> {
        let q = query.to_lowercase();
        let names: Vec<String> = self
            .loras
            .iter()
            .map(|l| l.model.name.to_lowercase())
            .collect();
        let exact: Vec<usize> = (0..names.len()).filter(|&i| names[i] == q).collect();
        let partial: Vec<usize> = (0..names.len())
            .filter(|&i| names[i].contains(&q))
            .collect();
        let hits = if exact.is_empty() { partial } else { exact };
        match hits.as_slice() {
            [i] => Ok(self.remove_lora_at(*i).model.name),
            [] => Err(LoraMatchError::None(query.to_owned())),
            many => Err(LoraMatchError::Several(
                query.to_owned(),
                many.iter()
                    .map(|&i| self.loras[i].model.name.clone())
                    .collect(),
            )),
        }
    }

    /// Removes the LoRA at `index` and the trigger words it added.
    ///
    /// # Panics
    /// If `index` is out of bounds.
    pub fn remove_lora_at(&mut self, index: usize) -> LoraRef {
        let lora = self.loras.remove(index);
        remove_words(&mut self.prompt.positive, &lora.triggers_added);
        lora
    }

    /// Puts `model` in place of the LoRA at `index`, at the same weight: for a
    /// LoRA that can't be found. The old one's added trigger words go, the
    /// new one's come.
    ///
    /// # Panics
    /// If `index` is out of bounds.
    pub fn replace_lora_at(&mut self, index: usize, model: ModelRef, triggers: &[String]) {
        let old = self.remove_lora_at(index);
        if let Some(existing) = self.loras.iter().position(|l| same_file(&l.model, &model)) {
            self.loras[existing].weight = old.weight;
            return;
        }
        let triggers_added = append_words(&mut self.prompt.positive, triggers);
        self.loras.insert(
            index,
            LoraRef {
                model,
                weight: old.weight,
                triggers_added,
            },
        );
    }

    /// Puts `model` in place of the embedding at `index`.
    ///
    /// # Panics
    /// If `index` is out of bounds.
    pub fn replace_embedding_at(&mut self, index: usize, model: ModelRef) {
        self.embeddings.remove(index);
        if !self.embeddings.iter().any(|e| same_file(e, &model)) {
            self.embeddings.insert(index, model);
        }
    }

    /// Adds an embedding unless the same file is already there.
    pub fn add_embedding(&mut self, model: ModelRef) {
        if !self.embeddings.iter().any(|e| same_file(e, &model)) {
            self.embeddings.push(model);
        }
    }

    /// Uses another checkpoint. When its family differs, settings the new
    /// family needs get its defaults and a size it wasn't made for becomes
    /// its usual one; a family that samples differently (steps, sampler,
    /// schedule, CFG) brings its own settings, since the old ones can't
    /// work there. Run [`validate`](crate::validate()) next to drop what
    /// no longer fits.
    pub fn set_checkpoint(&mut self, model: ModelRef) {
        let old = self.checkpoint.as_ref().and_then(|c| c.family);
        let new = model.family;
        self.checkpoint = Some(model);
        if let Some(family) = new.filter(|f| Some(*f) != old) {
            let caps = family.capabilities();
            let d = caps.defaults;
            self.video = caps.video.map(|v| self.video.unwrap_or(v));
            let s = &mut self.sampling;
            if old.is_none_or(|o| o.capabilities().defaults != d) {
                (s.steps, s.sampler, s.scheduler) = (d.steps, d.sampler, d.scheduler);
                (s.cfg, s.guidance) = (d.cfg, d.guidance);
            }
            s.cfg = s.cfg.or(d.cfg);
            s.guidance = s.guidance.or(d.guidance);
            let native = caps
                .native_sizes
                .iter()
                .any(|n| (n.width, n.height) == (s.width, s.height));
            if !native {
                (s.width, s.height) = (caps.native_sizes[0].width, caps.native_sizes[0].height);
            }
        }
    }
}

fn same_file(a: &ModelRef, b: &ModelRef) -> bool {
    match (&a.sha256, &b.sha256) {
        (Some(x), Some(y)) => x == y,
        _ => a.name == b.name,
    }
}

/// Appends each word not already in `prompt` (case-insensitive), comma
/// separated. Returns the words added.
fn append_words(prompt: &mut String, words: &[String]) -> Vec<String> {
    let mut added = Vec::new();
    for word in words.iter().map(|w| w.trim()).filter(|w| !w.is_empty()) {
        if prompt.to_lowercase().contains(&word.to_lowercase()) {
            continue;
        }
        let kept = prompt.trim_end().trim_end_matches(',').len();
        prompt.truncate(kept);
        if !prompt.is_empty() {
            prompt.push_str(", ");
        }
        prompt.push_str(word);
        added.push(word.to_owned());
    }
    added
}

/// Takes each word out of `prompt` with the comma that joined it, leaving the
/// rest of the text as the user wrote it.
pub(crate) fn remove_words(prompt: &mut String, words: &[String]) {
    for word in words {
        for pattern in [format!(", {word}"), format!("{word}, "), word.clone()] {
            if let Some(at) = prompt.find(&pattern) {
                prompt.replace_range(at..at + pattern.len(), "");
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Hires, ModelFamily, Prompt, Rng, Sampler, Sampling};

    fn recipe() -> Recipe {
        Recipe {
            version: 1,
            name: None,
            source: None,
            checkpoint: None,
            vae: None,
            loras: Vec::new(),
            embeddings: Vec::new(),
            prompt: Prompt::default(),
            sampling: Sampling {
                seed: 1,
                steps: 20,
                sampler: Sampler::Euler,
                scheduler: None,
                cfg: None,
                guidance: None,
                clip_skip: None,
                rng: Rng::Cuda,
                width: 512,
                height: 512,
            },
            hires: Hires::default(),
            input: None,
            video: None,
            outlines: None,
            look: None,
            person: None,
        }
    }

    #[test]
    fn adds_updates_and_removes_loras() {
        let mut r = recipe();
        r.set_lora(ModelRef::named("Soft style"), 0.8, &[]);
        r.set_lora(ModelRef::named("Soft Booster"), 0.4, &[]);
        r.set_lora(ModelRef::named("Soft style"), 0.5, &[]);
        assert_eq!(r.loras.len(), 2);
        assert!((r.loras[0].weight - 0.5).abs() < f64::EPSILON);
        assert!(matches!(
            r.remove_lora("soft"),
            Err(LoraMatchError::Several(..))
        ));
        assert_eq!(r.remove_lora("booster").unwrap(), "Soft Booster");
        assert_eq!(r.remove_lora("soft style").unwrap(), "Soft style");
        assert!(matches!(r.remove_lora("x"), Err(LoraMatchError::None(_))));
    }

    #[test]
    fn trigger_words_come_and_go_with_their_lora() {
        let mut r = recipe();
        r.prompt.positive = "a cat, Neon glow,".to_owned();
        let words = ["neon glow".to_owned(), "film grain".to_owned()];
        r.set_lora(ModelRef::named("Neon"), 0.8, &words);
        assert_eq!(r.prompt.positive, "a cat, Neon glow, film grain");
        assert_eq!(r.loras[0].triggers_added, ["film grain"]);
        r.remove_lora("neon").unwrap();
        assert_eq!(r.prompt.positive, "a cat, Neon glow");
    }

    #[test]
    fn replacing_a_lora_keeps_its_place_and_weight() {
        let mut r = recipe();
        r.prompt.positive = "a cat".to_owned();
        r.set_lora(ModelRef::named("Lost"), 0.7, &["lost word".to_owned()]);
        r.set_lora(ModelRef::named("Kept"), 0.4, &[]);
        r.replace_lora_at(0, ModelRef::named("Found"), &["found word".to_owned()]);
        let names: Vec<&str> = r.loras.iter().map(|l| l.model.name.as_str()).collect();
        assert_eq!(names, ["Found", "Kept"]);
        assert!((r.loras[0].weight - 0.7).abs() < f64::EPSILON);
        assert_eq!(r.prompt.positive, "a cat, found word");
    }

    #[test]
    fn switching_family_fills_its_settings_and_size() {
        let mut r = Recipe::starter(ModelRef::named("flux"), ModelFamily::Flux, "a cat");
        r.set_lora(
            ModelRef {
                family: Some(ModelFamily::Flux),
                ..ModelRef::named("flux lora")
            },
            1.0,
            &["fluxy".to_owned()],
        );
        let sdxl = ModelRef {
            family: Some(ModelFamily::Sdxl),
            ..ModelRef::named("sdxl")
        };
        r.set_checkpoint(sdxl);
        let switched = crate::validate(r).unwrap();
        let s = &switched.recipe.sampling;
        let sdxl = ModelFamily::Sdxl.capabilities().defaults;
        assert_eq!(s.cfg, sdxl.cfg);
        assert_eq!((s.steps, s.sampler), (sdxl.steps, sdxl.sampler));
        assert_eq!((s.width, s.height), (896, 1152), "native to both, kept");
        assert!(switched.recipe.loras.is_empty());
        assert_eq!(switched.recipe.prompt.positive, "a cat");
    }
}
