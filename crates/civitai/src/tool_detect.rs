//! Which tool made an image, judged from its metadata keys.

use picasso_domain::Tool;

use crate::meta::GenerationMeta;

/// Detects the generating tool. The order matters: ComfyUI uploads may also
/// carry A1111-style keys that Civitai adds.
#[must_use]
pub fn detect_tool(meta: &GenerationMeta) -> Tool {
    if meta.has_key("comfy") {
        Tool::ComfyUi
    } else if meta.has_key("workflow")
        || meta.has_key("ecosystem")
        || !meta.civitai_resources.is_empty()
    {
        Tool::Civitai
    } else if meta.has_key("Model hash") || meta.has_key("Version") || meta.has_key("hashes") {
        Tool::A1111
    } else {
        Tool::Unknown
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool(v: &serde_json::Value) -> Tool {
        detect_tool(&GenerationMeta::from_value(v).unwrap())
    }

    #[test]
    fn detects_each_tool() {
        assert_eq!(
            tool(&json!({"prompt": "x", "comfy": "{}", "Model hash": "a"})),
            Tool::ComfyUi
        );
        assert_eq!(
            tool(&json!({"prompt": "x", "workflow": "txt2img"})),
            Tool::Civitai
        );
        assert_eq!(
            tool(&json!({"prompt": "x", "civitaiResources": [{"modelVersionId": 1}]})),
            Tool::Civitai
        );
        assert_eq!(
            tool(&json!({"prompt": "x", "Model hash": "a"})),
            Tool::A1111
        );
        assert_eq!(tool(&json!({"prompt": "x"})), Tool::Unknown);
    }
}
