//! dsh `read_image` tool contract (PNG/JPEG/WebP/GIF header checks and image wire blocks).

use std::sync::{Mutex, OnceLock};

use std::path::PathBuf;

use serde_json::{json, Value};
use tessari_chat_core::engines::ToolSpec;

use super::args_validate::validate_tool_args;

const MAX_CACHED_IMAGES: usize = 16;

use crate::engines::attachments::loader::validate_image_bytes;
pub(crate) use crate::engines::attachments::loader::{
    base64_encode, media_type_for_extension, node_extname, MAX_IMAGE_BYTES,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRouteInfo {
    pub model_label: String,
    pub supports_images: bool,
}

pub fn read_image_tool_spec() -> ToolSpec {
    let fp = serde_json::to_string(&json!({
        "type": "string",
        "description": "Path to the image file, resolved by the filesystem backend."
    }))
    .unwrap_or_else(|_| "{}".to_string());
    ToolSpec {
        name: "read_image".to_string(),
        description: "Read a PNG/JPEG/WebP/GIF file and return the image itself. Large images are downscaled automatically; do not install image libraries or create thumbnails to inspect an image."
            .to_string(),
        parameters_json: super::contracts::schema(&[("file_path", fp)], &["file_path"]),
    }
}

static IMAGE_CACHE: OnceLock<Mutex<Vec<(String, String)>>> = OnceLock::new();

fn image_cache() -> &'static Mutex<Vec<(String, String)>> {
    IMAGE_CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn store_image_data_url(envelope: &str, data_url: &str) {
    let mut cache = image_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.retain(|(k, _)| k != envelope);
    cache.push((envelope.to_string(), data_url.to_string()));
    while cache.len() > MAX_CACHED_IMAGES {
        cache.remove(0);
    }
}

pub fn lookup_image_data_url(envelope: &str) -> Option<String> {
    let cache = image_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache
        .iter()
        .find(|(k, _)| k == envelope)
        .map(|(_, v)| v.clone())
}

pub fn execute_read_image_tool(
    args: &Value,
    roots: &[PathBuf],
    route: Option<&ImageRouteInfo>,
) -> Result<String, String> {
    let spec = read_image_tool_spec();
    let schema: Value = serde_json::from_str(&spec.parameters_json)
        .map_err(|e| format!("internal read_image schema error: {e}"))?;
    validate_tool_args(&schema, args, &["file_path"], None)?;

    let raw = args.get("file_path").and_then(Value::as_str).unwrap_or("");
    if raw.trim().is_empty() {
        return Err("file_path must be a non-empty string".to_string());
    }
    let extension = node_extname(raw);
    let declared = media_type_for_extension(&extension);
    if declared.is_none() && !extension.is_empty() {
        return Err(format!(
            "cannot read \"{raw}\": the {extension} extension does not declare a supported image format; read_image accepts PNG/JPEG/WebP/GIF files, including extension-less files in those formats"
        ));
    }

    let Some(route) = route else {
        return Err(format!(
            "cannot read \"{raw}\" as an image: the current model route could not be resolved"
        ));
    };
    if !route.supports_images {
        return Err(format!(
            "cannot read \"{raw}\" as an image: model \"{}\" does not declare image input; switch to an image-capable model to read images",
            route.model_label
        ));
    }

    let resolved = super::resolve_inside(roots, raw)?;
    let display = resolved.to_string_lossy().to_string();
    let meta = match std::fs::metadata(&resolved) {
        Ok(m) => m,
        Err(_) => return Err(format!("cannot read \"{display}\": not found")),
    };
    if !meta.is_file() {
        return Err(format!("cannot read \"{display}\": not a regular file"));
    }
    if meta.len() > MAX_IMAGE_BYTES {
        return Err(format!(
            "cannot read \"{display}\": {} bytes exceeds the {MAX_IMAGE_BYTES}-byte limit",
            meta.len()
        ));
    }

    let bytes = std::fs::read(&resolved).map_err(|e| format!("cannot read \"{display}\": {e}"))?;
    let (media_type, w, h) = validate_image_bytes(&display, &extension, &bytes)?;

    let process_path = std::fs::canonicalize(&resolved)
        .unwrap_or_else(|_| PathBuf::from(&resolved))
        .to_string_lossy()
        .to_string();
    let envelope = format!(
        "<path>{process_path}</path>\n<type>image</type>\n<content>\n{media_type} image, {w}x{h} px, {} bytes\n</content>",
        bytes.len()
    );
    let data_url = format!("data:{media_type};base64,{}", base64_encode(&bytes));
    store_image_data_url(&envelope, &data_url);
    Ok(envelope)
}
