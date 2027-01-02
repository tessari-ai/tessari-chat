//! Slice B2 schema, working_directory, present and read_image tests.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::present_wd_ops::{execute_present_tool, execute_working_directory_tool};
use super::read_image_op::{execute_read_image_tool, lookup_image_data_url, ImageRouteInfo};

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("b2-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir test root");
    d
}

fn raw_key_positions(parameters_json: &str, keys: &[&str]) -> Vec<usize> {
    let mut pos = 0;
    let mut out = Vec::new();
    for k in keys {
        let needle = format!("\"{k}\":");
        let found = parameters_json[pos..]
            .find(&needle)
            .unwrap_or_else(|| panic!("key {k} not found in {parameters_json}"));
        out.push(pos + found);
        pos += found + needle.len();
    }
    for pair in out.windows(2) {
        assert!(
            pair[0] < pair[1],
            "keys out of order: {out:?} in {parameters_json}"
        );
    }
    out
}

#[test]
fn b2_schemas_match_dsh_names_orders_descriptions_and_required() {
    let specs = super::tool_specs();
    assert_eq!(
        specs.len(),
        42,
        "35 dsh + read_skill_ref + draw_table + NotebookEdit + ReportFindings + 3 UI panel tools = 42"
    );

    let by_name = |n: &str| {
        specs
            .iter()
            .find(|s| s.name == n)
            .unwrap_or_else(|| panic!("missing tool {n}"))
    };

    let get = by_name("get_goal");
    assert_eq!(
        get.description,
        "Read the current session goal, including the id and revision that update_goal requires."
    );
    let get_j: Value = serde_json::from_str(&get.parameters_json).expect("json");
    assert_eq!(get_j, json!({"type": "object", "properties": {}}));

    let create = by_name("create_goal");
    assert_eq!(
        create.description,
        r#"Create a persisted goal that keeps this session working across automatic continuation rounds. Use it when the direct human request is a long-running objective, even if the user did not say "goal"; not for single-turn work."#
    );
    raw_key_positions(&create.parameters_json, &["objective", "max_goal_rounds"]);
    let create_j: Value = serde_json::from_str(&create.parameters_json).expect("json");
    assert_eq!(create_j["required"], json!(["objective"]));
    assert_eq!(
        create_j["properties"]["objective"]["description"],
        "The concrete completion objective inferred from the direct human request."
    );
    assert_eq!(
        create_j["properties"]["max_goal_rounds"]["description"],
        "Optional positive safe-integer limit on automatic continuation rounds."
    );

    let update = by_name("update_goal");
    assert_eq!(update.description, "Update the current goal.");
    raw_key_positions(
        &update.parameters_json,
        &[
            "goal_id",
            "revision",
            "action",
            "objective",
            "max_goal_rounds",
            "blocked_reason",
        ],
    );
    let up_j: Value = serde_json::from_str(&update.parameters_json).expect("json");
    assert_eq!(up_j["required"], json!(["goal_id", "revision", "action"]));
    assert_eq!(
        up_j["properties"]["action"]["enum"],
        json!(["edit", "pause", "resume", "complete", "blocked"])
    );
    assert_eq!(up_j["properties"]["blocked_reason"]["description"], "Required only with action blocked: the concrete condition that persisted across rounds and blocks progress.");

    let present = by_name("present");
    assert_eq!(present.description, "Declare existing files as final deliverables for the user. Use it when the user needs a separate file, especially Office documents, spreadsheets, and slide decks; prefer your final response when that suffices. The user opens the current files; their contents are not copied.");
    let p_j: Value = serde_json::from_str(&present.parameters_json).expect("json");
    assert_eq!(p_j["required"], json!(["files"]));
    assert_eq!(
        p_j["properties"]["files"]["description"],
        "Usually the 1-2 most important deliverables; at most 4 per call."
    );
    assert_eq!(
        p_j["properties"]["files"]["items"]["required"],
        json!(["path"])
    );
    assert_eq!(
        p_j["properties"]["files"]["items"]["additionalProperties"],
        json!(false)
    );

    let wd = by_name("working_directory");
    assert_eq!(wd.description, "Read the current working directory, or change it with cd. Relative paths use the current directory. Existing shells and running processes keep their own directories.");
    let wd_j: Value = serde_json::from_str(&wd.parameters_json).expect("json");
    assert_eq!(wd_j.get("required"), None);
    assert_eq!(
        wd_j["properties"]["cd"]["description"],
        "Existing directory to enter. Omit to read the current directory."
    );

    let img = by_name("read_image");
    assert_eq!(img.description, "Read a PNG/JPEG/WebP/GIF file and return the image itself. Large images are downscaled automatically; do not install image libraries or create thumbnails to inspect an image.");
    assert!(img.parameters_json.contains("\"required\":[\"file_path\"]"));

    assert!(super::is_read_only("get_goal"));
    assert!(super::is_read_only("present"));
    assert!(super::is_read_only("read_image"));
    assert!(!super::is_read_only("create_goal"));
    assert!(!super::is_read_only("update_goal"));
    assert!(!super::is_read_only("working_directory"));
}

#[test]
fn b2_working_directory_and_present_exact_contracts() {
    let root = tmp_dir("wd-present");
    std::fs::create_dir_all(root.join("sub")).expect("mkdir sub");
    std::fs::write(root.join("a.txt"), b"alpha").expect("write a");
    std::fs::write(root.join("b.txt"), b"beta").expect("write b");
    let roots = vec![root.canonicalize().expect("canon root")];

    assert_eq!(
        execute_working_directory_tool(&json!({}), &roots).expect("wd read"),
        roots[0].to_string_lossy()
    );
    assert_eq!(
        execute_working_directory_tool(&json!({"cd":""}), &roots).unwrap_err(),
        "working-directory: cd must not be empty"
    );
    assert_eq!(
        execute_working_directory_tool(&json!({"cd":"missing_dir"}), &roots).unwrap_err(),
        "working-directory: directory does not exist: \"missing_dir\""
    );
    assert_eq!(
        execute_working_directory_tool(&json!({"cd":123}), &roots).unwrap_err(),
        "invalid arguments: \"cd\" must be a string"
    );
    let cd_out = execute_working_directory_tool(&json!({"cd":"sub"}), &roots).expect("cd sub");
    assert!(
        Path::new(&cd_out).is_dir() && cd_out.ends_with("sub"),
        "{cd_out}"
    );

    assert_eq!(
        execute_present_tool(&json!({"files":[]}), &roots).unwrap_err(),
        "present accepts 1 to 8 files"
    );
    let nine: Vec<Value> = (0..9)
        .map(|i| json!({"path": format!("f{i}.txt")}))
        .collect();
    assert_eq!(
        execute_present_tool(&json!({"files": nine}), &roots).unwrap_err(),
        "present accepts 1 to 8 files",
        "default Config.maxFiles is 8 even though description text mentions at most 4"
    );
    assert_eq!(
        execute_present_tool(&json!({"files":[{}]}), &roots).unwrap_err(),
        "invalid arguments: missing required property \"files[0].path\""
    );
    assert_eq!(
        execute_present_tool(&json!({"files":[{"path":"a.txt","extra":1}]}), &roots).unwrap_err(),
        "invalid arguments: \"files[0].extra\" is not a declared property (additionalProperties: false)"
    );
    assert_eq!(
        execute_present_tool(&json!({"files":[{"path":"   "}]}), &roots).unwrap_err(),
        "present requires a non-empty file path"
    );
    assert_eq!(
        execute_present_tool(&json!({"files":[{"path":"sub"}]}), &roots).unwrap_err(),
        "Cannot present sub: not a regular file"
    );
    assert_eq!(
        execute_present_tool(&json!({"files":[{"path":"nope.txt"}]}), &roots).unwrap_err(),
        "Cannot present nope.txt: file not found. Check the path, create the file if needed, and retry."
    );

    let ok = execute_present_tool(
        &json!({"files":[{"path":"a.txt"},{"path":"sub/../b.txt","description":"second"}]}),
        &roots,
    )
    .expect("present 2 files");
    let ca = std::fs::canonicalize(root.join("a.txt")).expect("canon a");
    let cb = std::fs::canonicalize(root.join("b.txt")).expect("canon b");
    assert_eq!(
        ok,
        format!("Presented {}\nPresented {}", ca.display(), cb.display())
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn b2_read_image_exact_envelope_refusals_and_cached_data_url() {
    let root = tmp_dir("image");
    let sig = [137u8, 80, 78, 71, 13, 10, 26, 10];
    let mut png = sig.to_vec();
    png.extend_from_slice(&[0, 0, 0, 13]);
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&32u32.to_be_bytes());
    png.extend_from_slice(&16u32.to_be_bytes());
    png.extend_from_slice(&[0, 0, 0, 0]);
    std::fs::write(root.join("img.png"), &png).expect("write png");
    std::fs::write(root.join("img_noext"), &png).expect("write extensionless png");
    std::fs::write(root.join("bad.txt"), b"hello").expect("write txt");
    let mut jpeg_named_png = vec![0xffu8, 0xd8, 0xff, 0xe0, 0, 0, 0, 0];
    jpeg_named_png.extend_from_slice(&[0; 16]);
    std::fs::write(root.join("wrong.png"), &jpeg_named_png).expect("write wrong magic png");
    let roots = vec![root.canonicalize().expect("canon")];
    let vision = ImageRouteInfo {
        model_label: "vision-model".to_string(),
        supports_images: true,
    };
    let blind = ImageRouteInfo {
        model_label: "text-only".to_string(),
        supports_images: false,
    };

    assert_eq!(
        execute_read_image_tool(&json!({"file_path":"  "}), &roots, Some(&vision)).unwrap_err(),
        "file_path must be a non-empty string"
    );
    assert_eq!(
        execute_read_image_tool(&json!({}), &roots, Some(&vision)).unwrap_err(),
        "invalid arguments: missing required property \"file_path\""
    );
    assert_eq!(
        execute_read_image_tool(&json!({"file_path":"bad.txt"}), &roots, Some(&vision)).unwrap_err(),
        "cannot read \"bad.txt\": the .txt extension does not declare a supported image format; read_image accepts PNG/JPEG/WebP/GIF files, including extension-less files in those formats"
    );
    assert_eq!(
        execute_read_image_tool(&json!({"file_path":"img.png"}), &roots, None).unwrap_err(),
        "cannot read \"img.png\" as an image: the current model route could not be resolved"
    );
    assert_eq!(
        execute_read_image_tool(&json!({"file_path":"img.png"}), &roots, Some(&blind)).unwrap_err(),
        "cannot read \"img.png\" as an image: model \"text-only\" does not declare image input; switch to an image-capable model to read images"
    );

    let p = roots[0].join("img.png");
    let disp = p.to_string_lossy();
    let expected_env = format!("<path>{disp}</path>\n<type>image</type>\n<content>\nimage/png image, 32x16 px, 28 bytes\n</content>");
    let out = execute_read_image_tool(&json!({"file_path":"img.png"}), &roots, Some(&vision))
        .expect("read png");
    assert_eq!(
        out, expected_env,
        "exact unscaled formatImageReadOutput envelope"
    );

    let url = lookup_image_data_url(&out).expect("image data url cached for envelope");
    assert_eq!(
        url,
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAQAAAAAA=="
    );

    // Extension-less file identified by signature.
    let out2 = execute_read_image_tool(&json!({"file_path":"img_noext"}), &roots, Some(&vision))
        .expect("read noext");
    assert!(
        out2.contains("image/png image, 32x16 px, 28 bytes"),
        "{out2}"
    );

    // Mismatched signature vs extension (JPEG bytes in .png) and non-image garbage.
    let prefix = format!("{}/", roots[0].display());
    assert_eq!(
        execute_read_image_tool(&json!({"file_path":"wrong.png"}), &roots, Some(&vision)).unwrap_err(),
        format!(
            "cannot read \"{prefix}wrong.png\": the .png extension declares image/png, but the bytes use a different image format; rename the file to match its actual format if it is PNG/JPEG/WebP/GIF, or convert it to one of those formats"
        )
    );
    assert_eq!(
        execute_read_image_tool(&json!({"file_path":"missing.png"}), &roots, Some(&vision))
            .unwrap_err(),
        format!("cannot read \"{prefix}missing.png\": not found")
    );
    let _ = std::fs::remove_dir_all(&root);
}
