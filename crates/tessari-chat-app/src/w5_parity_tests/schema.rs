use serde_json::json;
use tessari_chat_storage::Storage;
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::ComposerMode;

use super::support::{drain_stream, exec_read_image, png_bytes, scripted_engine, unique_tmp};
use crate::loop_guard::{focus_tools_for_turn, FOCUS_CORE};
use crate::stream_error_survival_tests::build_store_with_engine;

#[test]
fn read_image_present_in_focus_core_and_auto_tools_schema() {
    assert!(
        FOCUS_CORE.contains(&"read_image"),
        "read_image must be a core Auto tool (FOCUS_CORE={FOCUS_CORE:?}) so it is always in model tools schema"
    );
    // Prompt intentionally avoids image/png/screenshot keywords to prove core inclusion, not keyword luck.
    let prompt = "Describe the visual input contents for this step";
    let focused = focus_tools_for_turn(ComposerMode::Auto, prompt);
    let names: Vec<&str> = focused.iter().map(|s| s.name.as_str()).collect();
    assert!(
        names.contains(&"read_image"),
        "focused Auto tools must include read_image: {names:?}"
    );
    assert!(
        focused.len() <= crate::loop_guard::AUTO_TURN_TOOL_BUDGET,
        "Auto tool budget stays bounded: {}",
        focused.len()
    );
    let schema_names = json!(names).to_string();
    assert!(
        schema_names.contains("\"read_image\""),
        "serialized schema names include read_image: {schema_names}"
    );
}

#[test]
fn read_image_valid_png_host_and_nonexistent_path_error() {
    let dir = unique_tmp("png");
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    std::fs::write(dir.join("img.png"), png_bytes()).expect("write png");

    let out = exec_read_image(&dir, r#"{"file_path":"img.png"}"#).expect("valid PNG must succeed");
    assert!(
        out.contains("<type>image</type>") && out.contains("image/png"),
        "image envelope returned: {out}"
    );
    let data_url = tessari_chat_infrastructure::tools::lookup_image_data_url(&out)
        .expect("image data url cached for envelope");
    assert!(
        data_url.starts_with("data:image/png;base64,"),
        "wire image block data url is base64 PNG: {}",
        &data_url[..30]
    );

    let err = exec_read_image(&dir, r#"{"file_path":"definitely_missing_w5.png"}"#)
        .expect_err("nonexistent path must return structured error");
    assert!(
        err.contains("cannot read") && err.contains("not found"),
        "nonexistent path returns structured not-found error, not grammar/utf8 failure: {err}"
    );
    assert!(
        !err.contains("could not be read"),
        "no grammar rejection string: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn read_image_native_toolcall_on_stream_puts_image_block_on_next_wire_and_reads_pixels() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = unique_tmp("stream-img");
        std::fs::create_dir_all(&base).expect("mkdir base");
        std::fs::write(base.join("img.png"), png_bytes()).expect("write png");
        let storage = Storage::in_memory().await.expect("in_memory storage");
        let engine = scripted_engine(
            true,
            [(
                "read_image".to_string(),
                r#"{"file_path":"img.png"}"#.to_string(),
            )],
        );
        let store = build_store_with_engine(&base, &storage, engine.clone());
        let chat = store.create_chat(None).await.expect("create chat");
        store
            .set_chat_working_dir(chat.id(), base.to_string_lossy().into_owned())
            .await
            .expect("set working dir");

        drain_stream(&store, chat.id(), "Describe the visual input contents").await;

        let persisted = storage
            .chats()
            .get_chat(chat.id())
            .await
            .expect("get chat")
            .messages()
            .to_vec();
        let tool_rows: Vec<&str> = persisted
            .iter()
            .map(|m| m.content())
            .filter(|c| c.contains("[tool read_image"))
            .collect();
        assert_eq!(
            tool_rows.len(),
            1,
            "one read_image result row: {persisted:?}"
        );
        let envelope_row = tool_rows[0];
        assert!(
            envelope_row.contains("<type>image</type>"),
            "real image envelope in result: {envelope_row}"
        );
        let envelope_body = envelope_row.split_once("] ").map(|x| x.1).unwrap_or("");
        let data_url = tessari_chat_infrastructure::tools::lookup_image_data_url(envelope_body)
            .expect("wire builder finds image data url for persisted envelope");
        assert!(
            data_url.starts_with("data:image/png;base64,"),
            "data url on next wire is base64 PNG"
        );

        for row in &persisted {
            assert!(
                !row.content().contains("could not be read"),
                "0 grammar read rejections: {}",
                row.content()
            );
            assert!(
                !row.content().contains("UTF-8"),
                "0 UTF-8 text errors on PNG: {}",
                row.content()
            );
        }

        // Also assert model tools schema on round 1 wire included read_image.
        let r1_tools = engine.round_one_tools();
        assert!(
            r1_tools.iter().any(|n| n == "read_image"),
            "round 1 model request tools must contain read_image: {r1_tools:?}"
        );
        let _ = std::fs::remove_dir_all(&base);
    });
}
