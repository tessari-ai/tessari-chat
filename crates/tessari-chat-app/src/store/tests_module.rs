// Inline tests moved verbatim from store.rs.

use super::{
    request_model_name, run_user_question_bridge, skills_context_note_for_entries,
    PendingUserQuestion, StreamEvent,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tessari_chat_infrastructure::tools::SkillEntry;
use tessari_chat_ui::{UserQuestionAnswer, UserQuestionItem};

fn bridge_questions() -> Vec<UserQuestionItem> {
    vec![UserQuestionItem {
        id: "q1".to_string(),
        question: "Pick one".to_string(),
        header: None,
        options: Vec::new(),
        multi_select: false,
    }]
}

fn run_rt<Fut: std::future::Future>(fut: Fut) -> Fut::Output {
    // bgv-allow(current-thread): isolated test runtime driving one bridge future
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    rt.block_on(fut)
}

async fn await_slot_armed(slot: &tokio::sync::Mutex<Option<PendingUserQuestion>>) -> bool {
    for _ in 0..100_000 {
        {
            let guard = slot.lock().await;
            if guard.is_some() {
                return true;
            }
        }
        tokio::task::yield_now().await;
    }
    false
}

#[test]
fn user_question_bridge_delivers_answers_and_clears_slot() {
    run_rt(async {
        let slot: Arc<tokio::sync::Mutex<Option<PendingUserQuestion>>> =
            Arc::new(tokio::sync::Mutex::new(None));
        let cancel = AtomicBool::new(false);
        let seen: Arc<std::sync::Mutex<Vec<String>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_in = seen.clone();
        let send = move |ev: std::result::Result<StreamEvent, String>| {
            if let Ok(StreamEvent::UserQuestion(prompt)) = ev {
                if let Ok(mut ids) = seen_in.lock() {
                    ids.push(prompt.id);
                }
            }
        };
        let slot_driver = slot.clone();
        let driver = tokio::spawn(async move {
            if !await_slot_armed(&slot_driver).await {
                return false;
            }
            for _ in 0..100_000 {
                let taken = { slot_driver.lock().await.take() };
                if let Some((_, tx)) = taken {
                    let _ = tx.send(vec![UserQuestionAnswer {
                        id: "q1".to_string(),
                        selected: vec!["A".to_string()],
                        custom: Some("hi".to_string()),
                    }]);
                    return true;
                }
                tokio::task::yield_now().await;
            }
            false
        });
        let out = tokio::time::timeout(
            std::time::Duration::from_millis(2000),
            run_user_question_bridge(&slot, "uq-t1", bridge_questions(), &send, &cancel),
        )
        .await
        .expect("bridge finishes within budget");
        assert!(driver.await.expect("driver task joins"));
        assert_eq!(
            out,
            r#"{"answers":[{"id":"q1","selected":["A"],"custom":"hi"}]}"#
        );
        assert!(slot.lock().await.is_none(), "slot cleared after answer");
        let ids = seen.lock().map(|v| v.clone()).unwrap_or_default();
        assert_eq!(ids, vec!["uq-t1".to_string()], "prompt event emitted once");
    });
}

#[test]
fn user_question_bridge_aborts_on_cancel_and_clears_slot() {
    run_rt(async {
        let slot: Arc<tokio::sync::Mutex<Option<PendingUserQuestion>>> =
            Arc::new(tokio::sync::Mutex::new(None));
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_driver = cancel.clone();
        let slot_driver = slot.clone();
        let driver = tokio::spawn(async move {
            if await_slot_armed(&slot_driver).await {
                cancel_driver.store(true, Ordering::SeqCst);
                true
            } else {
                false
            }
        });
        let send = |_ev: std::result::Result<StreamEvent, String>| {};
        let out = tokio::time::timeout(
            std::time::Duration::from_millis(2000),
            run_user_question_bridge(&slot, "uq-t2", bridge_questions(), &send, &cancel),
        )
        .await
        .expect("cancel must end bridge promptly, never hang");
        assert!(driver.await.expect("driver joins"));
        assert_eq!(
            out,
            "error: ask_user_question was aborted before the user answered"
        );
        assert!(slot.lock().await.is_none(), "slot cleared after cancel");
    });
}

#[test]
fn user_question_bridge_aborts_when_sender_dropped() {
    run_rt(async {
        let slot: Arc<tokio::sync::Mutex<Option<PendingUserQuestion>>> =
            Arc::new(tokio::sync::Mutex::new(None));
        let cancel = AtomicBool::new(false);
        let slot_driver = slot.clone();
        let driver = tokio::spawn(async move {
            if !await_slot_armed(&slot_driver).await {
                return false;
            }
            let taken = { slot_driver.lock().await.take() };
            taken.is_some()
        });
        let send = |_ev: std::result::Result<StreamEvent, String>| {};
        let out = tokio::time::timeout(
            std::time::Duration::from_millis(2000),
            run_user_question_bridge(&slot, "uq-t3", bridge_questions(), &send, &cancel),
        )
        .await
        .expect("dropped sender must end bridge promptly");
        assert!(driver.await.expect("driver joins"));
        assert_eq!(
            out,
            "error: ask_user_question was aborted before the user answered"
        );
        assert!(slot.lock().await.is_none());
    });
}

#[test]
fn skills_note_renders_dsh_available_skills_catalog() {
    let entries = vec![
        SkillEntry {
            name: "review".to_string(),
            description: "Reviews code".to_string(),
            folder: std::path::PathBuf::from("skills/review"),
        },
        SkillEntry {
            name: "notes".to_string(),
            description: "Note taking".to_string(),
            folder: std::path::PathBuf::from("/opt/notes"),
        },
    ];
    let note = skills_context_note_for_entries(&entries);
    assert!(note.contains("<system-reminder>"), "{note}");
    assert!(note.contains("<available_skills>"), "{note}");
    assert!(note.contains("- `review`: Reviews code"), "{note}");
    assert!(note.contains("- `notes`: Note taking"), "{note}");
    assert!(
        note.contains("call the `skill` tool with the exact skill name"),
        "{note}"
    );
    assert!(
        note.contains("read_skill_ref"),
        "mentions reference reading: {note}"
    );
    assert!(
        !note.contains("read the SKILL.md in a skill's folder"),
        "no filesystem-probing hint: {note}"
    );
}

#[test]
fn every_offered_tool_schema_has_a_specific_monochrome_svg_icon() {
    let specs = tessari_chat_infrastructure::tools::tool_specs();
    assert_eq!(specs.len(), 42);
    for spec in specs {
        let stem = tessari_chat_ui::tool_icons::icon_asset_for_tool(&spec.name);
        assert_ne!(stem, "tool", "{} must map to a specific icon", spec.name);
        let svg = std::str::from_utf8(tessari_chat_ui::tool_icons::tool_icon_bytes(&spec.name))
            .expect("utf8 svg");
        assert!(svg.contains(r#"viewBox="0 0 24 24""#));
        assert!(svg.contains(r#"stroke="currentColor""#));
        assert!(!svg.contains('#'));
    }
}

#[test]
fn request_model_uses_loaded_model_label_not_chat_title() {
    assert_eq!(
        request_model_name("qwen4-35b-a3b-compact", "fallback-model"),
        "qwen4-35b-a3b-compact"
    );
    assert_eq!(
        request_model_name("   ", "fallback-model"),
        "fallback-model"
    );
    assert_ne!(
        request_model_name("loaded-label", "Привет! Загрузи пож"),
        "Привет! Загрузи пож"
    );
}
