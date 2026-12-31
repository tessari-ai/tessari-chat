//! `C37` pure search planner tests (`opencode_chat_search`).

use std::time::SystemTime;

use tessari_chat_core::chats::revert::RevertTracker;
use tessari_chat_core::chats::search::{search_messages, SearchDoc};
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

fn mk_msg(chat_id: ChatId, role: Role, text: &str) -> ChatMessage {
    ChatMessage::new(MessageId::new(), chat_id, role, text, SystemTime::now())
        .unwrap_or_else(|e| panic!("valid test message: {e}"))
}

fn docs_for<'a>(chat_id: ChatId, msgs: &'a [ChatMessage]) -> Vec<SearchDoc<'a>> {
    msgs.iter()
        .map(|m| SearchDoc {
            chat_id,
            message_id: m.id(),
            role: m.role(),
            text: m.content(),
        })
        .collect()
}

#[test]
fn opencode_chat_search_unicode_case_insensitive_match_and_snippet_bounds() {
    let chat = ChatId::new();
    let far_prefix = "🚀 Начало длинного контекста ".to_string() + &"слово ".repeat(40);
    let text =
        format!("{far_prefix}Здесь Москва встречается первый раз, а в конце мОсКвА повторяется.");
    let m = mk_msg(chat, Role::Assistant, &text);
    let docs = docs_for(chat, std::slice::from_ref(&m));
    let hits = search_messages("мОсКвА", &docs);
    assert_eq!(hits.len(), 1, "case-insensitive Cyrillic query must match");
    let hit = &hits[0];
    assert_eq!(
        hit.match_count, 2,
        "both differently-cased occurrences counted"
    );
    assert!(
        hit.snippet.contains("«Москва»"),
        "snippet delimits match: {}",
        hit.snippet
    );
    assert!(
        hit.snippet.contains("«мОсКвА»"),
        "second match delimited inside window: {}",
        hit.snippet
    );
    assert!(
        !hit.snippet.contains("🚀"),
        "far-away prefix outside bounded snippet radius: {}",
        hit.snippet
    );
    assert!(
        hit.snippet.starts_with('…'),
        "truncated snippet has leading ellipsis: {}",
        hit.snippet
    );
    assert!(
        hit.snippet.chars().count() <= 2 * 40 + 80,
        "snippet length bounded: {}",
        hit.snippet
    );
    assert!(
        !hit.snippet.contains('\u{FFFD}'),
        "no broken UTF-8 replacement char"
    );
}

#[test]
fn opencode_chat_search_ranked_ordering_match_count_and_earlier_position() {
    let c1 = ChatId::new();
    let c2 = ChatId::new();
    let pad = "padding ".repeat(60);
    let text_a = format!("{pad}needle at end");
    let ma = mk_msg(c1, Role::User, &text_a);
    let mb = mk_msg(
        c2,
        Role::Assistant,
        "needle first and needle second and needle third",
    );
    let mc = mk_msg(c1, Role::System, "needle early in message");
    let (ida, idb, idc) = (ma.id(), mb.id(), mc.id());
    let docs = [
        SearchDoc {
            chat_id: c1,
            message_id: ida,
            role: Role::User,
            text: text_a.as_str(),
        },
        SearchDoc {
            chat_id: c2,
            message_id: idb,
            role: mb.role(),
            text: mb.content(),
        },
        SearchDoc {
            chat_id: c1,
            message_id: idc,
            role: mc.role(),
            text: mc.content(),
        },
    ];
    let hits = search_messages("NEEDLE", &docs);
    assert_eq!(hits.len(), 3, "all three messages match");
    let ids: Vec<MessageId> = hits.iter().map(|h| h.message_id).collect();
    assert_eq!(
        ids,
        vec![idb, idc, ida],
        "3 matches first, then earlier first-match, then later match"
    );
    assert_eq!(hits[0].match_count, 3);
    assert_eq!(hits[0].role, Role::Assistant);
    assert_eq!(hits[0].chat_id, c2);
    assert!(
        hits[0].snippet.contains("«needle»"),
        "query delimited in snippet"
    );
}

#[test]
fn opencode_chat_search_empty_or_blank_query_yields_none() {
    let chat = ChatId::new();
    let m = mk_msg(chat, Role::User, "plain message with needle");
    let docs = docs_for(chat, std::slice::from_ref(&m));
    assert!(
        search_messages("", &docs).is_empty(),
        "empty query yields none"
    );
    assert!(
        search_messages("   \n\t ", &docs).is_empty(),
        "blank query yields none"
    );
    assert!(
        search_messages("absent-token-xyz", &docs).is_empty(),
        "non-matching query yields none"
    );
    assert_eq!(
        search_messages("  needle  ", &docs).len(),
        1,
        "trimmed non-empty query matches"
    );
}

#[test]
fn opencode_chat_search_excludes_staged_revert_hidden_tail_and_scope() {
    let chat_a = ChatId::new();
    let chat_b = ChatId::new();
    let m0 = mk_msg(chat_a, Role::User, "visible query prompt");
    let boundary = mk_msg(chat_a, Role::User, "staged boundary query prompt");
    let hidden1 = mk_msg(chat_a, Role::Assistant, "HIDDEN query query reply");
    let hidden2 = mk_msg(chat_a, Role::Assistant, "HIDDEN2 query tail");
    let msgs_a = vec![
        m0.clone(),
        boundary.clone(),
        hidden1.clone(),
        hidden2.clone(),
    ];
    let b_other = mk_msg(chat_b, Role::User, "other chat query hit");

    let mut tracker = RevertTracker::default();
    tracker
        .stage(chat_a, &msgs_a, boundary.id())
        .unwrap_or_else(|e| panic!("stage revert: {e}"));
    let visible_a = tracker.visible_messages(chat_a, &msgs_a);
    let mut docs = docs_for(chat_a, visible_a);
    docs.extend(docs_for(chat_b, std::slice::from_ref(&b_other)));

    let hits = search_messages("query", &docs);
    let ids: Vec<MessageId> = hits.iter().map(|h| h.message_id).collect();
    assert!(
        !ids.contains(&hidden1.id()),
        "staged hidden assistant message excluded"
    );
    assert!(
        !ids.contains(&hidden2.id()),
        "staged hidden tail second message excluded"
    );
    assert!(
        !ids.contains(&boundary.id()),
        "staged boundary message excluded"
    );
    assert!(
        ids.contains(&m0.id()) && ids.contains(&b_other.id()),
        "visible messages across chats match"
    );

    let scoped: Vec<SearchDoc<'_>> = docs
        .iter()
        .copied()
        .filter(|d| d.chat_id == chat_a)
        .collect();
    let scoped_hits = search_messages("query", &scoped);
    assert_eq!(scoped_hits.len(), 1);
    assert_eq!(scoped_hits[0].message_id, m0.id());

    tracker.clear(chat_a);
    let after_unrevert = tracker.visible_messages(chat_a, &msgs_a);
    let full_docs = docs_for(chat_a, after_unrevert);
    assert_eq!(
        search_messages("query", &full_docs).len(),
        4,
        "after unrevert all four messages visible"
    );
}
