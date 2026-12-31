//! C02 UI counter sync tests: immediate on todo_write and protected from stale async disk loads.

use crate::app::{AppState, Message, TaskItem};
use tessari_chat_types::ChatId;

#[test]
fn todo_counter_sync_immediate_and_stale_load_protected() {
    let cid = ChatId::new();
    let other = ChatId::new();
    let mut st = AppState {
        current: Some(cid),
        ..Default::default()
    };

    let initial = vec![TaskItem {
        content: "only old item".to_string(),
        done: false,
    }];
    st.update(Message::ChatTasksLoaded {
        chat_id: cid,
        tasks: initial,
        load_epoch: 0,
    });
    assert_eq!(st.chat_tasks.len(), 1);

    let fresh = vec![
        TaskItem {
            content: "task A".to_string(),
            done: true,
        },
        TaskItem {
            content: "task B".to_string(),
            done: false,
        },
    ];
    st.update(Message::TodoList(fresh.clone()));
    assert_eq!(
        st.chat_tasks.len(),
        2,
        "TodoList updates counter immediately"
    );
    assert_eq!(st.tasks_by_chat.get(&cid).map(|v| v.len()), Some(2));

    // Stale async load started before todo_write lands afterwards: must NOT clobber fresh state.
    let stale = vec![TaskItem {
        content: "only old item".to_string(),
        done: false,
    }];
    st.update(Message::ChatTasksLoaded {
        chat_id: cid,
        tasks: stale,
        load_epoch: 0,
    });
    assert_eq!(
        st.chat_tasks.len(),
        2,
        "stale ChatTasksLoaded must not overwrite newer todo_write counter"
    );
    assert_eq!(st.tasks_by_chat.get(&cid).map(|v| v.len()), Some(2));

    // Loads for another chat still update its cached list without touching current chat counter.
    st.update(Message::ChatTasksLoaded {
        chat_id: other,
        tasks: vec![TaskItem {
            content: "other".to_string(),
            done: false,
        }],
        load_epoch: 0,
    });
    assert_eq!(
        st.chat_tasks.len(),
        2,
        "other chat load leaves current chat tasks alone"
    );
    assert_eq!(st.tasks_by_chat.get(&other).map(|v| v.len()), Some(1));
}

#[test]
fn tasks_bar_sync_two_stale_loads_never_overwrite_fresh_todo_and_new_load_converges() {
    let cid = ChatId::new();
    let mut st = AppState {
        current: Some(cid),
        ..Default::default()
    };
    // Two disk loads started before todo_write (e.g. duplicate SelectChat effects).
    let e1 = st.begin_tasks_load(cid);
    let e2 = st.begin_tasks_load(cid);
    let fresh = vec![
        TaskItem {
            content: "done-1".into(),
            done: true,
        },
        TaskItem {
            content: "open-2".into(),
            done: false,
        },
    ];
    st.update(Message::TodoList(fresh.clone()));
    let stale_old = vec![TaskItem {
        content: "old-only".into(),
        done: false,
    }];

    st.update(Message::ChatTasksLoaded {
        chat_id: cid,
        tasks: stale_old.clone(),
        load_epoch: e1,
    });
    st.update(Message::ChatTasksLoaded {
        chat_id: cid,
        tasks: stale_old,
        load_epoch: e2,
    });
    assert_eq!(
        st.chat_tasks, fresh,
        "no in-flight load started before todo_write may clobber fresh list (even the second one)"
    );

    // A brand-new load started AFTER todo_write must still be accepted (no sticky lockout).
    let e3 = st.begin_tasks_load(cid);
    let latest_disk = vec![
        TaskItem {
            content: "from-disk-new-1".into(),
            done: true,
        },
        TaskItem {
            content: "from-disk-new-2".into(),
            done: true,
        },
        TaskItem {
            content: "from-disk-new-3".into(),
            done: false,
        },
    ];
    st.update(Message::ChatTasksLoaded {
        chat_id: cid,
        tasks: latest_disk.clone(),
        load_epoch: e3,
    });
    assert_eq!(
        st.chat_tasks, latest_disk,
        "fresh load started after todo_write is accepted"
    );
}

#[test]
fn tasks_bar_sync_no_stuck_dirty_flag_across_chat_switches() {
    let cid = ChatId::new();
    let other = ChatId::new();
    let mut st = AppState {
        current: Some(cid),
        ..Default::default()
    };
    st.update(Message::TodoList(vec![TaskItem {
        content: "old-turn-task".into(),
        done: false,
    }]));
    // No ChatTasksLoaded arrived for that dirty mark before user switched away and back:
    st.update(Message::SelectChat(other));
    st.update(Message::SelectChat(cid));
    let e = st.begin_tasks_load(cid);
    let fresh_disk = vec![
        TaskItem {
            content: "fresh-from-kv".into(),
            done: true,
        },
        TaskItem {
            content: "second".into(),
            done: false,
        },
    ];
    st.update(Message::ChatTasksLoaded {
        chat_id: cid,
        tasks: fresh_disk.clone(),
        load_epoch: e,
    });
    assert_eq!(
        st.chat_tasks, fresh_disk,
        "explicit reload after switching chats must not be dropped by a stale latched flag"
    );
}

#[test]
fn tasks_bar_sync_todo_for_chat_targets_turn_chat_not_viewed_chat() {
    let a = ChatId::new();
    let b = ChatId::new();
    let mut st = AppState {
        current: Some(b),
        chat_tasks: vec![TaskItem {
            content: "b-visible".into(),
            done: false,
        }],
        ..Default::default()
    };
    let list_a = vec![
        TaskItem {
            content: "a-1".into(),
            done: true,
        },
        TaskItem {
            content: "a-2".into(),
            done: false,
        },
    ];
    st.update(Message::TodoListForChat {
        chat_id: a,
        tasks: list_a.clone(),
    });
    assert_eq!(
        st.chat_tasks[0].content, "b-visible",
        "background chat A todo_write must not overwrite viewing chat B bar"
    );
    assert_eq!(
        st.tasks_by_chat.get(&a),
        Some(&list_a),
        "chat A cache updated under A, not under current B"
    );

    st.update(Message::SelectChat(a));
    assert_eq!(
        st.chat_tasks, list_a,
        "switching to chat A shows its latest todo list immediately"
    );
}

#[test]
fn tasks_bar_sync_collapsed_bar_label_matches_updated_tasks() {
    let tasks = vec![
        TaskItem {
            content: "x".into(),
            done: true,
        },
        TaskItem {
            content: "y".into(),
            done: true,
        },
        TaskItem {
            content: "z".into(),
            done: false,
        },
    ];
    assert_eq!(
        super::tasks::tasks_toggle_label(&tasks, false),
        "Tasks · 2/3 done   [+]"
    );
    assert_eq!(
        super::tasks::tasks_toggle_label(&tasks, true),
        "Tasks · 2/3 done   [-]"
    );
}
