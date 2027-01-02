//! SG-01 project membership and canonical tasklist command tests.

use super::{draw_now, leak, mk_chat, mount_root};
use crate::app::RailFlyout;
use crate::commands::{filter_palette_entries, BUILTIN_COMMANDS};
use crate::tasklist_command::{parse_tasklist_command, TasklistCommand};
use crate::theme::ThemePalette;
use crate::views::test_store::{self};
use gpui::TestAppContext;
use std::collections::BTreeSet;
use tessari_chat_core::chats::ChatProject;
use tessari_chat_types::ProjectId;

#[test]
fn sidebar_and_project_dropdown_lists_show_only_their_project_membership() {
    let pid_a = ProjectId::new();
    let pid_b = ProjectId::new();
    let now = std::time::SystemTime::now();
    let pa = ChatProject::new(pid_a, "Project Alpha".to_string(), now);
    let pb = ChatProject::new(pid_b, "Project Beta".to_string(), now);
    let u1 = mk_chat("Free one", None);
    let u2 = mk_chat("Free two", None);
    let a1 = mk_chat("Alpha one", Some(pid_a));
    let a2 = mk_chat("Alpha two", Some(pid_a));
    let b1 = mk_chat("Beta one", Some(pid_b));
    let (id_u1, id_u2, id_a1, id_a2, id_b1) = (u1.id(), u2.id(), a1.id(), a2.id(), b1.id());
    let all_ids: BTreeSet<String> = [id_u1, id_u2, id_a1, id_a2, id_b1]
        .into_iter()
        .map(|i| i.to_string())
        .collect();
    let expected_u: BTreeSet<String> = [id_u1, id_u2].into_iter().map(|i| i.to_string()).collect();
    let expected_a: BTreeSet<String> = [id_a1, id_a2].into_iter().map(|i| i.to_string()).collect();
    let expected_b: BTreeSet<String> = [id_b1].into_iter().map(|i| i.to_string()).collect();

    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_root(
        &mut cx,
        vec![u1, u2, a1, a2, b1],
        vec![pa, pb],
        ThemePalette::ClassicDark,
    );

    // Expanded sidebar general CHATS section and project sections membership from state contract.
    view.update(vtc, |v, _| {
        let u_set: BTreeSet<String> = v
            .state
            .visible_ungrouped_chats()
            .map(|c| c.id().to_string())
            .collect();
        let pa_set: BTreeSet<String> = v
            .state
            .visible_chats_in(pid_a)
            .map(|c| c.id().to_string())
            .collect();
        let pb_set: BTreeSet<String> = v
            .state
            .visible_chats_in(pid_b)
            .map(|c| c.id().to_string())
            .collect();
        assert_eq!(
            u_set, expected_u,
            "expanded general Chats set == unprojected chats only"
        );
        assert_eq!(
            pa_set, expected_a,
            "expanded project Alpha set == Alpha chats only"
        );
        assert_eq!(
            pb_set, expected_b,
            "expanded project Beta set == Beta chats only"
        );
    });

    // Collapsed sidebar (rail) Chats dropdown and project dropdowns: real rendered menu rows.
    view.update(vtc, |v, cx| {
        v.state.sidebar_collapsed = true;
        cx.notify();
    });
    let menus = [
        (RailFlyout::Chats, "rail-chats-menu", expected_u.clone()),
        (
            RailFlyout::Project(pid_a),
            "rail-project-menu",
            expected_a.clone(),
        ),
        (
            RailFlyout::Project(pid_b),
            "rail-project-menu",
            expected_b.clone(),
        ),
    ];
    let mut rendered_sets = Vec::new();
    for (flyout, menu_sel, expected) in menus {
        view.update(vtc, |v, cx| {
            v.state.rail_flyout = Some(flyout);
            cx.notify();
        });
        vtc.run_until_parked();
        draw_now(vtc);
        assert!(vtc.debug_bounds(menu_sel).is_some(), "menu {menu_sel} open");
        let got: BTreeSet<String> = all_ids
            .iter()
            .filter(|id_s| {
                let sel = format!("rail-flyout-chat-{id_s}");
                vtc.debug_bounds(leak(&sel)).is_some()
            })
            .cloned()
            .collect();
        assert_eq!(
            got, expected,
            "menu {menu_sel} rendered chat membership mismatch"
        );
        rendered_sets.push(got);
    }
    assert!(
        rendered_sets[0].is_disjoint(&rendered_sets[1])
            && rendered_sets[0].is_disjoint(&rendered_sets[2])
            && rendered_sets[1].is_disjoint(&rendered_sets[2]),
        "sets pairwise disjoint"
    );
    let union: BTreeSet<String> = rendered_sets.into_iter().flatten().collect();
    assert_eq!(
        union, all_ids,
        "union of menus equals all chats exactly once"
    );
}

#[test]
fn tasklist_add_command_registered_and_task_list_add_absent() {
    assert!(
        BUILTIN_COMMANDS.iter().any(|(n, _)| *n == "/tasklist-add"),
        "BUILTIN_COMMANDS contains canonical /tasklist-add"
    );
    assert!(
        BUILTIN_COMMANDS.iter().all(|(n, _)| *n != "/task-list-add"),
        "BUILTIN_COMMANDS has 0 canonical /task-list-add rows"
    );

    let entries: Vec<(String, String)> = BUILTIN_COMMANDS
        .iter()
        .map(|(c, d)| ((*c).to_string(), (*d).to_string()))
        .collect();
    for query in ["task", "tasklist", "task-list"] {
        let idxs = filter_palette_entries(query, &entries);
        let names: Vec<&str> = idxs.iter().map(|&i| entries[i].0.as_str()).collect();
        assert!(
            !names.contains(&"/task-list-add"),
            "palette autocomplete for '{query}' does not list /task-list-add: {names:?}"
        );
    }
    let idxs_task = filter_palette_entries("tasklist-add", &entries);
    assert_eq!(
        idxs_task.len(),
        1,
        "autocomplete finds canonical /tasklist-add uniquely"
    );
    assert_eq!(entries[idxs_task[0]].0, "/tasklist-add");

    match parse_tasklist_command("/tasklist-add buy milk") {
        Some(Ok(TasklistCommand::Add { text, position })) => {
            assert_eq!(text, "buy milk");
            assert_eq!(position, None);
        }
        other => panic!("expected /tasklist-add to parse to Add, got {other:?}"),
    }
    assert!(
        parse_tasklist_command("/task-list-add buy milk").is_none(),
        "old hyphenated name no longer parses as tasklist add"
    );

    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_root(
        &mut cx,
        vec![test_store::sample_chat(2)],
        Vec::new(),
        ThemePalette::ClassicDark,
    );
    view.update(vtc, |v, cx| {
        v.palette_open = true;
        cx.notify();
    });
    vtc.run_until_parked();
    let palette_names: Vec<String> = view.read_with(vtc, |v, cx| {
        v.palette_rows(cx).into_iter().map(|r| r.0).collect()
    });
    assert!(
        palette_names.contains(&"/tasklist-add".to_string()),
        "RootView palette_rows contains /tasklist-add"
    );
    assert!(
        !palette_names.contains(&"/task-list-add".to_string()),
        "RootView palette_rows does not list /task-list-add"
    );
    assert!(
        !view.update(vtc, |v, cx| v.try_handle_local_tasklist(
            "/task-list-add old spelling",
            None,
            cx
        )),
        "old spelling returns false from local tasklist handler"
    );
    assert!(
        view.update(vtc, |v, cx| v.try_handle_local_tasklist(
            "/tasklist-add canonical item",
            None,
            cx
        )),
        "canonical /tasklist-add handled locally"
    );
}
