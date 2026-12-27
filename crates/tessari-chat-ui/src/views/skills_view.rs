//! Skills view: registry with Installed / System / Custom tabs, refresh and
//! import/register actions.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::button::Button;
use gpui_component::{h_flex, v_flex};

use crate::app::{Message, SkillsTab};

use super::RootView;

/// The skills panel: tabs, actions and the filtered registry list.
pub(super) fn skills_panel(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let rows: Vec<_> = this
        .state
        .skills
        .iter()
        .filter(|skill| match tab_source(this.state.skills_tab) {
            Some(source) => skill.source == source,
            None => true,
        })
        .cloned()
        .collect();
    v_flex()
        .flex_1()
        .min_h_0()
        .p_6()
        .gap(px(theme.space_4))
        .child(
            h_flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_base()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child("Skills"),
                )
                .child(
                    h_flex()
                        .gap(px(theme.space_2))
                        .child(
                            Button::new("refresh-skills")
                                .outline()
                                .child(super::icon_lead("\u{27f3}", "Refresh"))
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.refresh_skills(cx);
                                })),
                        )
                        .child(
                            Button::new("import-skill")
                                .outline()
                                .child(super::icon_lead("\u{2b07}", "Import…"))
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.import_skill(cx);
                                })),
                        )
                        .child(
                            Button::new("register-skill")
                                .outline()
                                .child(super::icon_lead("\u{29c9}", "Register folder…"))
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.register_custom_skill(cx);
                                })),
                        ),
                ),
        )
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .children(
                    [
                        (SkillsTab::All, "skills-tab-all", "All"),
                        (SkillsTab::Installed, "skills-tab-installed", "Installed"),
                        (SkillsTab::System, "skills-tab-system", "System"),
                        (SkillsTab::Custom, "skills-tab-custom", "Custom"),
                        (SkillsTab::Plugins, "skills-tab-plugin", "Plugin skills"),
                    ]
                    .into_iter()
                    .map(|(tab, sel_id, label)| {
                        super::page_tabs::page_tab_button(
                            sel_id,
                            label,
                            this.state.skills_tab == tab,
                            theme,
                        )
                        .debug_selector(move || sel_id.to_string())
                        .on_click(cx.listener(move |this, _event, _window, cx| {
                            this.dispatch(Message::SelectSkillsTab(tab), cx);
                        }))
                    }),
                ),
        )
        .child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child(
                    "Installed skills are picked up from the skills folder at launch or via Refresh. Custom skills register a folder that contains SKILL.md.",
                ),
        )
        .child(
            v_flex()
                .id("skills-list")
                .flex_1()
                .min_h_0()
                .gap(px(theme.space_2))
                .overflow_y_scroll()
                .children(if this.state.skills_tab == SkillsTab::Plugins {
                    vec![super::skills_plugin_blocks::plugin_blocks_view(this, theme, cx).into_any_element()]
                } else {
                    rows.iter().map(|skill| {
                    let path = skill.path.clone();
                    let sid = crate::skill_toggle::skill_selector_id(&skill.id);
                    let card_sel = format!("skill-card-{sid}");
                    let toggle_sel = format!("skill-toggle-{sid}");
                    let toggle_aria =
                        crate::skill_toggle::skill_toggle_aria_label(skill.enabled, &skill.name);
                    let toggle_id = skill.id.clone();
                    let current_enabled = skill.enabled;
                    let err_sel = format!("skill-error-{sid}");
                    h_flex()
                        .id(format!("skill-card-{}", skill.id))
                        .debug_selector(move || card_sel.clone())
                        .w_full()
                        .items_center()
                        .gap(px(theme.space_3))
                        .rounded(px(theme.radius_card))
                        .bg(t.surface_raised)
                        .border_1()
                        .border_color(t.border)
                        .px_4()
                        .py_3()
                        .child(
                            v_flex()
                                .flex_1()
                                .min_w(px(0.0))
                                .gap(px(2.0))
                                .child(
                                    h_flex()
                                        .gap(px(theme.space_2))
                                        .items_center()
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(t.text_primary)
                                                .child(skill.name.clone()),
                                        )
                                        .child(source_badge(&skill.source, theme))
                                        .children(if skill.source == "plugin" {
                                            let pname = skill.name.split_once(':').map(|(p, _)| p).unwrap_or("").to_string();
                                            let bsel = format!("skill-plugin-badge-{sid}");
                                            Some(
                                                div()
                                                    .id(format!("skill-plugin-badge-{sid}"))
                                                    .debug_selector(move || bsel.clone())
                                                    .rounded(px(4.0))
                                                    .border_1()
                                                    .border_color(t.border)
                                                    .px_1p5()
                                                    .text_xs()
                                                    .text_color(t.text_primary)
                                                    .child(format!("Plugin: {pname}")),
                                            )
                                        } else { None }),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(t.text_secondary)
                                        .child(skill.description.clone()),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(t.text_secondary)
                                        .child(path),
                                )
                                .children(skill.load_error.as_ref().map(|err| {
                                    div()
                                        .debug_selector(move || err_sel.clone())
                                        .text_xs()
                                        .text_color(t.text_primary)
                                        .child(format!("! Load/validation error: {err}"))
                                })),
                        )
                        .child(
                            crate::views::switch_controls::ios_switch(
                                format!("skill-toggle-{}", skill.id),
                                toggle_sel,
                                toggle_aria,
                                current_enabled,
                                true,
                                theme,
                            )
                            .on_click(cx.listener(move |this, _event, _window, cx| {
                                this.toggle_skill(toggle_id.clone(), !current_enabled, cx);
                            })),
                        )
                    })
                    .map(|el| el.into_any_element())
                    .collect::<Vec<_>>()
                }),
        )
}

fn tab_source(tab: SkillsTab) -> Option<&'static str> {
    match tab {
        SkillsTab::All => None,
        SkillsTab::Installed => Some("installed"),
        SkillsTab::System => Some("system"),
        SkillsTab::Custom => Some("custom"),
        SkillsTab::Plugins => Some("plugin"),
    }
}

fn source_badge(source: &str, theme: &crate::theme::Theme) -> impl IntoElement {
    let t = theme.colors;
    div()
        .rounded(px(4.0))
        .px_1p5()
        .py_0p5()
        .text_xs()
        .bg(t.surface_hover)
        .text_color(t.text_secondary)
        .child(source.to_string())
}

/// Local non-color status bar for disabled skill slash notices.
pub(super) fn skill_status_notice_bar(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let Some(text) = this.state.skill_status_notice.clone() else {
        return div().into_any_element();
    };
    let t = theme.colors;
    h_flex()
        .id("skill-status-notice")
        .debug_selector(|| "skill-status-notice".to_string())
        .role(Role::Group)
        .w_full()
        .items_center()
        .gap(px(theme.space_3))
        .px_3()
        .py_2()
        .border_b_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .child(
            div()
                .flex_1()
                .min_w(px(0.0))
                .text_xs()
                .text_color(t.text_primary)
                .child(text),
        )
        .child(
            div()
                .id("skill-status-dismiss")
                .role(Role::Button)
                .aria_label("Dismiss skill notice")
                .cursor_pointer()
                .rounded(px(theme.radius_interactive))
                .px_2()
                .py_1()
                .text_xs()
                .text_color(t.text_primary)
                .child("Dismiss")
                .on_click(cx.listener(|this, _event, _window, cx| {
                    this.dispatch(Message::SkillStatusNotice(None), cx);
                })),
        )
        .into_any_element()
}

impl RootView {
    /// Bridges skill toggle to `ChatStore::set_skill_enabled` off the UI thread and updates cards on reply.
    pub(crate) fn toggle_skill(&mut self, id: String, enabled: bool, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.set_skill_enabled(id, enabled).await {
                Ok(skills) => Message::SkillsLoaded(skills),
                Err(error) => {
                    Message::SkillStatusNotice(Some(format!("Skill toggle failed: {error}")))
                }
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }
}
