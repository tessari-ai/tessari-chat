//! Pure event-bubbling model for project row clicks (C20).

/// Whether side action buttons stop click propagation to project row header.
pub fn side_button_stop_propagation() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectRowClickModel {
    pub expanded: bool,
    pub side_action_count: usize,
    pub header_toggle_count: usize,
    pub drill_in: bool,
    pub header_drill_in_count: usize,
}

impl ProjectRowClickModel {
    pub fn new(expanded: bool) -> Self {
        Self {
            expanded,
            side_action_count: 0,
            header_toggle_count: 0,
            drill_in: false,
            header_drill_in_count: 0,
        }
    }

    pub fn click_side_button(&mut self, _button_id: &str) {
        self.side_action_count += 1;
        if side_button_stop_propagation() {
            return;
        }
        self.click_header();
    }

    pub fn click_header(&mut self) {
        self.header_drill_in_count += 1;
        self.drill_in = true;
    }
}
