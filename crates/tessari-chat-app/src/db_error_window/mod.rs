//! Fail-closed DB error window composition helper for the binary entry point.

use std::path::PathBuf;

use gpui::AppContext;
use tessari_chat_app::data_layout::DataLayout;
use tessari_chat_app::startup_db::{database_unavailable_message, open_durable_storage_or_log};
use tessari_chat_app::tokio_runtime;
use tessari_chat_storage::Storage;
use tessari_chat_ui::views::db_error::DatabaseUnavailableView;

/// Opens the explicit fail-closed DB error window (`Retry` / `Quit`) -- never starts `StorageStore`.
pub(super) fn open_db_unavailable_window(
    cx: &mut gpui::App,
    db_dir: PathBuf,
    log_path: PathBuf,
    layout: DataLayout,
    initial_message: String,
) {
    let bounds = gpui::Bounds::new(
        gpui::point(gpui::px(120.0), gpui::px(90.0)),
        gpui::size(gpui::px(760.0), gpui::px(360.0)),
    );
    cx.open_window(
        gpui::WindowOptions {
            window_bounds: Some(gpui::WindowBounds::Windowed(bounds)),
            titlebar: Some(gpui::TitlebarOptions {
                title: Some(gpui::SharedString::from("Database unavailable")),
                ..Default::default()
            }),
            ..Default::default()
        },
        move |window, cx| {
            window.on_window_should_close(cx, |_, cx| {
                cx.quit();
                false
            });
            let window_handle = window.window_handle();
            let view_db_dir = db_dir.clone();
            let detail = initial_message.clone();
            let on_retry =
                move |this: &mut DatabaseUnavailableView,
                      _window: &mut gpui::Window,
                      cx: &mut gpui::Context<DatabaseUnavailableView>| {
                    if this.is_retrying() {
                        return;
                    }
                    let attempt_msg = format!("Retrying database open at {}...", db_dir.display());
                    this.set_detail(attempt_msg, cx);
                    this.set_retrying(true, cx);
                    let dir_c = db_dir.clone();
                    let log_c = log_path.clone();
                    let layout_c = layout.clone();
                    let handle = window_handle;
                    cx.spawn(async move |this, cx| {
                        let joined = tokio_runtime()
                            .spawn(async move {
                                let res = open_durable_storage_or_log(&dir_c, &log_c, || {
                                    Storage::open_tessarikv(&dir_c)
                                })
                                .await;
                                match res {
                                    Ok(storage) => {
                                        if let Err(err) =
                                            tessari_chat_app::data_layout::relocate_legacy_db_dirs(
                                                &layout_c,
                                                &storage.engines(),
                                            )
                                            .await
                                        {
                                            eprintln!(
                                                "legacy data folder relocation warning: {err}"
                                            );
                                        }
                                        Ok((storage, layout_c))
                                    }
                                    Err(failure) => Err(failure),
                                }
                            })
                            .await;
                        match joined {
                            Ok(Ok((storage, layout_ready))) => {
                                let _ = handle.update(&mut *cx, move |_any, window, app_cx| {
                                    crate::open_main_window(app_cx, storage, layout_ready);
                                    window.remove_window();
                                });
                            }
                            Ok(Err(failure)) => {
                                let msg =
                                    database_unavailable_message(&failure.db_dir, &failure.message);
                                let _ = this.update(&mut *cx, move |this, cx| {
                                    this.set_detail(msg, cx);
                                });
                            }
                            Err(join_err) => {
                                let msg = format!("Database retry task failed: {join_err}");
                                let _ = this.update(&mut *cx, move |this, cx| {
                                    this.set_detail(msg, cx);
                                });
                            }
                        }
                    })
                    .detach();
                };
            let on_quit =
                |_window: &mut gpui::Window, cx: &mut gpui::Context<DatabaseUnavailableView>| {
                    cx.quit();
                };
            cx.new(|_| {
                DatabaseUnavailableView::new(
                    view_db_dir.display().to_string(),
                    detail,
                    on_retry,
                    on_quit,
                )
            })
        },
    )
    .detach();
}
