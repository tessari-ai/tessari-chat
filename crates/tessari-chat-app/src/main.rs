//! Composition root of tessari-chat.

use std::path::PathBuf;
use std::sync::Arc;

use tessari_chat_app::startup_db::{database_unavailable_message, open_durable_storage_or_log};
use tessari_chat_storage::Storage;
use tessari_chat_types::EngineId;

use tessari_chat_app::{tokio_runtime, Result};

#[path = "db_error_window/mod.rs"]
mod db_error_window;
mod tray_icon_bytes;

use db_error_window::open_db_unavailable_window;

/// Commands the tray menu/thread send to the app.
#[cfg(target_os = "macos")]
#[derive(Debug, Clone, Copy)]
enum TrayCommand {
    /// Bring the (possibly hidden) window back.
    Show,
    /// Terminate the app (the on_app_quit hook shuts the engine down).
    Quit,
}

/// Installs the status-bar tray icon (Show / Quit menu) for the process
/// lifetime. The tray thread only sends [`TrayCommand`]s over a channel; an
/// `App::spawn` task on the main thread applies them, so no `Rc`-bound GPUI
/// handle ever crosses a thread boundary. The tray thread blocks on the
/// menu channel — that is its only job, no runtime worker is occupied.
#[cfg(target_os = "macos")]
fn setup_tray(sender: futures::channel::mpsc::UnboundedSender<TrayCommand>) {
    use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
    use tray_icon::{Icon, TrayIconBuilder, TrayIconEvent};

    // Menu-bar template icon from brand mark `logo-mark.svg` (T + neural mesh):
    // pure black on transparent alpha; macOS tints and inverts it as a template.
    let (rgba, width, height) = tray_icon_bytes::tray_template_rgba();
    let icon = match Icon::from_rgba(rgba, width, height) {
        Ok(icon) => icon,
        Err(error) => {
            eprintln!("tray icon build failed: {error}");
            return;
        }
    };
    let menu = Menu::new();
    let show = MenuItem::with_id("tray-show", "Show tessari-chat", true, None);
    let quit = MenuItem::with_id("tray-quit", "Quit tessari-chat", true, None);
    if menu
        .append_items(&[&show, &PredefinedMenuItem::separator(), &quit])
        .is_err()
    {
        eprintln!("tray menu build failed");
        return;
    }
    let tray = match TrayIconBuilder::new()
        .with_tooltip("tessari-chat")
        // Template icon: macOS tints it like every other status-bar item
        // (and inverts it while the menu is open).
        .with_icon_templated(icon)
        .with_menu(Box::new(menu))
        .with_menu_on_left_click(false)
        .with_menu_on_right_click(true)
        .build()
    {
        Ok(tray) => tray,
        Err(error) => {
            eprintln!("tray install failed: {error}");
            return;
        }
    };
    // Keep the tray alive for the whole process.
    Box::leak(Box::new(tray));

    std::thread::Builder::new()
        .name("tray-events".to_string())
        .spawn(move || {
            let menu_rx = MenuEvent::receiver();
            let tray_rx = TrayIconEvent::receiver();
            let sender = sender;
            while let Ok(event) = menu_rx.recv() {
                while let Ok(click) = tray_rx.try_recv() {
                    if matches!(
                        click,
                        TrayIconEvent::DoubleClick {
                            button: tray_icon::MouseButton::Left,
                            ..
                        }
                    ) {
                        let _ = sender.unbounded_send(TrayCommand::Show);
                    }
                }
                let command = match event.id.as_ref() {
                    "tray-show" => Some(TrayCommand::Show),
                    "tray-quit" => Some(TrayCommand::Quit),
                    _ => None,
                };
                if let Some(command) = command {
                    let quit = matches!(command, TrayCommand::Quit);
                    let _ = sender.unbounded_send(command);
                    if quit {
                        break;
                    }
                }
            }
        })
        .expect("tray event thread");
}

/// Parses `openai:<base_url>:<model>[:<context_tokens>]`.
///
/// The base URL may itself contain a port, so only the colon after the
/// authority separates base and model; a numeric trailing segment is the
/// context window in tokens.
fn parse_engine_env(value: &str) -> Option<(String, String, Option<u64>)> {
    let rest = value.strip_prefix("openai:")?;
    if rest.is_empty() {
        return None;
    }
    let (head, context) = match rest.rsplit_once(':') {
        Some((head, tail)) => match tail.parse::<u64>() {
            Ok(tokens) if !head.is_empty() && tokens > 0 => (head, Some(tokens)),
            _ => (rest, None),
        },
        None => (rest, None),
    };
    let scheme_end = head.find("://")?.checked_add(3)?;
    let authority_and_path = &head[scheme_end..];
    let (authority, model) = authority_and_path.rsplit_once(':')?;
    if authority.is_empty() || model.is_empty() {
        return None;
    }
    let base_url = &head[..scheme_end.checked_add(authority.len())?];
    Some((base_url.to_string(), model.to_string(), context))
}

/// Builds the active engine from configuration.
///
/// `TESSARI_CHAT_ENGINE` env var: `openai:<base_url>:<model>` connects any
/// OpenAI-compatible server (strata, atomic-chat, ollama, LM Studio, llama-server).
/// An optional fourth segment sets the context window in tokens:
/// `openai:<base_url>:<model>:<context_tokens>`.
/// Without it, an echo fallback keeps the chat UX end-to-end.
fn configured_engine() -> (
    Arc<dyn tessari_chat_core::engines::Engine>,
    EngineId,
    String,
) {
    let parse = std::env::var("TESSARI_CHAT_ENGINE")
        .ok()
        .and_then(|value| parse_engine_env(&value));
    match parse {
        Some((base_url, model, context)) => {
            match tessari_chat_infrastructure::engines::OpenAiCompatibleEngine::new(
                EngineId::new("primary"),
                base_url.clone(),
                model.clone(),
            ) {
                Ok(engine) => {
                    let engine = match context {
                        Some(tokens) => engine.with_context_window(tokens),
                        None => engine,
                    };
                    (
                        Arc::new(engine) as Arc<dyn tessari_chat_core::engines::Engine>,
                        EngineId::new("primary"),
                        model,
                    )
                }
                Err(error) => {
                    eprintln!("TESSARI_CHAT_ENGINE ignored: {error}");
                    echo_engine()
                }
            }
        }
        None => echo_engine(),
    }
}

fn echo_engine() -> (
    Arc<dyn tessari_chat_core::engines::Engine>,
    EngineId,
    String,
) {
    (
        Arc::new(tessari_chat_infrastructure::engines::EchoEngine::new(
            "No engine configured yet. Set TESSARI_CHAT_ENGINE=openai:<url>:<model> or connect one in Settings.",
        )),
        EngineId::new("echo"),
        "No model".to_string(),
    )
}

/// Keeps the `on_app_quit` subscription active for the entire app run.
/// (`Subscription` drop marks it `Dropped` and GPUI `App::shutdown` skips non-`Active` entries.)
struct QuitSubscriptionHolder(Option<gpui::Subscription>);

impl gpui::Global for QuitSubscriptionHolder {}

impl Drop for QuitSubscriptionHolder {
    fn drop(&mut self) {
        drop(self.0.take());
    }
}

/// Builds the main `StorageStore` and window from a durably opened `Storage`.
/// Consumes and drops the `Storage` aggregate so no extra service refs stay on the main stack.
fn open_main_window(
    cx: &mut gpui::App,
    storage: Storage,
    layout: tessari_chat_app::data_layout::DataLayout,
) {
    use gpui::AppContext;
    let db_close_handle = storage.close_handle();
    let skill_dirs: Vec<(&'static str, std::path::PathBuf)> = {
        let system = layout.app_base.join("system-skills");
        let _ = std::fs::create_dir_all(&system);
        let installed = layout.skills_dir.clone();
        let _ = std::fs::create_dir_all(&installed);
        vec![("system", system), ("installed", installed)]
    };
    let (engine, engine_id, engine_label) = configured_engine();
    let store = Arc::new(
        tessari_chat_app::StorageStore::new(
            tessari_chat_app::StorageServices {
                chats: storage.chats(),
                skills: storage.skills(),
                engines: storage.engines(),
                model_settings: storage.model_settings(),
                settings: storage.settings(),
                mcp_servers: storage.mcp_servers(),
                cloud_providers: storage.cloud_providers(),
            },
            layout.engines_dir.clone(),
            skill_dirs,
            engine,
            engine_id,
            engine_label,
            tessari_chat_infrastructure::models_discovery::ModelDiscovery::default(),
        )
        .with_ssh_hosts(storage.ssh_hosts())
        .with_plugins_service(storage.plugins()),
    );
    drop(storage);

    let auto_store = store.clone();
    let _autostart_handle = tokio_runtime().spawn(async move {
        if let Err(err) = auto_store.autostart_server().await {
            eprintln!("server auto-start failed: {err}");
        }
    });

    let store_for_quit = Arc::downgrade(&store);
    let quit_sub = cx.on_app_quit(move |_app| {
        let store_weak = store_for_quit.clone();
        let close_handle = db_close_handle.clone();
        async move {
            // Runs inside GPUI's 200 ms SHUTDOWN_TIMEOUT; inner budget is strictly smaller
            // and all tokio/teardown work runs on the shared tokio runtime via `bridge`.
            match tessari_chat_app::bridge(
                tessari_chat_app::startup_db::shutdown_store_and_close_db(
                    move || store_weak.upgrade(),
                    close_handle,
                    std::time::Duration::from_millis(150),
                ),
            )
            .await
            {
                Ok(()) => {}
                Err(error) => eprintln!("graceful DB close on quit did not complete: {error}"),
            }
        }
    });
    cx.set_global(QuitSubscriptionHolder(Some(quit_sub)));

    let bounds = gpui::Bounds::new(
        gpui::point(gpui::px(120.0), gpui::px(90.0)),
        gpui::size(gpui::px(1280.0), gpui::px(840.0)),
    );

    // Tray: right-click (or the Quit item) closes the app; Show/double click brings it back.
    #[cfg(target_os = "macos")]
    {
        let (tray_tx, mut tray_rx) = futures::channel::mpsc::unbounded::<TrayCommand>();
        setup_tray(tray_tx);
        cx.spawn(async move |app| {
            use futures::StreamExt;
            while let Some(command) = tray_rx.next().await {
                match command {
                    TrayCommand::Show => {
                        app.update(|cx| cx.activate(true));
                    }
                    TrayCommand::Quit => {
                        app.update(|cx| cx.quit());
                        break;
                    }
                }
            }
        })
        .detach();
    }

    let media_app_base = layout.app_base.clone();
    cx.open_window(
        gpui::WindowOptions {
            window_bounds: Some(gpui::WindowBounds::Windowed(bounds)),
            titlebar: Some(gpui::TitlebarOptions {
                title: Some(gpui::SharedString::from(tessari_chat_constants::APP_NAME)),
                appears_transparent: true,
                traffic_light_position: Some(gpui::point(gpui::px(14.0), gpui::px(13.0))),
            }),
            window_background: gpui::WindowBackgroundAppearance::Blurred,
            ..Default::default()
        },
        move |window, cx| {
            // Close-to-tray: the red button hides the app instead of tearing the window
            // down; Quit lives in the tray menu (and Cmd+Q still terminates normally).
            window.on_window_should_close(cx, |_, cx| {
                cx.hide();
                false
            });
            let media_store = store.clone();
            let view = cx.new(|cx| tessari_chat_ui::views::RootView::new(store, window, cx));
            tessari_chat_app::media::attach_media_bridge(&view, media_store, media_app_base, cx);
            cx.new(|cx| gpui_component::Root::new(view, window, cx))
        },
    )
    .detach();
}

fn main() -> Result<()> {
    // Composition order: tracing -> config/data root -> durable storage attempt -> UI.
    tessari_chat_observability::init();

    let layout = tessari_chat_app::data_layout::resolve_layout(
        std::env::var(tessari_chat_constants::DATA_ROOT_ENV)
            .ok()
            .as_deref(),
        std::env::var_os("HOME").map(PathBuf::from).as_deref(),
    )
    .unwrap_or_else(|| {
        tessari_chat_app::data_layout::standard_layout(PathBuf::from("/tmp/tessari-chat-dev"))
    });
    let db_dir = layout.db_dir.clone();
    let log_path = layout.logs_dir.join("startup-errors.log");
    if let Some(parent) = db_dir.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    // Fail closed: on durable open error NEVER fall back to an in-memory store.
    let initial_open =
        tokio_runtime().block_on(open_durable_storage_or_log(&db_dir, &log_path, || {
            Storage::open_tessarikv(&db_dir)
        }));
    let (initial_ready, initial_failure_message) = match initial_open {
        Ok(storage) => {
            if let Err(err) = tokio_runtime().block_on(
                tessari_chat_app::data_layout::relocate_legacy_db_dirs(&layout, &storage.engines()),
            ) {
                eprintln!("legacy data folder relocation warning: {err}");
            }
            (Some(storage), None)
        }
        Err(failure) => {
            let msg = database_unavailable_message(&failure.db_dir, &failure.message);
            (None, Some(msg))
        }
    };

    gpui_platform::application().run(move |cx: &mut gpui::App| {
        gpui_component::init(cx);
        tessari_chat_ui::composer_keymap::init(cx);
        // Switch component theme to dark at startup (dark-primary surfaces).
        gpui_component::Theme::change(gpui_component::theme::ThemeMode::Dark, None, cx);
        gpui_component::Theme::update(cx, |theme| {
            theme.colors.caret = gpui::white();
        });

        match (initial_ready, initial_failure_message) {
            (Some(storage), _) => {
                open_main_window(cx, storage, layout.clone());
            }
            (None, Some(message)) => {
                let log_path = layout.logs_dir.join("startup-errors.log");
                open_db_unavailable_window(
                    cx,
                    layout.db_dir.clone(),
                    log_path,
                    layout.clone(),
                    message,
                );
            }
            (None, None) => {
                cx.quit();
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_engine_env;

    #[test]
    fn parses_base_and_model() {
        assert_eq!(
            parse_engine_env("openai:http://127.0.0.1:1337/v1:strata-mini"),
            Some((
                "http://127.0.0.1:1337/v1".to_string(),
                "strata-mini".to_string(),
                None
            ))
        );
    }

    #[test]
    fn parses_optional_context_tokens() {
        assert_eq!(
            parse_engine_env("openai:http://127.0.0.1:1337/v1:strata-mini:262144"),
            Some((
                "http://127.0.0.1:1337/v1".to_string(),
                "strata-mini".to_string(),
                Some(262_144)
            ))
        );
    }

    #[test]
    fn rejects_malformed_values() {
        assert!(parse_engine_env("").is_none());
        assert!(parse_engine_env("openai:").is_none());
        assert!(parse_engine_env("openai:http://only-base").is_none());
        assert!(parse_engine_env("echo:something:else").is_none());
    }
}
