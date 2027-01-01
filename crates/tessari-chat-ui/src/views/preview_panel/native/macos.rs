//! macOS `WKWebView` bridge (ephemeral store, no script message handlers into host).

use std::ffi::{c_void, CStr};

use gpui::{Bounds, Pixels, Window};
use objc2::encode::{Encode, Encoding};
use objc2::msg_send;
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject};

use super::{NativePreviewCommand, NativePreviewRect};

// SAFETY: link-only framework declaration (links WebKit.framework so `WKWebView` classes load);
// declares no extern symbols or function signatures.
#[link(name = "WebKit", kind = "framework")]
unsafe extern "C" {}

// macOS supported targets are 64-bit (`CGFloat` = `f64`).
type CGFloat = f64;

#[repr(C)]
struct CGPoint {
    x: CGFloat,
    y: CGFloat,
}

// SAFETY: `repr(C)` layout matches C `CGPoint` with `f64` fields on 64-bit macOS.
unsafe impl Encode for CGPoint {
    const ENCODING: Encoding = Encoding::Struct("CGPoint", &[CGFloat::ENCODING, CGFloat::ENCODING]);
}

#[repr(C)]
struct CGSize {
    width: CGFloat,
    height: CGFloat,
}

// SAFETY: `repr(C)` layout matches C `CGSize` with `f64` fields on 64-bit macOS.
unsafe impl Encode for CGSize {
    const ENCODING: Encoding = Encoding::Struct("CGSize", &[CGFloat::ENCODING, CGFloat::ENCODING]);
}

#[repr(C)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

// SAFETY: `repr(C)` layout matches C `CGRect` (`{CGRect={CGPoint=dd}{CGSize=dd}}`).
unsafe impl Encode for CGRect {
    const ENCODING: Encoding = Encoding::Struct("CGRect", &[CGPoint::ENCODING, CGSize::ENCODING]);
}

fn ns_string_ptr(s: &str) -> Option<*mut AnyObject> {
    let cstr = std::ffi::CString::new(s).ok()?;
    let cls = AnyClass::get(c"NSString")?;
    // SAFETY: `+stringWithUTF8String:` copies NUL-terminated UTF-8 immediately;
    // `cstr` lives across the call; returned NSString is autoreleased in current pool.
    let ptr: *mut AnyObject = unsafe { msg_send![cls, stringWithUTF8String: cstr.as_ptr()] };
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

fn from_ns_string(ptr: *mut AnyObject) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr` is non-null `NSString*` from WebKit getters; `UTF8String`
    // returns NUL-terminated C string alive while `ptr` lives in pool scope.
    let utf8: *const std::os::raw::c_char = unsafe { msg_send![ptr, UTF8String] };
    if utf8.is_null() {
        return None;
    }
    // SAFETY: `utf8` non-null NUL-terminated C string just returned by `UTF8String`.
    unsafe { CStr::from_ptr(utf8) }
        .to_str()
        .ok()
        .map(str::to_owned)
}

fn http_only_url(url: &str) -> bool {
    if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    let lower = url.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// Owns a `WKWebView` attached to a window's `NSView`; removes it from superview on `Drop`.
#[doc(hidden)]
pub struct NativePreviewWebView {
    view: Option<Retained<AnyObject>>,
    superview_ptr: Option<*mut AnyObject>,
    hidden_now: bool,
    last_frame: Option<(f64, f64, f64, f64)>,
}

impl Default for NativePreviewWebView {
    fn default() -> Self {
        Self::new()
    }
}

impl NativePreviewWebView {
    pub fn new() -> Self {
        Self {
            view: None,
            superview_ptr: None,
            hidden_now: true,
            last_frame: None,
        }
    }

    pub fn is_available() -> bool {
        AnyClass::get(c"WKWebView").is_some()
    }

    pub fn sync(
        &mut self,
        window: &mut Window,
        bounds: Bounds<Pixels>,
        visible: bool,
        command: Option<NativePreviewCommand>,
    ) {
        let Ok(handle) = raw_window_handle::HasWindowHandle::window_handle(window) else {
            // Test / headless windows do not expose an AppKit NSView.
            self.hide();
            return;
        };
        let host_ptr = match handle.as_raw() {
            raw_window_handle::RawWindowHandle::AppKit(h) => h.ns_view.as_ptr(),
            _ => {
                self.hide();
                return;
            }
        };
        let rect = NativePreviewRect {
            x: f64::from(f32::from(bounds.origin.x)),
            y_from_top: f64::from(f32::from(bounds.origin.y)),
            w: f64::from(f32::from(bounds.size.width)),
            h: f64::from(f32::from(bounds.size.height)),
        };
        self.sync_host_ptr(host_ptr, rect, visible, command);
    }

    pub fn hide(&mut self) {
        let Some(view) = self.view.as_ref() else {
            return;
        };
        if !self.hidden_now {
            let view_ptr: *mut AnyObject = (&**view as *const AnyObject).cast_mut();
            // SAFETY: `view` is a live retained `WKWebView`; `setHidden:` takes BOOL.
            let _: () = unsafe { msg_send![view_ptr, setHidden: true] };
            self.hidden_now = true;
        }
    }

    pub fn current_url(&self) -> Option<String> {
        let view = self.view.as_ref()?;
        let view_ptr: *mut AnyObject = (&**view as *const AnyObject).cast_mut();
        // SAFETY: `view` alive; `URL` getter returns nullable NSURL* (+0).
        let nsurl: *mut AnyObject = unsafe { msg_send![view_ptr, URL] };
        if nsurl.is_null() {
            return None;
        }
        // SAFETY: `nsurl` non-null NSURL* from WebKit getter, alive in pool scope.
        let abs: *mut AnyObject = unsafe { msg_send![nsurl, absoluteString] };
        from_ns_string(abs)
    }

    pub fn page_title(&self) -> Option<String> {
        let view = self.view.as_ref()?;
        let view_ptr: *mut AnyObject = (&**view as *const AnyObject).cast_mut();
        // SAFETY: `view` alive; `title` getter returns nullable NSString* (+0).
        let title: *mut AnyObject = unsafe { msg_send![view_ptr, title] };
        from_ns_string(title)
    }

    /// Syncs into an explicit `NSView*` host (main-thread native E2E harness).
    ///
    /// # Safety
    /// `host_ns_view` must be a valid live `NSView*` on the main thread and remain
    /// valid for the duration of this call. Must be called on the main thread.
    pub unsafe fn sync_in_native_view(
        &mut self,
        host_ns_view: *mut c_void,
        rect: NativePreviewRect,
        visible: bool,
        command: Option<NativePreviewCommand>,
    ) {
        self.sync_host_ptr(host_ns_view, rect, visible, command);
    }

    pub fn native_view_ptr(&self) -> Option<*mut c_void> {
        self.view
            .as_ref()
            .map(|v| (&**v as *const AnyObject).cast_mut() as *mut c_void)
    }

    fn ensure_created(&mut self) -> bool {
        if self.view.is_some() {
            return true;
        }
        let Some(cfg_cls) = AnyClass::get(c"WKWebViewConfiguration") else {
            return false;
        };
        // SAFETY: `WKWebViewConfiguration +new` returns +1 retained configuration.
        let Some(cfg): Option<Retained<AnyObject>> = (unsafe { msg_send![cfg_cls, new] }) else {
            return false;
        };
        let Some(ds_cls) = AnyClass::get(c"WKWebsiteDataStore") else {
            return false;
        };
        // SAFETY: `+nonPersistentDataStore` returns shared ephemeral data store (+0);
        // `setWebsiteDataStore:` (strong property) retains it on `cfg`.
        let ds_ptr: *mut AnyObject = unsafe { msg_send![ds_cls, nonPersistentDataStore] };
        if ds_ptr.is_null() {
            return false;
        }
        let cfg_ptr: *mut AnyObject = (&*cfg as *const AnyObject).cast_mut();
        // SAFETY: `cfg` is live `WKWebViewConfiguration*`, `ds_ptr` non-null store.
        let _: () = unsafe { msg_send![cfg_ptr, setWebsiteDataStore: ds_ptr] };

        let Some(wk_cls) = AnyClass::get(c"WKWebView") else {
            return false;
        };
        let zero = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: 0.0,
                height: 0.0,
            },
        };
        // SAFETY: `alloc` receiver is `&AnyClass` (`wk_cls`); returns `Allocated<AnyObject>`
        // ownership; `initWithFrame:configuration:` consumes `Allocated` and returns
        // `Option<Retained<AnyObject>>` of same `T` per `msg_send!` family rules.
        let alloc: Allocated<AnyObject> = unsafe { msg_send![wk_cls, alloc] };
        let view: Option<Retained<AnyObject>> =
            unsafe { msg_send![alloc, initWithFrame: zero, configuration: cfg_ptr] };
        if let Some(view) = view {
            let view_ptr: *mut AnyObject = (&*view as *const AnyObject).cast_mut();
            // SAFETY: fresh `WKWebView` retained by `view`; hide until first placed frame.
            let _: () = unsafe { msg_send![view_ptr, setHidden: true] };
            self.view = Some(view);
            self.hidden_now = true;
            true
        } else {
            false
        }
    }

    fn sync_host_ptr(
        &mut self,
        host_ptr: *mut c_void,
        rect: NativePreviewRect,
        visible: bool,
        command: Option<NativePreviewCommand>,
    ) {
        if host_ptr.is_null() || !rect.w.is_finite() || !rect.h.is_finite() {
            self.hide();
            return;
        }
        if !self.ensure_created() {
            return;
        }
        let Some(view) = self.view.as_ref() else {
            return;
        };
        let view_ptr: *mut AnyObject = (&**view as *const AnyObject).cast_mut();
        let host_obj: *mut AnyObject = host_ptr.cast::<AnyObject>();

        if self.superview_ptr != Some(host_obj) {
            // SAFETY: `host_obj` verified non-null `NSView*`; `addSubview:` retains
            // `view_ptr` as subview; view also owned by `self.view` `Retained`.
            let _: () = unsafe { msg_send![host_obj, addSubview: view_ptr] };
            self.superview_ptr = Some(host_obj);
        }

        let w_clean = rect.w.max(0.0);
        let h_clean = rect.h.max(0.0);
        // SAFETY: `host_obj` non-null `NSView*`; `bounds` returns `NSRect` (`CGRect`
        // implements `Encode` with matching `repr(C)` layout); `isFlipped` returns BOOL.
        let host_bounds: CGRect = unsafe { msg_send![host_obj, bounds] };
        // SAFETY: `host_obj` valid `NSView*`; `isFlipped` selector exists on all NSView.
        let flipped: bool = unsafe { msg_send![host_obj, isFlipped] };
        let fx = host_bounds.origin.x + rect.x;
        let fy = if flipped {
            host_bounds.origin.y + rect.y_from_top
        } else {
            host_bounds.origin.y + host_bounds.size.height - (rect.y_from_top + h_clean)
        };
        let key = (fx, fy, w_clean, h_clean);
        if self.last_frame != Some(key) || self.hidden_now {
            let ns_rect = CGRect {
                origin: CGPoint { x: fx, y: fy },
                size: CGSize {
                    width: w_clean,
                    height: h_clean,
                },
            };
            // SAFETY: `view_ptr` live `WKWebView*`; `setFrame:` takes `NSRect` by value
            // encoded via `Encode` for `CGRect` above.
            let _: () = unsafe { msg_send![view_ptr, setFrame: ns_rect] };
            self.last_frame = Some(key);
        }

        if visible && w_clean > 0.0 && h_clean > 0.0 {
            // SAFETY: `view_ptr` live `WKWebView*`; BOOL argument.
            let _: () = unsafe { msg_send![view_ptr, setHidden: false] };
            self.hidden_now = false;
        } else {
            self.hide();
            return;
        }

        if let Some(cmd) = command {
            self.run_command(cmd);
        }
    }

    fn run_command(&mut self, cmd: NativePreviewCommand) {
        let Some(view) = self.view.as_ref() else {
            return;
        };
        let view_ptr: *mut AnyObject = (&**view as *const AnyObject).cast_mut();
        match cmd {
            NativePreviewCommand::Load(url) => self.load_url_now(&url),
            NativePreviewCommand::Back => {
                // SAFETY: `view_ptr` live `WKWebView*`; `goBack` returns nullable WKNavigation*.
                let _: *mut AnyObject = unsafe { msg_send![view_ptr, goBack] };
            }
            NativePreviewCommand::Forward => {
                // SAFETY: `view_ptr` live `WKWebView*`; `goForward` takes no args.
                let _: *mut AnyObject = unsafe { msg_send![view_ptr, goForward] };
            }
            NativePreviewCommand::Reload => {
                // SAFETY: `view_ptr` live `WKWebView*`; `reload` takes no args.
                let _: *mut AnyObject = unsafe { msg_send![view_ptr, reload] };
            }
        }
    }

    fn load_url_now(&mut self, url: &str) {
        if !http_only_url(url) {
            return;
        }
        let Some(view) = self.view.as_ref() else {
            return;
        };
        let Some(ns_str) = ns_string_ptr(url) else {
            return;
        };
        let Some(nsurl_cls) = AnyClass::get(c"NSURL") else {
            return;
        };
        // SAFETY: `+URLWithString:` returns nullable NSURL* (+0 autoreleased) valid in pool.
        let nsurl: *mut AnyObject = unsafe { msg_send![nsurl_cls, URLWithString: ns_str] };
        if nsurl.is_null() {
            return;
        }
        let Some(req_cls) = AnyClass::get(c"NSURLRequest") else {
            return;
        };
        // SAFETY: `+requestWithURL:` returns autoreleased NSURLRequest* in pool scope.
        let req: *mut AnyObject = unsafe { msg_send![req_cls, requestWithURL: nsurl] };
        if req.is_null() {
            return;
        }
        let view_ptr: *mut AnyObject = (&**view as *const AnyObject).cast_mut();
        // SAFETY: `view_ptr` live `WKWebView*`; `loadRequest:` retains request internally;
        // all intermediate autoreleased objects stay alive until function returns.
        let _: *mut AnyObject = unsafe { msg_send![view_ptr, loadRequest: req] };
    }
}

impl Drop for NativePreviewWebView {
    fn drop(&mut self) {
        if let Some(view) = self.view.take() {
            let view_ptr: *mut AnyObject = (&*view as *const AnyObject).cast_mut();
            // SAFETY: `view` still owned by `Retained` here; stop loads, remove from
            // superview (AppKit releases subview reference), then `view` `Retained` drops.
            let _: () = unsafe { msg_send![view_ptr, stopLoading] };
            let _: () = unsafe { msg_send![view_ptr, removeFromSuperview] };
        }
        self.superview_ptr = None;
        self.last_frame = None;
    }
}
