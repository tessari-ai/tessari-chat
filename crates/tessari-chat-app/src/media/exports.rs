//! File-side effect helpers (zip, export copy, manifest delete, frame extract) on worker threads.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tessari_chat_ui::views::media::manifest::{
    copy_export_bytes, delete_items_safe, load_manifest,
};
use tessari_chat_ui::views::media::messages::MediaMsg;
use tessari_chat_ui::views::media::zipbuild::build_zip_for_items;

use crate::runtime::tokio_runtime;

use super::MediaBridge;

pub(crate) fn delete_items(b: &Arc<MediaBridge>, item_ids: Vec<String>) {
    b.player.stop();
    let emit = b.emit.clone();
    let root = b.gallery_root.clone();
    tokio_runtime().spawn(async move {
        let res = tokio::task::spawn_blocking(move || {
            let mut m = load_manifest(&root);
            let rep = delete_items_safe(&root, &mut m, &item_ids);
            (m.items, rep)
        })
        .await;
        if let Ok((items, rep)) = res {
            let n_ref = rep.refused.len();
            emit.send(MediaMsg::GalleryLoaded(items));
            if n_ref > 0 {
                emit.send(MediaMsg::EffectNotice(format!(
                    "Deleted {} item(s); kept {} protected by manifest/symlink guard.",
                    rep.deleted_ids.len(),
                    n_ref
                )));
            }
        }
    });
}

pub(crate) fn build_zip(b: &Arc<MediaBridge>, item_ids: Vec<String>, dest: PathBuf) {
    let emit = b.emit.clone();
    let root = b.gallery_root.clone();
    tokio_runtime().spawn(async move {
        let res = tokio::task::spawn_blocking(move || {
            let manifest = load_manifest(&root);
            build_zip_for_items(&dest, &manifest, &item_ids).map(|n| (n, dest))
        })
        .await;
        let msg = match res {
            Ok(Ok((n, p))) => format!("Saved {n} completed item(s) to {}.", p.display()),
            Ok(Err(e)) => format!("Could not create zip: {e}"),
            Err(e) => format!("Zip task failed: {e}"),
        };
        emit.send(MediaMsg::EffectNotice(msg));
    });
}

pub(crate) fn copy_export(b: &Arc<MediaBridge>, item_id: String, dest: PathBuf) {
    let emit = b.emit.clone();
    let root = b.gallery_root.clone();
    tokio_runtime().spawn(async move {
        let dest_msg = dest.clone();
        let res = tokio::task::spawn_blocking(move || {
            let manifest = load_manifest(&root);
            let item = manifest
                .items
                .iter()
                .find(|it| it.id == item_id)
                .ok_or_else(|| "item is not in gallery manifest".to_string())?;
            copy_export_bytes(&item.path, &dest)
        })
        .await;
        let msg = match res {
            Ok(Ok(_)) => format!("Saved copy to {}.", dest_msg.display()),
            Ok(Err(e)) => format!("Could not export item: {e}"),
            Err(e) => format!("Export task failed: {e}"),
        };
        emit.send(MediaMsg::EffectNotice(msg));
    });
}

pub(crate) fn extract_frame(
    b: &Arc<MediaBridge>,
    item_id: String,
    path: PathBuf,
    seconds_milli: u32,
) {
    let emit = b.emit.clone();
    let root = b.gallery_root.clone();
    tokio_runtime().spawn(async move {
        let res = tokio::task::spawn_blocking(move || {
            extract_and_write_frame(&path, seconds_milli, &root, &item_id)
        })
        .await;
        let msg = match res {
            Ok(Ok(p)) => format!("Extracted video frame to {}.", p.display()),
            Ok(Err(e)) => format!("Could not extract video frame: {e}"),
            Err(e) => format!("Frame task failed: {e}"),
        };
        emit.send(MediaMsg::EffectNotice(msg));
    });
}

fn extract_and_write_frame(
    path: &Path,
    seconds_milli: u32,
    root: &Path,
    item_id: &str,
) -> Result<PathBuf, String> {
    use tessari_chat_engine::media_io::container::{
        extract_frame, probe_video, validate_local_input_path, write_rgb_png,
    };

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let in_roots = [parent.canonicalize().map_err(|e| e.to_string())?];
    let canon = validate_local_input_path(path, &in_roots).map_err(|e| e.to_string())?;
    let pr = probe_video(&canon, &in_roots).map_err(|e| e.to_string())?;
    let frame_index = frame_index_for_rate(&pr.avg_frame_rate, seconds_milli)?;
    let img = extract_frame(&canon, frame_index, pr.width, pr.height, &in_roots)
        .map_err(|e| e.to_string())?;
    let frames_dir = root.join("frames");
    std::fs::create_dir_all(&frames_dir).map_err(|e| e.to_string())?;
    let out_dir = frames_dir.canonicalize().map_err(|e| e.to_string())?;
    let out_path = frames_dir.join(format!(
        "{}-{}.png",
        super::recipe::safe_stem(item_id),
        seconds_milli
    ));
    write_rgb_png(&img, &out_path, &[out_dir]).map_err(|e| e.to_string())
}

pub(crate) fn frame_index_for_rate(rate: &str, seconds_milli: u32) -> Result<u32, String> {
    let (n, d) = rate
        .split_once('/')
        .ok_or_else(|| format!("unexpected avg_frame_rate '{rate}'"))?;
    let num: u64 = n
        .parse()
        .map_err(|_| format!("invalid fps numerator '{n}'"))?;
    let den: u64 = d
        .parse()
        .map_err(|_| format!("invalid fps denominator '{d}'"))?;
    if den == 0 || num == 0 {
        return Err(format!("non-positive fps '{rate}'"));
    }
    let scaled = num
        .checked_mul(u64::from(seconds_milli))
        .ok_or_else(|| "frame index overflow".to_string())?;
    let idx = scaled / den.saturating_mul(1000).max(1);
    u32::try_from(idx).map_err(|_| "frame index exceeds u32".to_string())
}
