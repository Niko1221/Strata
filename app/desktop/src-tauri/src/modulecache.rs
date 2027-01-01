//! Linux AppImage: give GTK absolute paths to its image-loader and input-method modules (#8031, #8580, #7607).
//!
//! The AppImage carries `usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache` and `usr/lib/gtk-3.0/3.0.0/immodules.cache`, and the GTK plugin hook points
//! `GDK_PIXBUF_MODULE_FILE` and `GTK_IM_MODULE_FILE` at them. Both list their modules by bare file name (`"libpixbufloader-svg.so"`, `"im-wayland.so"`),
//! and the compiled-in module directory of the bundled libraries is the build machine's, not the mount's. On Debian 13 and Arch the bare name finds
//! nothing: the first SVG icon GTK has to draw (`image-missing.svg`) aborts the window process, and the Wayland input method is not created.
//!
//! The window process writes a copy of each cache in which a bare name that exists next to the cache (`loaders/` or `immodules/`) is replaced by its
//! absolute path, and points the variable at the copy. Only a variable that already points inside `$APPDIR` is touched (a cache of the person's own
//! stays theirs); nothing is changed outside an AppImage, and a cache that is already absolute is left as it is.
//!
//! Plain std, so the decisions are unit-tested on every platform; only the window process on Linux calls it.

use std::path::{Path, PathBuf};

/// One cache: the variable that names it, the folder beside the cache that holds its modules, and the name of the copy.
pub struct Cache {
    pub var: &'static str,
    pub modules: &'static str,
    pub copy: &'static str,
}

pub const CACHES: &[Cache] = &[
    Cache { var: "GDK_PIXBUF_MODULE_FILE", modules: "loaders", copy: "gdk-pixbuf-loaders.cache" },
    Cache { var: "GTK_IM_MODULE_FILE", modules: "immodules", copy: "gtk-immodules.cache" },
];

/// `STRATA_MODULE_CACHES=off` leaves both variables as the AppImage set them.
const OFF: &str = "off";

/// A line that is exactly one quoted module path (`"im-wayland.so"` or a build-host absolute path like
/// `"/usr/lib/x86_64-linux-gnu/gtk-3.0/3.0.0/immodules/im-fcitx5.so"`): returns the file basename when it names
/// a `.so` module, else None. Description lines have multiple quoted words and mime types do not end with `.so`.
fn module_filename(line: &str) -> Option<&str> {
    let t = line.trim();
    let inner = t.strip_prefix('"')?.strip_suffix('"')?;
    if inner.is_empty() || inner.contains(['"', '\\', ' ']) {
        return None;
    }
    if !inner.contains('/') {
        return Some(inner);
    }
    let base = inner.rsplit('/').next()?;
    (!base.is_empty() && base.ends_with(".so")).then_some(base)
}

/// The cache text with every module line whose basename exists in `modules_dir` written as its absolute path inside
/// `modules_dir`. Already-matching paths are not counted as changes. The count is how many lines changed.
pub fn rewrite(text: &str, modules_dir: &Path, exists: &dyn Fn(&Path) -> bool) -> (String, usize) {
    let mut changed = 0;
    let mut out: Vec<String> = Vec::new();
    for line in text.lines() {
        if let Some(name) = module_filename(line) {
            let full = modules_dir.join(name);
            let want = format!("\"{}\"", full.to_string_lossy());
            let same = line.trim() == want || line.trim().replace('\\', "/") == want.replace('\\', "/");
            if !same && exists(&full) {
                out.push(want);
                changed += 1;
                continue;
            }
        }
        out.push(line.to_string());
    }
    (out.join("\n") + "\n", changed)
}

/// Write `text` to `dir/name` unless it is already there; through a temporary file and a move, so a second window starting at once never reads half a file.
fn write_copy(dir: &Path, name: &str, text: &str) -> Option<PathBuf> {
    std::fs::create_dir_all(dir).ok()?;
    let path = dir.join(name);
    if matches!(std::fs::read_to_string(&path), Ok(have) if have == text) {
        return Some(path);
    }
    let tmp = dir.join(format!("{name}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, text.as_bytes()).ok()?;
    if std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return (std::fs::read_to_string(&path).ok()? == text).then_some(path);
    }
    Some(path)
}

/// The (variable, file) pairs to export: for each cache that the AppImage's hook set to a file inside `$APPDIR` and that has bare module names that
/// exist beside it. Empty outside an AppImage, when the person turned it off, or when nothing needs fixing.
pub fn fixes(env: &dyn Fn(&str) -> Option<String>, dir: &Path) -> Vec<(&'static str, PathBuf)> {
    let mut out = Vec::new();
    if env("STRATA_MODULE_CACHES").as_deref() == Some(OFF) {
        return out;
    }
    let Some(appdir) = env("APPDIR").filter(|a| !a.is_empty()) else { return out };
    for cache in CACHES {
        let Some(file) = env(cache.var).filter(|f| !f.is_empty()) else { continue };
        let file = PathBuf::from(file);
        if !file.starts_with(&appdir) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&file) else { continue };
        let Some(parent) = file.parent() else { continue };
        let (fixed, changed) = rewrite(&text, &parent.join(cache.modules), &|p| p.is_file());
        if changed == 0 {
            continue;
        }
        if let Some(copy) = write_copy(dir, cache.copy, &fixed) {
            out.push((cache.var, copy));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_from(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let owned: Vec<(String, String)> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |k: &str| owned.iter().find(|(a, _)| a == k).map(|(_, v)| v.clone())
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("strata-modulecache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    const PIXBUF: &str = "# GdkPixbuf Image Loader Modules file\n# Automatically generated file, do not edit\n# Created by gdk-pixbuf-query-loaders from gdk-pixbuf-2.42.8\n#\n# LoaderDir = /usr/lib/x86_64-linux-gnu/gdk-pixbuf-2.0/2.10.0/loaders\n#\n\"libpixbufloader-svg.so\"\n\"svg\" 6 \"gdk-pixbuf\" \"Scalable Vector Graphics\" \"LGPL\"\n\"image/svg+xml\" \"image/svg\" \"\"\n\"svg\" \"svgz\" \"\"\n\" <svg\" \"*    \" 100\n\n\"libpixbufloader-gone.so\"\n\"gone\" 1 \"gdk-pixbuf\" \"Missing\" \"LGPL\"\n\n";

    #[test]
    fn a_bare_module_name_that_exists_becomes_its_absolute_path_and_nothing_else_changes() {
        let dir = Path::new("/mnt/app/usr/lib/gdk-pixbuf-2.0/2.10.0/loaders");
        let here = |p: &Path| p.ends_with("libpixbufloader-svg.so");
        let (text, changed) = rewrite(PIXBUF, dir, &here);
        assert_eq!(changed, 1);
        assert!(text.contains(&format!("\"{}\"\n", dir.join("libpixbufloader-svg.so").to_string_lossy())));
        assert!(text.contains("\"libpixbufloader-gone.so\"\n"), "a module that is not there stays as it was");
        // the description lines are untouched
        for keep in ["\"svg\" 6 \"gdk-pixbuf\" \"Scalable Vector Graphics\" \"LGPL\"", "\"image/svg+xml\" \"image/svg\" \"\"", "\"svg\" \"svgz\" \"\"", "\" <svg\" \"*    \" 100"] {
            assert!(text.contains(keep), "{keep}");
        }
        assert!(text.contains("# LoaderDir = /usr/lib/x86_64-linux-gnu"));
    }

    #[test]
    fn an_absolute_cache_pointing_to_the_same_dir_is_not_changed_while_build_host_paths_are_rewritten() {
        let abs = "\"/mnt/libpixbufloader-svg.so\"\n\"svg\" 6 \"x\" \"y\" \"z\"\n";
        let (text, changed) = rewrite(abs, Path::new("/mnt"), &|_| true);
        assert_eq!(changed, 0);
        assert_eq!(text, abs);

        // #12787: a regenerated immodules.cache carrying build-host absolute paths rewrites im-fcitx5.so into $APPDIR.
        let host_abs = "\"/usr/lib/x86_64-linux-gnu/gtk-3.0/3.0.0/immodules/im-fcitx5.so\"\n\"fcitx5\" \"Fcitx5\" \"fcitx5\" \"/usr/share/locale\" \"ja:ko:zh:*\"\n";
        let app_dir = Path::new("/tmp/.mount_Strata/usr/lib/gtk-3.0/3.0.0/immodules");
        let (fixed, count) = rewrite(host_abs, app_dir, &|p| p.ends_with("im-fcitx5.so"));
        assert_eq!(count, 1);
        assert!(fixed.contains(&format!("\"{}\"\n", app_dir.join("im-fcitx5.so").to_string_lossy())));
    }

    fn appimage(name: &str) -> (PathBuf, PathBuf, PathBuf) {
        let root = scratch(name);
        let app = root.join("mount");
        let loaders = app.join("usr/lib/gdk-pixbuf-2.0/2.10.0/loaders");
        let im = app.join("usr/lib/gtk-3.0/3.0.0/immodules");
        std::fs::create_dir_all(&loaders).unwrap();
        std::fs::create_dir_all(&im).unwrap();
        std::fs::write(loaders.join("libpixbufloader-svg.so"), b"x").unwrap();
        std::fs::write(im.join("im-wayland.so"), b"x").unwrap();
        std::fs::write(app.join("usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache"), PIXBUF).unwrap();
        std::fs::write(app.join("usr/lib/gtk-3.0/3.0.0/immodules.cache"), "# GTK+ Input Method Modules file\n\"im-wayland.so\"\n\"wayland\" \"Wayland\" \"gtk30\" \"/usr/share/locale\" \"*\"\n\n").unwrap();
        (root.clone(), app, root.join("copies"))
    }

    #[test]
    fn both_caches_of_an_appimage_get_a_copy_with_absolute_paths_and_the_variables_point_at_it() {
        let (_root, app, copies) = appimage("both");
        let pix = app.join("usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache");
        let imc = app.join("usr/lib/gtk-3.0/3.0.0/immodules.cache");
        let env = env_from(&[("APPDIR", app.to_str().unwrap()), ("GDK_PIXBUF_MODULE_FILE", pix.to_str().unwrap()), ("GTK_IM_MODULE_FILE", imc.to_str().unwrap())]);
        let got = fixes(&env, &copies);
        assert_eq!(got.len(), 2);
        let pixbuf_copy = std::fs::read_to_string(&got.iter().find(|(v, _)| *v == "GDK_PIXBUF_MODULE_FILE").unwrap().1).unwrap();
        let slashes = |s: String| s.replace('\\', "/");      // (Windows spells the joins of this test with both separators)
        assert!(slashes(pixbuf_copy).contains(&format!("\"{}\"", slashes(app.join("usr/lib/gdk-pixbuf-2.0/2.10.0/loaders/libpixbufloader-svg.so").to_string_lossy().to_string()))));
        let im_copy = std::fs::read_to_string(&got.iter().find(|(v, _)| *v == "GTK_IM_MODULE_FILE").unwrap().1).unwrap();
        assert!(slashes(im_copy).contains(&slashes(app.join("usr/lib/gtk-3.0/3.0.0/immodules/im-wayland.so").to_string_lossy().to_string())));
        // the AppImage's own files are not written to
        assert_eq!(std::fs::read_to_string(&pix).unwrap(), PIXBUF);
        // a second start writes the same file again and finds it unchanged
        assert_eq!(fixes(&env, &copies), got);
    }

    #[test]
    fn a_cache_that_is_not_the_appimages_or_a_run_outside_an_appimage_is_left_alone() {
        let (root, app, copies) = appimage("own");
        let pix = app.join("usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache");
        let own = root.join("my-loaders.cache");
        std::fs::write(&own, PIXBUF).unwrap();
        let theirs = env_from(&[("APPDIR", app.to_str().unwrap()), ("GDK_PIXBUF_MODULE_FILE", own.to_str().unwrap())]);
        assert!(fixes(&theirs, &copies).is_empty(), "their own cache stays theirs");
        let outside = env_from(&[("GDK_PIXBUF_MODULE_FILE", pix.to_str().unwrap())]);
        assert!(fixes(&outside, &copies).is_empty(), "not an AppImage");
        let off = env_from(&[("APPDIR", app.to_str().unwrap()), ("GDK_PIXBUF_MODULE_FILE", pix.to_str().unwrap()), ("STRATA_MODULE_CACHES", "off")]);
        assert!(fixes(&off, &copies).is_empty(), "turned off");
        assert!(!copies.exists(), "nothing was written");
    }

    #[test]
    fn a_missing_cache_file_is_skipped() {
        let (_root, app, copies) = appimage("missing");
        let env = env_from(&[("APPDIR", app.to_str().unwrap()), ("GDK_PIXBUF_MODULE_FILE", app.join("usr/nothing.cache").to_str().unwrap())]);
        assert!(fixes(&env, &copies).is_empty());
    }
}
