//! Shared dynamic library and symbol loading helpers for `driver` and `nvml` backends.

use libloading::{Library, Symbol};

/// Attempts to dynamically load the first available library from `candidates`.
pub fn load_library_candidates(
    candidates: &[&str],
    label: &str,
) -> std::result::Result<Library, String> {
    let mut last_err = String::new();
    for path in candidates {
        // SAFETY: Loading known system GPU driver/management shared libraries by path/name.
        match unsafe { Library::new(*path) } {
            Ok(lib) => return Ok(lib),
            Err(err) => last_err = err.to_string(),
        }
    }
    Err(format!("{label} not found or failed to load: {last_err}"))
}

/// Resolves a required NUL-terminated symbol `name` from `lib`.
///
/// # Safety
/// Caller must ensure `T` matches the exact C ABI signature of the exported symbol `name`.
pub unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> std::result::Result<T, String> {
    let sym: Symbol<'_, T> = lib.get(name).map_err(|e| {
        format!(
            "{}: {e}",
            String::from_utf8_lossy(name).trim_end_matches('\0')
        )
    })?;
    Ok(*sym)
}

/// Resolves an optional NUL-terminated symbol `name` from `lib`, returning `None` if absent.
///
/// # Safety
/// Caller must ensure `T` matches the exact C ABI signature of the exported symbol `name`.
pub unsafe fn load_opt_sym<T: Copy>(lib: &Library, name: &[u8]) -> Option<T> {
    lib.get::<T>(name).ok().map(|s| *s)
}
