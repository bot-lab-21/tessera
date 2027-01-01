//! Intel Xe2 rules for picked MXFP4 experts.

mod lanes;
mod site;

#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

/// A static cache of leaked values.
pub(crate) type Leaked<K, V> =
    std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<K, &'static V>>>;

/// The cached value for `key`, built once and leaked.
pub(crate) fn leak_cached<K: std::hash::Hash + Eq, V: ?Sized, W: Into<Box<V>>>(
    cache: &'static Leaked<K, V>,
    key: K,
    make: impl FnOnce() -> W,
) -> &'static V {
    let map = cache.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.entry(key).or_insert_with(|| Box::leak(make().into()))
}
