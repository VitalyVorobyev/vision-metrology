//! Values as Python prints them, for `__repr__`.

/// `None`, or the value inside the option. Numbers, strings, tuples and vectors print in Rust's
/// debug form as they do in Python; `Some(8)` does not.
pub(crate) fn opt<T: std::fmt::Debug>(value: &Option<T>) -> String {
    match value {
        Some(v) => format!("{v:?}"),
        None => "None".into(),
    }
}

/// `True` or `False`.
pub(crate) fn boolean(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}
