//! The library's errors as Python exceptions: the one place that decides their class.

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vm_primitives::Error;

create_exception!(
    vision_metrology,
    ConfigError,
    PyValueError,
    "A setting or an argument has no meaning, whatever the image: a NaN, a range that ends \
     before it starts, an unknown name. Correct the call. An image or an array that cannot be \
     processed is a plain `ValueError`."
);

/// A `ConfigError` for [`Error::InvalidConfig`], and a `ValueError` for every other error.
pub(crate) fn value_error(e: Error) -> PyErr {
    let text = e.to_string();
    with_class_of(&e, text)
}

/// As [`value_error`], with `what` failed in front of the text.
pub(crate) fn value_error_in(what: &str, e: Error) -> PyErr {
    with_class_of(&e, format!("{what}: {e}"))
}

fn with_class_of(e: &Error, text: String) -> PyErr {
    match e {
        Error::InvalidConfig(_) => ConfigError::new_err(text),
        _ => PyValueError::new_err(text),
    }
}
