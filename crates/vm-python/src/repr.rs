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

/// A value as a Python expression that evaluates to the same value: no digit is rounded away.
pub(crate) trait PyRepr {
    fn py_repr(&self) -> String;
}

macro_rules! float_repr {
    ($($float:ty),+) => {$(
        impl PyRepr for $float {
            fn py_repr(&self) -> String {
                if self.is_nan() {
                    "float('nan')".into()
                } else if self.is_infinite() {
                    format!("float('{}')", if *self > 0.0 { "inf" } else { "-inf" })
                } else {
                    format!("{self:?}")
                }
            }
        }
    )+};
}
float_repr!(f32, f64);

macro_rules! integer_repr {
    ($($integer:ty),+) => {$(
        impl PyRepr for $integer {
            fn py_repr(&self) -> String {
                self.to_string()
            }
        }
    )+};
}
integer_repr!(i32, i64, u32, u64, usize, std::num::NonZeroUsize);

macro_rules! tuple_repr {
    ($($name:ident)+) => {
        impl<$($name: PyRepr),+> PyRepr for ($($name,)+) {
            fn py_repr(&self) -> String {
                #[allow(non_snake_case)]
                let ($($name,)+) = self;
                format!("({})", [$($name.py_repr()),+].join(", "))
            }
        }
    };
}
tuple_repr!(A B);
tuple_repr!(A B C);
tuple_repr!(A B C D);

impl PyRepr for bool {
    fn py_repr(&self) -> String {
        boolean(*self).into()
    }
}

impl PyRepr for String {
    fn py_repr(&self) -> String {
        if self.contains(['\'', '\\']) || self.contains(char::is_control) {
            format!("{self:?}")
        } else {
            format!("'{self}'")
        }
    }
}

impl<T: PyRepr> PyRepr for Option<T> {
    fn py_repr(&self) -> String {
        self.as_ref().map_or("None".into(), PyRepr::py_repr)
    }
}

impl<T: PyRepr> PyRepr for Vec<T> {
    fn py_repr(&self) -> String {
        let items: Vec<_> = self.iter().map(PyRepr::py_repr).collect();
        format!("[{}]", items.join(", "))
    }
}

/// The `repr` of a class as the call that builds it: every argument of its constructor, each
/// of which is a field of the same name.
macro_rules! class_repr {
    ($class:ident($($field:ident),+ $(,)?)) => {
        impl $crate::repr::PyRepr for $class {
            fn py_repr(&self) -> String {
                let arguments = [$(format!(
                    "{}={}",
                    stringify!($field),
                    $crate::repr::PyRepr::py_repr(&self.$field)
                )),+];
                format!("{}({})", stringify!($class), arguments.join(", "))
            }
        }
    };
}
pub(crate) use class_repr;
