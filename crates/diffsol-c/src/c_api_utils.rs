use crate::error_c::set_last_error;

pub const DIFFSOL_OK: i32 = 0;
pub const DIFFSOL_ERR: i32 = -1;
pub const DIFFSOL_BAD_ARG: i32 = -2;

pub trait CMapTo<Out> {
    fn c_map_to(self) -> Out;
}

pub trait CMapFrom<In> {
    fn c_map_from(value: In) -> Self;
}

macro_rules! impl_c_map_identity {
    ($t:ty) => {
        impl CMapTo<$t> for $t {
            #[inline]
            fn c_map_to(self) -> $t {
                self
            }
        }

        impl CMapFrom<$t> for $t {
            #[inline]
            fn c_map_from(value: $t) -> Self {
                value
            }
        }
    };
}

impl_c_map_identity!(i32);
impl_c_map_identity!(usize);
impl_c_map_identity!(u64);
impl_c_map_identity!(i64);
impl_c_map_identity!(f64);
impl_c_map_identity!(f32);
impl_c_map_identity!(bool);

impl CMapTo<i32> for bool {
    #[inline]
    fn c_map_to(self) -> i32 {
        if self {
            1
        } else {
            0
        }
    }
}

impl CMapFrom<i32> for bool {
    #[inline]
    fn c_map_from(value: i32) -> Self {
        value != 0
    }
}

#[inline]
pub fn map_get<In, Out>(value: In) -> Out
where
    In: CMapTo<Out>,
{
    value.c_map_to()
}

#[inline]
pub fn map_set<In, Out>(value: In) -> Out
where
    Out: CMapFrom<In>,
{
    Out::c_map_from(value)
}

#[inline]
pub fn invalid_arg_at(msg: &str, file: &'static str, line: u32) -> i32 {
    set_last_error(msg, file, line);
    DIFFSOL_BAD_ARG
}

#[inline]
pub fn error_at(msg: &str, file: &'static str, line: u32) -> i32 {
    set_last_error(msg, file, line);
    DIFFSOL_ERR
}

#[inline]
pub fn null_err_at<T>(ptr: *const T, msg: &str, file: &'static str, line: u32) -> bool {
    if ptr.is_null() {
        set_last_error(msg, file, line);
        true
    } else {
        false
    }
}

/// Return true if `ptr` can point to `len` values of `T`: it is not null unless `len` is zero, it
/// is aligned for `T`, and `len` values fit in memory.
#[inline]
pub fn valid_slice_ptr<T>(ptr: *const T, len: usize) -> bool {
    let fits = len
        .checked_mul(std::mem::size_of::<T>())
        .is_some_and(|bytes| bytes <= isize::MAX as usize);
    (len == 0 || !ptr.is_null()) && ptr.is_aligned() && fits
}

/// [`valid_slice_ptr`] for `f64` values.
#[inline]
pub fn valid_f64_ptr(ptr: *const f64, len: usize) -> bool {
    valid_slice_ptr(ptr, len)
}

#[macro_export]
macro_rules! c_invalid_arg {
    ($msg:expr) => {
        $crate::c_api_utils::invalid_arg_at($msg, file!(), line!())
    };
}

#[macro_export]
macro_rules! c_error {
    ($msg:expr) => {
        $crate::c_api_utils::error_at($msg, file!(), line!())
    };
}

#[macro_export]
macro_rules! c_null_err {
    ($ptr:expr, $msg:expr) => {
        $crate::c_api_utils::null_err_at($ptr, $msg, file!(), line!())
    };
}

#[macro_export]
macro_rules! c_getter_simple {
    ($prefix:ident, $opt_ty:ty, $out_ty:ty, $field:ident) => {
        ::paste::paste! {
            #[doc = "Get a solver option value."]
            #[doc = ""]
            #[doc = "# Safety"]
            #[doc = "`options` must be null or a valid pointer created by this library that is not"]
            #[doc = "freed. `out_value` must be null or valid and writable for one value. The"]
            #[doc = "function rejects a null pointer: it sets the last error and returns an error value."]
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn [<$prefix _get_ $field>](options: *const $opt_ty, out_value: *mut $out_ty) -> i32 {
                if options.is_null() || out_value.is_null() {
                    return $crate::c_invalid_arg!(concat!(
                        "invalid arguments to ",
                        stringify!([<$prefix _get_ $field>])
                    ));
                }
                // SAFETY: `options` is not null (checked above), and the caller guarantees it
                // is a valid pointer created by this library
                let options = unsafe { &*options };
                match options.[<get_ $field>]() {
                    Ok(value) => {
                        let mapped: $out_ty = $crate::c_api_utils::map_get::<_, $out_ty>(value);
                        // SAFETY: `out_value` is not null (checked above), and the caller
                        // guarantees it is valid and writable for one value
                        unsafe {
                            *out_value = mapped;
                        }
                        $crate::c_api_utils::DIFFSOL_OK
                    }
                    Err(err) => $crate::c_error!(&format!("{}", err)),
                }
            }
        }
    };
}

#[macro_export]
macro_rules! c_setter_simple {
    ($prefix:ident, $opt_ty:ty, $in_ty:ty, $field:ident) => {
        ::paste::paste! {
            #[doc = "Set a solver option value."]
            #[doc = ""]
            #[doc = "# Safety"]
            #[doc = "`options` must be null or a valid pointer created by this library that is not"]
            #[doc = "freed. The function rejects a null pointer: it sets the last error and returns an"]
            #[doc = "error value."]
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn [<$prefix _set_ $field>](options: *mut $opt_ty, value: $in_ty) -> i32 {
                if options.is_null() {
                    return $crate::c_invalid_arg!(concat!(
                        "invalid arguments to ",
                        stringify!([<$prefix _set_ $field>])
                    ));
                }
                // SAFETY: `options` is not null (checked above), and the caller guarantees it
                // is a valid pointer created by this library. The setters take `&self` and lock
                // the shared state, so a shared reference is enough
                let options = unsafe { &*options };
                let mapped = $crate::c_api_utils::map_set::<$in_ty, _>(value);
                match options.[<set_ $field>](mapped) {
                    Ok(()) => $crate::c_api_utils::DIFFSOL_OK,
                    Err(err) => $crate::c_error!(&format!("{}", err)),
                }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::valid_f64_ptr;

    #[test]
    fn valid_f64_ptr_checks_null_alignment_and_size() {
        let values = [1.0f64, 2.0];
        let ptr = values.as_ptr();
        assert!(valid_f64_ptr(ptr, 2));
        assert!(valid_f64_ptr(std::ptr::null(), 0));
        assert!(!valid_f64_ptr(std::ptr::null(), 1));
        let misaligned = (ptr as *const u8).wrapping_add(1) as *const f64;
        assert!(!valid_f64_ptr(misaligned, 1));
        assert!(!valid_f64_ptr(misaligned, 0));
        assert!(!valid_f64_ptr(ptr, usize::MAX / 4));
    }
}
