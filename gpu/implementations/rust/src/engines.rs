//! Safe wrappers around the two C bridges.

use std::ffi::{CStr, CString, c_char};
use std::ptr::NonNull;

pub const PIXELS: usize = 3 * 640 * 640;
pub const PREDICTIONS: usize = 84 * 8400;

#[repr(C)]
struct RawDetector {
    _private: [u8; 0],
}

#[repr(C)]
struct RawGenerator {
    _private: [u8; 0],
}

#[link(name = "detector")]
unsafe extern "C" {
    fn detector_open(model_path: *const c_char) -> *mut RawDetector;
    fn detector_run(detector: *mut RawDetector, pixels: *const f32, predictions: *mut f32) -> i64;
    fn detector_close(detector: *mut RawDetector);
    fn detector_error() -> *const c_char;
}

#[link(name = "generator")]
unsafe extern "C" {
    fn generator_open(model_path: *const c_char, max_tokens: i32) -> *mut RawGenerator;
    fn generator_vocabulary(generator: *const RawGenerator) -> i32;
    fn generator_prompt(generator: *mut RawGenerator, tokens: *const i32, count: i32, scores: *mut f32) -> i64;
    fn generator_next(generator: *mut RawGenerator, token: i32, scores: *mut f32) -> i64;
    fn generator_close(generator: *mut RawGenerator);
    fn generator_error() -> *const c_char;
}

pub struct Detector(NonNull<RawDetector>);

impl Detector {
    pub fn open(model_path: &str) -> Self {
        let path = CString::new(model_path).unwrap();
        let raw = unsafe { detector_open(path.as_ptr()) };
        Self(NonNull::new(raw).unwrap_or_else(|| panic!("{}", message(unsafe { detector_error() }))))
    }

    /// Returns the nanoseconds spent inside the engine.
    pub fn run(&mut self, pixels: &[f32], predictions: &mut [f32]) -> u64 {
        assert!(pixels.len() == PIXELS && predictions.len() == PREDICTIONS);
        let ns = unsafe { detector_run(self.0.as_ptr(), pixels.as_ptr(), predictions.as_mut_ptr()) };
        u64::try_from(ns).unwrap_or_else(|_| panic!("{}", message(unsafe { detector_error() })))
    }
}

impl Drop for Detector {
    fn drop(&mut self) {
        unsafe { detector_close(self.0.as_ptr()) }
    }
}

pub struct Generator {
    raw: NonNull<RawGenerator>,
    vocabulary: usize,
}

impl Generator {
    pub fn open(model_path: &str, max_tokens: i32) -> Self {
        let path = CString::new(model_path).unwrap();
        let raw = unsafe { generator_open(path.as_ptr(), max_tokens) };
        let raw = NonNull::new(raw).unwrap_or_else(|| panic!("{}", message(unsafe { generator_error() })));
        Self { raw, vocabulary: unsafe { generator_vocabulary(raw.as_ptr()) } as usize }
    }

    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// Returns the nanoseconds spent inside the engine.
    pub fn prompt(&mut self, tokens: &[i32], scores: &mut [f32]) -> u64 {
        assert_eq!(scores.len(), self.vocabulary);
        let count = tokens.len() as i32;
        checked(unsafe { generator_prompt(self.raw.as_ptr(), tokens.as_ptr(), count, scores.as_mut_ptr()) })
    }

    /// Returns the nanoseconds spent inside the engine.
    pub fn next(&mut self, token: i32, scores: &mut [f32]) -> u64 {
        assert_eq!(scores.len(), self.vocabulary);
        checked(unsafe { generator_next(self.raw.as_ptr(), token, scores.as_mut_ptr()) })
    }
}

impl Drop for Generator {
    fn drop(&mut self) {
        unsafe { generator_close(self.raw.as_ptr()) }
    }
}

fn checked(ns: i64) -> u64 {
    u64::try_from(ns).unwrap_or_else(|_| panic!("{}", message(unsafe { generator_error() })))
}

fn message(text: *const c_char) -> String {
    unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
}
