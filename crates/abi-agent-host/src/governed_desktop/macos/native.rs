//! Narrow calls into the macOS Accessibility and window-list interfaces.
//!
//! Names and signatures were checked against the installed SDK headers
//! `HIServices/AXUIElement.h`, `HIServices/AXError.h` and `CoreGraphics/CGWindow.h`.
#![allow(unsafe_code)]
use super::super::DesktopError;
use super::target::Node;
use core_foundation::{
    array::{CFArray, CFArrayRef},
    base::{CFType, CFTypeRef, TCFType},
    boolean::CFBoolean,
    dictionary::CFDictionary,
    number::CFNumber,
    string::{CFString, CFStringRef},
};
use std::ffi::c_void;

type AxError = i32;
const AX_SUCCESS: AxError = 0;
const AX_ILLEGAL_ARGUMENT: AxError = -25201;
const AX_INVALID_ELEMENT: AxError = -25202;
const AX_ATTRIBUTE_UNSUPPORTED: AxError = -25205;
const AX_ACTION_UNSUPPORTED: AxError = -25206;
const AX_API_DISABLED: AxError = -25211;
const AX_NO_VALUE: AxError = -25212;

const WINDOW_LIST_ON_SCREEN_ONLY: u32 = 1;
const NULL_WINDOW: u32 = 0;

/// Longest wait for one reply from the target application.
const MESSAGE_TIMEOUT_SECONDS: f32 = 1.0;

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXIsProcessTrusted() -> u8;
    fn AXUIElementCreateApplication(pid: i32) -> CFTypeRef;
    fn AXUIElementSetMessagingTimeout(element: CFTypeRef, seconds: f32) -> AxError;
    fn AXUIElementCopyAttributeValue(
        element: CFTypeRef,
        attribute: CFStringRef,
        value: *mut CFTypeRef,
    ) -> AxError;
    fn AXUIElementGetAttributeValueCount(
        element: CFTypeRef,
        attribute: CFStringRef,
        count: *mut isize,
    ) -> AxError;
    fn AXUIElementIsAttributeSettable(
        element: CFTypeRef,
        attribute: CFStringRef,
        settable: *mut u8,
    ) -> AxError;
    fn AXUIElementSetAttributeValue(
        element: CFTypeRef,
        attribute: CFStringRef,
        value: CFTypeRef,
    ) -> AxError;
    fn AXUIElementPerformAction(element: CFTypeRef, action: CFStringRef) -> AxError;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    static kCGWindowNumber: CFStringRef;
    static kCGWindowOwnerPID: CFStringRef;
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGWindowListCopyWindowInfo(option: u32, relative_to: u32) -> CFArrayRef;
}

/// Whether Accessibility access is already granted. Never prompts.
pub(super) fn accessibility_allowed() -> bool {
    // SAFETY: takes no arguments and only reads this process's trust state.
    unsafe { AXIsProcessTrusted() != 0 }
}

/// Whether Screen Recording access is already granted. Never prompts.
pub(super) fn screen_capture_allowed() -> bool {
    // SAFETY: takes no arguments; the preflight call only reads the state.
    unsafe { CGPreflightScreenCaptureAccess() }
}

/// Process that owns the on-screen window `id`, if there is one.
pub(super) fn window_owner(id: u32) -> Option<i32> {
    // SAFETY: a copy function; a non-null result is an owned CFArray.
    let windows: CFArray<CFType> = unsafe {
        let list = CGWindowListCopyWindowInfo(WINDOW_LIST_ON_SCREEN_ONLY, NULL_WINDOW);
        if list.is_null() {
            return None;
        }
        CFArray::wrap_under_create_rule(list)
    };
    // SAFETY: both statics are constant CFStrings owned by CoreGraphics.
    let (number, owner) = unsafe {
        (
            CFString::wrap_under_get_rule(kCGWindowNumber),
            CFString::wrap_under_get_rule(kCGWindowOwnerPID),
        )
    };
    windows.iter().find_map(|window| {
        let entry = window.downcast::<CFDictionary>()?;
        (integer(&entry, &number)? == i64::from(id))
            .then(|| integer(&entry, &owner))
            .flatten()
            .and_then(|pid| i32::try_from(pid).ok())
    })
}

fn integer(entry: &CFDictionary, key: &CFString) -> Option<i64> {
    let value = *entry.find(key.as_CFTypeRef().cast::<c_void>())?;
    if value.is_null() {
        return None;
    }
    // SAFETY: window dictionaries hold CF objects; the get rule retains this one.
    unsafe { CFType::wrap_under_get_rule(value.cast()) }
        .downcast::<CFNumber>()?
        .to_i64()
}

/// One retained accessibility element of the approved application.
#[derive(Clone, PartialEq)]
pub(super) struct Element(CFType);

impl Element {
    /// The accessibility root of one running process.
    pub(super) fn application(pid: i32) -> Result<Self, DesktopError> {
        // SAFETY: a create function; a non-null result is an owned element.
        let element = unsafe {
            let raw = AXUIElementCreateApplication(pid);
            if raw.is_null() {
                return Err(DesktopError::Failed);
            }
            CFType::wrap_under_create_rule(raw)
        };
        Self::bounded(element)
    }

    fn bounded(element: CFType) -> Result<Self, DesktopError> {
        // SAFETY: `element` is a live element retained by the wrapper.
        let status = unsafe {
            AXUIElementSetMessagingTimeout(element.as_CFTypeRef(), MESSAGE_TIMEOUT_SECONDS)
        };
        check(status)?;
        Ok(Self(element))
    }

    /// An attribute's value, or `None` when the element has none.
    fn attribute(&self, name: &'static str) -> Result<Option<CFType>, DesktopError> {
        let name = CFString::from_static_string(name);
        let mut value: CFTypeRef = std::ptr::null();
        // SAFETY: live element and name; `value` receives an owned object on success.
        let status = unsafe {
            AXUIElementCopyAttributeValue(
                self.0.as_CFTypeRef(),
                name.as_concrete_TypeRef(),
                &raw mut value,
            )
        };
        if matches!(status, AX_ATTRIBUTE_UNSUPPORTED | AX_NO_VALUE) {
            return Ok(None);
        }
        check(status)?;
        if value.is_null() {
            return Ok(None);
        }
        // SAFETY: a successful copy returned a non-null owned object.
        Ok(Some(unsafe { CFType::wrap_under_create_rule(value) }))
    }

    /// Press the element. The error says whether anything can have happened.
    pub(super) fn press(&self) -> Result<(), DesktopError> {
        let action = CFString::from_static_string("AXPress");
        // SAFETY: live element and action name for the duration of the call.
        effect(unsafe {
            AXUIElementPerformAction(self.0.as_CFTypeRef(), action.as_concrete_TypeRef())
        })
    }

    /// Whether the element accepts a new value.
    pub(super) fn accepts_value(&self) -> Result<bool, DesktopError> {
        let name = CFString::from_static_string("AXValue");
        let mut settable = 0_u8;
        // SAFETY: live element and name; `settable` is a valid Boolean out-pointer.
        let status = unsafe {
            AXUIElementIsAttributeSettable(
                self.0.as_CFTypeRef(),
                name.as_concrete_TypeRef(),
                &raw mut settable,
            )
        };
        if matches!(status, AX_ATTRIBUTE_UNSUPPORTED | AX_NO_VALUE) {
            return Ok(false);
        }
        check(status)?;
        Ok(settable != 0)
    }

    /// Set the element's text. The error says whether anything can have happened.
    pub(super) fn set_value(&self, text: &str) -> Result<(), DesktopError> {
        let name = CFString::from_static_string("AXValue");
        let value = CFString::new(text);
        // SAFETY: live element, name and value for the duration of the call.
        effect(unsafe {
            AXUIElementSetAttributeValue(
                self.0.as_CFTypeRef(),
                name.as_concrete_TypeRef(),
                value.as_CFTypeRef(),
            )
        })
    }
}

impl Node for Element {
    fn text(&self, attribute: &'static str) -> Result<Option<String>, DesktopError> {
        Ok(self
            .attribute(attribute)?
            .and_then(|value| value.downcast::<CFString>())
            .map(|value| value.to_string()))
    }

    fn enabled(&self) -> Result<bool, DesktopError> {
        Ok(self
            .attribute("AXEnabled")?
            .and_then(|value| value.downcast::<CFBoolean>())
            .is_some_and(bool::from))
    }

    fn children(&self, attribute: &'static str, limit: usize) -> Result<Vec<Self>, DesktopError> {
        let name = CFString::from_static_string(attribute);
        let mut count = 0_isize;
        // SAFETY: live element and name; `count` is a valid out-pointer.
        let status = unsafe {
            AXUIElementGetAttributeValueCount(
                self.0.as_CFTypeRef(),
                name.as_concrete_TypeRef(),
                &raw mut count,
            )
        };
        if matches!(status, AX_ATTRIBUTE_UNSUPPORTED | AX_NO_VALUE) || (status == 0 && count == 0) {
            return Ok(Vec::new());
        }
        check(status)?;
        if usize::try_from(count).map_err(|_| DesktopError::Failed)? > limit {
            return Err(DesktopError::Refused);
        }
        let Some(list) = self
            .attribute(attribute)?
            .and_then(|value| value.downcast::<CFArray>())
        else {
            return Ok(Vec::new());
        };
        if usize::try_from(list.len()).map_err(|_| DesktopError::Failed)? > limit {
            return Err(DesktopError::Refused);
        }
        list.iter()
            .map(|child| {
                // SAFETY: child lists hold live elements; the get rule retains each one.
                Self::bounded(unsafe { CFType::wrap_under_get_rule((*child).cast()) })
            })
            .collect()
    }
}

/// Classify a call that only observes.
fn check(status: AxError) -> Result<(), DesktopError> {
    match status {
        AX_SUCCESS => Ok(()),
        AX_API_DISABLED => Err(DesktopError::PermissionDenied),
        _ => Err(DesktopError::Failed),
    }
}

/// Classify a call that acts: only errors raised before delivery are definite.
fn effect(status: AxError) -> Result<(), DesktopError> {
    match status {
        AX_SUCCESS => Ok(()),
        AX_API_DISABLED => Err(DesktopError::PermissionDenied),
        AX_ILLEGAL_ARGUMENT
        | AX_INVALID_ELEMENT
        | AX_ATTRIBUTE_UNSUPPORTED
        | AX_ACTION_UNSUPPORTED => Err(DesktopError::Refused),
        _ => Err(DesktopError::Failed),
    }
}
