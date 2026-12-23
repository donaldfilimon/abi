//! Finds the one element a human approved, or refuses.
//!
//! An element matches when its accessibility identifier equals the approved id,
//! or when its role and title joined by a dot do (for example `AXButton.Save`).
//! The whole window tree is searched: a second match, an unreadable element or a
//! tree too large to finish means the target is not proven unique.
use super::super::DesktopError;
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

const MAX_ELEMENTS: usize = 4096;
const SEARCH_TIME: Duration = Duration::from_secs(5);

/// The parts of an accessibility element the search reads.
pub(super) trait Node: Clone + PartialEq {
    fn text(&self, attribute: &'static str) -> Result<Option<String>, DesktopError>;
    fn enabled(&self) -> Result<bool, DesktopError>;
    /// Child elements; more than `limit` is refused rather than cut short.
    fn children(&self, attribute: &'static str, limit: usize) -> Result<Vec<Self>, DesktopError>;
}

/// The single enabled element of `application` that matches `element_id`.
///
/// Nothing has been changed when this fails, so an unreadable tree is reported
/// as [`DesktopError::Refused`] and never as an uncertain effect.
pub(super) fn find_unique<N: Node>(application: &N, element_id: &str) -> Result<N, DesktopError> {
    search(application, element_id).map_err(|failure| match failure {
        DesktopError::Failed => DesktopError::Refused,
        other => other,
    })
}

fn search<N: Node>(application: &N, element_id: &str) -> Result<N, DesktopError> {
    let deadline = Instant::now() + SEARCH_TIME;
    let mut queue = VecDeque::from(application.children("AXWindows", MAX_ELEMENTS)?);
    let mut seen = queue.len();
    let mut found: Option<N> = None;
    while let Some(element) = queue.pop_front() {
        if Instant::now() >= deadline {
            return Err(DesktopError::Refused);
        }
        if matches(&element, element_id)? {
            match &found {
                Some(first) if *first != element => return Err(DesktopError::Refused),
                _ => found = Some(element.clone()),
            }
        }
        let children = element.children("AXChildren", MAX_ELEMENTS - seen)?;
        seen += children.len();
        queue.extend(children);
    }
    let element = found.ok_or(DesktopError::Refused)?;
    if element.enabled()? {
        Ok(element)
    } else {
        Err(DesktopError::Refused)
    }
}

fn matches<N: Node>(element: &N, element_id: &str) -> Result<bool, DesktopError> {
    if element.text("AXIdentifier")?.as_deref() == Some(element_id) {
        return Ok(true);
    }
    let Some(role) = element.text("AXRole")? else {
        return Ok(false);
    };
    let Some(title) = element_id
        .strip_prefix(role.as_str())
        .and_then(|rest| rest.strip_prefix('.'))
    else {
        return Ok(false);
    };
    Ok(!title.is_empty() && element.text("AXTitle")?.as_deref() == Some(title))
}

/// Refuse anything but an empty, ordinary text field.
///
/// Setting a value replaces what is there, so existing text is never overwritten.
pub(super) fn require_empty_text_field<N: Node>(element: &N) -> Result<(), DesktopError> {
    let read = |attribute| {
        element.text(attribute).map_err(|failure| match failure {
            DesktopError::Failed => DesktopError::Refused,
            other => other,
        })
    };
    let role = read("AXRole")?;
    if !matches!(role.as_deref(), Some("AXTextField" | "AXTextArea"))
        || read("AXSubrole")?.as_deref() == Some("AXSecureTextField")
        || read("AXValue")?.is_some_and(|value| !value.is_empty())
    {
        return Err(DesktopError::Refused);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, PartialEq, Default)]
    struct Fake {
        key: u32,
        attributes: Vec<(&'static str, &'static str)>,
        disabled: bool,
        unreadable: bool,
        children: Vec<Fake>,
    }
    impl Node for Fake {
        fn text(&self, attribute: &'static str) -> Result<Option<String>, DesktopError> {
            if self.unreadable {
                return Err(DesktopError::Failed);
            }
            Ok(self
                .attributes
                .iter()
                .find(|(name, _)| *name == attribute)
                .map(|(_, value)| (*value).to_owned()))
        }
        fn enabled(&self) -> Result<bool, DesktopError> {
            Ok(!self.disabled)
        }
        fn children(&self, _: &'static str, limit: usize) -> Result<Vec<Self>, DesktopError> {
            if self.children.len() > limit {
                return Err(DesktopError::Refused);
            }
            Ok(self.children.clone())
        }
    }
    fn element(key: u32, attributes: &[(&'static str, &'static str)]) -> Fake {
        Fake {
            key,
            attributes: attributes.to_vec(),
            ..Fake::default()
        }
    }
    fn app(children: Vec<Fake>) -> Fake {
        Fake {
            children: vec![Fake {
                key: 1,
                children,
                ..Fake::default()
            }],
            ..Fake::default()
        }
    }
    fn found(root: &Fake, id: &str) -> Result<u32, DesktopError> {
        find_unique(root, id).map(|element| element.key)
    }

    #[test]
    fn a_target_matches_by_identifier_or_by_role_and_title() {
        let root = app(vec![
            element(2, &[("AXRole", "AXButton"), ("AXTitle", "Save")]),
            element(3, &[("AXRole", "AXButton"), ("AXIdentifier", "send")]),
        ]);
        assert_eq!(found(&root, "AXButton.Save"), Ok(2));
        assert_eq!(found(&root, "send"), Ok(3));
        for missing in ["AXButton.", "AXButton.Sav", "Save", "AXButton", "SEND"] {
            assert_eq!(found(&root, missing), Err(DesktopError::Refused), "{missing}");
        }
    }

    #[test]
    fn ambiguous_disabled_unreadable_and_oversized_trees_refuse() {
        let save = |key| element(key, &[("AXRole", "AXButton"), ("AXTitle", "Save")]);
        let twice = app(vec![save(2), save(3)]);
        assert_eq!(found(&twice, "AXButton.Save"), Err(DesktopError::Refused));
        // The two forms of an id are one namespace.
        let mixed = app(vec![
            save(2),
            element(3, &[("AXRole", "AXButton"), ("AXIdentifier", "AXButton.Save")]),
        ]);
        assert_eq!(found(&mixed, "AXButton.Save"), Err(DesktopError::Refused));
        // The same element reached twice is still one element.
        assert_eq!(found(&app(vec![save(2), save(2)]), "AXButton.Save"), Ok(2));

        let mut disabled = save(2);
        disabled.disabled = true;
        assert_eq!(
            found(&app(vec![disabled]), "AXButton.Save"),
            Err(DesktopError::Refused)
        );
        let hidden = Fake {
            key: 9,
            unreadable: true,
            ..Fake::default()
        };
        assert_eq!(
            found(&app(vec![save(2), hidden]), "AXButton.Save"),
            Err(DesktopError::Refused)
        );
        let crowd = (0..5000).map(|key| element(key, &[])).collect();
        assert_eq!(found(&app(crowd), "x"), Err(DesktopError::Refused));
    }

    #[test]
    fn only_an_empty_ordinary_text_field_accepts_text() {
        let field = [("AXRole", "AXTextField")];
        assert_eq!(require_empty_text_field(&element(1, &field)), Ok(()));
        let area = [("AXRole", "AXTextArea"), ("AXValue", "")];
        assert_eq!(require_empty_text_field(&element(1, &area)), Ok(()));
        for refused in [
            vec![("AXRole", "AXButton")],
            vec![],
            vec![("AXRole", "AXTextField"), ("AXValue", "draft")],
            vec![("AXRole", "AXTextField"), ("AXSubrole", "AXSecureTextField")],
        ] {
            assert_eq!(
                require_empty_text_field(&element(1, &refused)),
                Err(DesktopError::Refused)
            );
        }
    }
}
