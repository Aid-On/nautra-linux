//! The names a guest holds on one connection.
//!
//! Linux holds a fid for every name it has looked up, open or not, until it
//! needs the memory back: as many as a source tree has files. The bound is
//! on what they take here, and the ones under a path are found without
//! going through the rest.

use super::FidState;
use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;
use std::path::{Path, PathBuf};

const MAX_BYTES: usize = 64 << 20;

/// What a name takes besides its path, which is held twice.
const OVERHEAD: usize = 320;

#[derive(Default)]
pub(super) struct Fids {
    held: HashMap<u32, FidState>,
    at: BTreeMap<PathBuf, Vec<u32>>,
    bytes: usize,
    listed: Option<u32>,
}

fn cost(path: &Path) -> usize {
    OVERHEAD + 2 * path.as_os_str().len()
}

impl Fids {
    pub(super) fn get(&self, fid: &u32) -> Option<&FidState> {
        self.held.get(fid)
    }

    /// Its path is changed with `move_to`, not through this.
    pub(super) fn get_mut(&mut self, fid: &u32) -> Option<&mut FidState> {
        self.held.get_mut(fid)
    }

    pub(super) fn contains_key(&self, fid: &u32) -> bool {
        self.held.contains_key(fid)
    }

    /// Whether another name with this path may be held.
    pub(super) fn has_room(&self, path: &Path) -> bool {
        cost(path) <= MAX_BYTES.saturating_sub(self.bytes)
    }

    pub(super) fn insert(&mut self, fid: u32, state: FidState) {
        self.remove(&fid);
        self.index(fid, state.rel_path.clone());
        self.held.insert(fid, state);
    }

    pub(super) fn remove(&mut self, fid: &u32) -> Option<FidState> {
        let state = self.held.remove(fid)?;
        self.unindex(*fid, &state.rel_path);
        if self.listed == Some(*fid) {
            self.listed = None;
        }
        Some(state)
    }

    pub(super) fn clear(&mut self) {
        *self = Fids::default();
    }

    pub(super) fn move_to(&mut self, fid: u32, path: PathBuf) {
        let Some(state) = self.held.get_mut(&fid) else {
            return;
        };
        let was = std::mem::replace(&mut state.rel_path, path.clone());
        self.unindex(fid, &was);
        self.index(fid, path);
    }

    /// Every fid held at `path` or beneath it.
    pub(super) fn under(&self, path: &Path) -> Vec<u32> {
        self.at
            .range::<Path, _>((Bound::Included(path), Bound::Unbounded))
            .take_while(|(held, _)| held.starts_with(path))
            .flat_map(|(_, fids)| fids.iter().copied())
            .collect()
    }

    /// Only one directory's listing is kept at a time: that of `fid` from
    /// here on.
    pub(super) fn list_only(&mut self, fid: u32) {
        if let Some(other) = self.listed.filter(|other| *other != fid)
            && let Some(state) = self.held.get_mut(&other)
        {
            state.dir_entries = None;
        }
        self.listed = Some(fid);
    }

    fn index(&mut self, fid: u32, path: PathBuf) {
        self.bytes += cost(&path);
        self.at.entry(path).or_default().push(fid);
    }

    fn unindex(&mut self, fid: u32, path: &Path) {
        self.bytes -= cost(path);
        if let Some(fids) = self.at.get_mut(path) {
            fids.retain(|other| *other != fid);
            if fids.is_empty() {
                self.at.remove(path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(path: &str) -> FidState {
        FidState {
            rel_path: path.into(),
            is_dir: false,
            file: None,
            cow_open: false,
            can_read: false,
            can_write: false,
            invalidated: false,
            dir_entries: None,
            write_approved: false,
        }
    }

    fn sorted(mut fids: Vec<u32>) -> Vec<u32> {
        fids.sort_unstable();
        fids
    }

    #[test]
    fn names_under_a_path_are_those_and_no_others() {
        let mut fids = Fids::default();
        let paths = ["", "a", "a/b", "a/b/c", "a-b", "a.txt", "ab", "b", "a/b"];
        for (fid, path) in paths.iter().enumerate() {
            fids.insert(fid as u32, at(path));
        }
        assert_eq!(sorted(fids.under(Path::new("a"))), [1, 2, 3, 8]);
        assert_eq!(sorted(fids.under(Path::new("a/b"))), [2, 3, 8]);
        assert!(fids.under(Path::new("c")).is_empty());
        fids.move_to(2, "b/new".into());
        assert_eq!(sorted(fids.under(Path::new("a/b"))), [3, 8]);
        assert_eq!(sorted(fids.under(Path::new("b"))), [2, 7]);
        fids.remove(&3);
        fids.insert(8, at("ab/x"));
        assert!(fids.under(Path::new("a/b")).is_empty());
        assert_eq!(sorted(fids.under(Path::new("ab"))), [6, 8]);
    }

    #[test]
    fn what_is_let_go_makes_room() {
        let mut fids = Fids::default();
        let long = "x".repeat(1000);
        let mut held = 0;
        while fids.has_room(Path::new(&long)) {
            fids.insert(held, at(&long));
            held += 1;
        }
        assert!(held > 20_000);
        assert!(!fids.has_room(Path::new(&long)));
        fids.remove(&7);
        assert!(fids.has_room(Path::new(&long)));
        for fid in 0..held {
            fids.remove(&fid);
        }
        assert_eq!((fids.bytes, fids.at.len()), (0, 0));
    }

    #[test]
    fn one_listing_is_kept() {
        let mut fids = Fids::default();
        for fid in [1, 2] {
            fids.insert(fid, at("d"));
        }
        fids.list_only(1);
        fids.get_mut(&1).unwrap().dir_entries = Some(Vec::new());
        fids.list_only(1);
        assert!(fids.get(&1).unwrap().dir_entries.is_some());
        fids.list_only(2);
        assert!(fids.get(&1).unwrap().dir_entries.is_none());
    }
}
