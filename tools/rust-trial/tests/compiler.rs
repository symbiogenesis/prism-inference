//! Behavioral gates for the compiler analyses required by the pinned nightly.
//!
//! Deliberately use the inherited compiler configuration, without opt-in flags:
//! disabling either analysis must fail compilation before any test can run.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;

use bonsai_rust_trial::{LogitsCache, LogitsSource, SupportsLogitsView, with_logits};

// Flow-sensitive lending: the first borrow escapes only on the occupied path.
// https://blog.rust-lang.org/2026/08/04/enabling-polonius-alpha-on-nightly/
fn existing_or_default(values: &mut HashMap<u8, String>, key: u8) -> &mut String {
    if let Some(value) = values.get_mut(&key) {
        return value;
    }
    values.entry(key).or_default()
}

#[test]
fn polonius_lends_existing_or_new_storage() {
    let mut values = HashMap::from([(1, String::from("existing"))]);
    existing_or_default(&mut values, 1).push('!');
    existing_or_default(&mut values, 2).push_str("new");

    assert_eq!(values.len(), 2);
    assert_eq!(values.get(&1).map(String::as_str), Some("existing!"));
    assert_eq!(values.get(&2).map(String::as_str), Some("new"));
}

struct SlotCache {
    slots: [(u64, Vec<u8>); 2],
}

impl SlotCache {
    fn get_or_insert(&mut self, key: u64, fill: &[u8]) -> &[u8] {
        for (slot_key, value) in &mut self.slots {
            if *slot_key == key {
                return value.as_slice();
            }
        }
        self.slots[0] = (key, fill.to_vec());
        self.slots[0].1.as_slice()
    }
}

#[test]
fn polonius_lends_from_mutable_slice_loop_with_fallback_mutation() {
    let mut cache = SlotCache {
        slots: [(1, b"first".to_vec()), (2, b"second".to_vec())],
    };
    assert_eq!(cache.get_or_insert(2, b"unused"), b"second");
    assert_eq!(cache.get_or_insert(3, b"third"), b"third");
    assert_eq!(cache.get_or_insert(3, b"unused"), b"third");
}

struct StagingEncoder {
    staging: Vec<u8>,
    failed: bool,
}

impl StagingEncoder {
    fn encode_step(&mut self, fail: bool) -> Result<Option<&[u8]>, &'static str> {
        self.staging.clear();
        self.staging.extend_from_slice(b"tile");
        if fail {
            Err("encode failed")
        } else {
            Ok(Some(self.staging.as_slice()))
        }
    }

    // Polonius reclaims `&mut self` on the `Err` arm while lending `payload` on `Ok`.
    fn next_payload(&mut self, fail: bool) -> Result<Option<&[u8]>, &'static str> {
        match self.encode_step(fail) {
            Ok(payload) => Ok(payload),
            Err(err) => {
                self.staging.clear();
                self.failed = true;
                Err(err)
            }
        }
    }
}

#[test]
fn polonius_reclaims_owner_on_result_err_arm_while_lending_ok() {
    let mut encoder = StagingEncoder {
        staging: Vec::new(),
        failed: false,
    };
    assert_eq!(encoder.next_payload(false), Ok(Some(b"tile".as_slice())));
    assert!(!encoder.failed);
    assert_eq!(encoder.next_payload(true), Err("encode failed"));
    assert!(encoder.failed);
    assert_eq!(encoder.staging.as_slice(), b"");
}

// Polonius lets `match map.get_mut(key)` return the occupied borrow directly
// while reborrowing `map` in the vacant arm to allocate and insert the key.
#[expect(
    clippy::option_if_let_else,
    reason = "Exercises inline match expression Polonius lending without an early return."
)]
fn get_or_insert_by_borrowed_key<'a>(
    map: &'a mut BTreeMap<String, Vec<u8>>,
    key: &str,
) -> &'a mut Vec<u8> {
    match map.get_mut(key) {
        Some(existing) => existing,
        None => map.entry(key.to_owned()).or_default(),
    }
}

#[test]
fn polonius_lends_inline_btreemap_get_mut_to_caller() {
    let mut map = BTreeMap::from([(String::from("alpha"), b"a".to_vec())]);
    get_or_insert_by_borrowed_key(&mut map, "alpha").extend_from_slice(b"1");
    get_or_insert_by_borrowed_key(&mut map, "beta").extend_from_slice(b"2");
    assert_eq!(map.get("alpha").map(Vec::as_slice), Some(b"a1".as_slice()));
    assert_eq!(map.get("beta").map(Vec::as_slice), Some(b"2".as_slice()));
}

struct OptionSlotCache {
    cached: Option<(u64, Vec<u8>)>,
}

impl OptionSlotCache {
    // Polonius releases the conditional mutable borrow when the key mismatches so
    // the fallback path can replace `self.cached`.
    fn get_or_replace(&mut self, key: u64, fill: &[u8]) -> &mut Vec<u8> {
        if let Some(entry) = self.cached.as_mut()
            && entry.0 == key
        {
            return &mut entry.1;
        }
        &mut self.cached.insert((key, fill.to_vec())).1
    }
}

#[test]
fn polonius_lends_guarded_option_cache_with_fallback_insert() {
    let mut cache = OptionSlotCache { cached: None };
    cache.get_or_replace(1, b"one").push(b'!');
    assert_eq!(cache.get_or_replace(1, b"unused").as_slice(), b"one!");
    assert_eq!(cache.get_or_replace(2, b"two").as_slice(), b"two");
}

// The recursive opaque return is normalized inside its defining function.
// https://blog.rust-lang.org/2026/08/21/enabling-next-solver-on-nightly/
fn recursive_opaque(recursive: bool) -> impl Debug + PartialEq<u8> {
    if recursive {
        recursive_opaque(false) + 1_u8
    } else {
        0_u8
    }
}

#[test]
fn next_solver_normalizes_recursive_opaque_return() {
    assert_eq!(recursive_opaque(false), 0_u8);
    assert_eq!(recursive_opaque(true), 1_u8);
}

const fn first_logit(values: &[f32]) -> Option<f32> {
    values.first().copied()
}

#[test]
fn next_solver_normalizes_higher_ranked_logits_views() {
    let mut cache = LogitsCache::new(4);
    assert_eq!(with_logits(&mut cache, 5, <[f32]>::len), 4);
    let head: for<'a> fn(&'a [f32]) -> Option<f32> = first_logit;
    let mut pair = (cache, head);
    assert_eq!(pair.apply(5), Some(5.0));
}

// Next-gen trait solver: normalize the output to a slice for every reborrow.
// Polonius lets only the matching row escape the loop, even after a miss.
fn first_matching_logits<S>(source: &mut S, tokens: impl IntoIterator<Item = u16>) -> Option<&[f32]>
where
    S: ?Sized + for<'a> LogitsSource<Output<'a> = &'a [f32]>,
{
    for token in tokens {
        let row = source.evaluate(token);
        if row.first().is_some_and(|&first| first > 1.0) {
            return Some(row);
        }
    }
    None
}

#[test]
fn next_solver_lends_the_first_matching_logits_without_copying() {
    let mut cache = LogitsCache::new(2);
    let storage = cache.evaluate(0).as_ptr();
    let row = first_matching_logits(&mut cache, [0, 1, 2, 3]);
    assert_eq!(row, Some([2.0, 2.5].as_slice()));
    assert_eq!(row.map(<[f32]>::as_ptr), Some(storage));
    assert_eq!(cache.refills(), 3);
    assert_eq!(first_matching_logits(&mut cache, [1, 0]), None);
    assert_eq!(cache.refills(), 5);
}
