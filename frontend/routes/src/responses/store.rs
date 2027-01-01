//! Storage backends for `/v1/responses` session history.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::sync::RwLock;

/// Error returned by a response store backend.
pub type StoreError = Box<dyn Error + Send + Sync>;

/// One stored response and its accumulated input items.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredResponse {
    pub id: String,
    pub response: Value,
    pub input_items: Vec<Value>,
}

/// Pluggable backend for `/v1/responses` session storage.
pub trait ResponseStore: Send + Sync {
    /// Saves or replaces a record by `record.id`.
    fn save(&self, record: StoredResponse) -> Result<(), StoreError>;

    /// Returns the stored record for `id`, if present.
    fn get(&self, id: &str) -> Result<Option<StoredResponse>, StoreError>;

    /// Removes the record for `id` and reports presence.
    fn delete(&self, id: &str) -> Result<bool, StoreError>;

    /// Returns the stored input or output item with `id`.
    fn item(&self, id: &str) -> Result<Option<Value>, StoreError> {
        Err(format!("this store cannot look up item `{id}`").into())
    }
}

/// Default cap on responses retained in memory.
const DEFAULT_MAX_RESPONSES: usize = 4_096;
const LOCK_ERR: &str = "response store lock poisoned";

/// Input items, then output items, of one record.
fn record_items(record: &StoredResponse) -> impl Iterator<Item = &Value> {
    let output = record.response.get("output").and_then(Value::as_array);
    record
        .input_items
        .iter()
        .chain(output.into_iter().flatten())
}

#[derive(Default)]
pub(super) struct MemoryState {
    pub(super) entries: HashMap<String, (u64, StoredResponse)>,
    pub(super) order: VecDeque<(u64, String)>,
    /// Item id to its newest holding record and place there.
    pub(super) items: HashMap<String, (String, usize)>,
    seq: u64,
}

impl MemoryState {
    fn compact(&mut self) {
        if self.entries.is_empty() {
            self.order.clear();
        } else if self.order.len() > self.entries.len().saturating_mul(2) {
            self.order
                .retain(|(seq, id)| self.entries.get(id).is_some_and(|(cur, _)| cur == seq));
        }
    }

    /// Points the ids of the items of `record` at it.
    fn hold(&mut self, record: &StoredResponse) {
        for (at, item) in record_items(record).enumerate() {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                self.items.insert(id.to_string(), (record.id.clone(), at));
            }
        }
    }

    /// Drops ids that still point at `record` and reports any.
    fn release(&mut self, record: &StoredResponse) -> bool {
        let mut dropped = false;
        for item in record_items(record) {
            if let Some(id) = item.get("id").and_then(Value::as_str)
                && self
                    .items
                    .get(id)
                    .is_some_and(|(owner, _)| *owner == record.id)
            {
                self.items.remove(id);
                dropped = true;
            }
        }
        dropped
    }

    /// Points unmapped item ids at their newest holder.
    fn rehome(&mut self) {
        for (seq, owner) in self.order.iter().rev() {
            let Some((_, record)) = self.entries.get(owner).filter(|(cur, _)| cur == seq) else {
                continue;
            };
            for (at, item) in record_items(record).enumerate() {
                if let Some(id) = item.get("id").and_then(Value::as_str)
                    && !self.items.contains_key(id)
                {
                    self.items.insert(id.to_string(), (owner.clone(), at));
                }
            }
        }
    }
}

/// Bounded in-memory response store for one server process.
pub struct MemoryStore {
    pub(super) max_entries: usize,
    pub(super) state: RwLock<MemoryState>,
}

impl Default for MemoryStore {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_MAX_RESPONSES)
    }
}

impl MemoryStore {
    /// Creates a store holding at most `max_entries` responses.
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            max_entries,
            state: RwLock::default(),
        }
    }
}

impl ResponseStore for MemoryStore {
    fn save(&self, record: StoredResponse) -> Result<(), StoreError> {
        if self.max_entries == 0 {
            return Ok(());
        }
        let mut state = self.state.write().map_err(|_| LOCK_ERR)?;
        state.seq = state.seq.wrapping_add(1);
        let seq = state.seq;
        let id = record.id.clone();
        if let Some((_, old)) = state.entries.remove(&id)
            && state.release(&old)
        {
            state.rehome();
        }
        state.hold(&record);
        state.entries.insert(id.clone(), (seq, record));
        state.order.push_back((seq, id));
        while state.entries.len() > self.max_entries
            && let Some((old_seq, old_id)) = state.order.pop_front()
        {
            if let Entry::Occupied(slot) = state.entries.entry(old_id)
                && slot.get().0 == old_seq
            {
                let (_, old) = slot.remove();
                // Eviction drops only ids unique to the oldest record.
                state.release(&old);
            }
        }
        state.compact();
        Ok(())
    }

    fn get(&self, id: &str) -> Result<Option<StoredResponse>, StoreError> {
        let state = self.state.read().map_err(|_| LOCK_ERR)?;
        Ok(state.entries.get(id).map(|(_, record)| record.clone()))
    }

    fn delete(&self, id: &str) -> Result<bool, StoreError> {
        let mut state = self.state.write().map_err(|_| LOCK_ERR)?;
        let Some((_, old)) = state.entries.remove(id) else {
            return Ok(false);
        };
        if state.release(&old) {
            state.rehome();
        }
        state.compact();
        Ok(true)
    }

    fn item(&self, id: &str) -> Result<Option<Value>, StoreError> {
        let state = self.state.read().map_err(|_| LOCK_ERR)?;
        let Some((owner, at)) = state.items.get(id) else {
            return Ok(None);
        };
        let record = state.entries.get(owner).map(|(_, record)| record);
        Ok(record.and_then(|r| record_items(r).nth(*at)).cloned())
    }
}
