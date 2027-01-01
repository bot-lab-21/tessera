use super::store::{MemoryStore, ResponseStore, StoredResponse};
use serde_json::json;
#[test]
fn memory_store_bounds() {
    let rec = |id: &str, v: u64| StoredResponse {
        id: id.into(),
        response: json!(v),
        input_items: vec![json!({"id": format!("i{v}")})],
    };
    let val = |st: &MemoryStore, id| st.get(id).unwrap().and_then(|r| r.response.as_u64());
    assert_eq!(MemoryStore::default().max_entries, 4_096);
    let zero = MemoryStore::with_capacity(0);
    zero.save(rec("z", 1)).unwrap();
    assert!(val(&zero, "z").is_none() && !zero.delete("z").unwrap());
    let one = MemoryStore::with_capacity(1);
    for (id, v) in [("a", 1), ("a", 2), ("b", 3)] {
        one.save(rec(id, v)).unwrap();
    }
    assert!(val(&one, "a").is_none() && val(&one, "b") == Some(3));
    let store = MemoryStore::with_capacity(2);
    for (id, v) in [("a", 1), ("b", 2), ("c", 3), ("b", 4), ("b", 5), ("b", 6)] {
        store.save(rec(id, v)).unwrap();
    }
    assert!(val(&store, "a").is_none() && store.state.read().unwrap().order.len() <= 4);
    store.save(rec("d", 7)).unwrap();
    assert!(val(&store, "c").is_none() && val(&store, "b") == Some(6));
    assert!(store.delete("b").unwrap() && !store.delete("b").unwrap());
    for (id, v) in [("e", 8), ("b", 9)] {
        store.save(rec(id, v)).unwrap();
    }
    assert!(val(&store, "d").is_none() && val(&store, "e") == Some(8));
    assert_eq!(val(&store, "b"), Some(9));
    assert!(store.delete("e").unwrap() && store.delete("b").unwrap());
    assert!(matches!(store.state.read().unwrap(), s if s.order.is_empty() && s.items.is_empty()));
}
