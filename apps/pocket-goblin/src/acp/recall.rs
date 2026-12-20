//! A second, client-readable view of completed turns. Never added to model context.
use super::{json, RpcError, Value};
use std::collections::VecDeque;

const PAGE_BYTES: usize = 4096;
const MAX_TURNS: usize = 1024;

struct Entry {
    index: u64,
    prompt: String,
    answer: String,
}

#[derive(Default)]
pub(super) struct Recall {
    entries: VecDeque<Entry>,
    bytes: usize,
}

impl Recall {
    pub(super) fn record(&mut self, index: u64, prompt: String, answer: &str, cap: usize) -> Value {
        let size = prompt.len() + answer.len();
        let retained = size <= cap;
        if retained {
            while self.bytes > cap - size || self.entries.len() >= MAX_TURNS {
                let old = self.entries.pop_front().unwrap();
                self.bytes -= old.prompt.len() + old.answer.len();
            }
            self.entries.push_back(Entry {
                index,
                prompt,
                answer: answer.to_owned(),
            });
            self.bytes += size;
        }
        json!({
            "turnIndex": index, "retained": retained, "storedBytes": self.bytes,
            "oldestTurn": self.entries.front().map(|entry| entry.index),
        })
    }

    pub(super) fn read(&self, params: &Value) -> Result<Value, RpcError> {
        let index = params["turnIndex"]
            .as_u64()
            .filter(|i| *i > 0)
            .ok_or_else(|| RpcError::invalid("turnIndex must be a positive integer"))?;
        let number = |key: &str, default| match params.get(key) {
            None => Ok(default),
            Some(n) => n
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| RpcError::invalid(format!("invalid {key}"))),
        };
        let offset = number("offsetBytes", 0)?;
        let limit = number("limitBytes", PAGE_BYTES)?;
        if !(4..=PAGE_BYTES).contains(&limit) {
            return Err(RpcError::invalid("limitBytes must be in 4..=4096"));
        }
        let entry = self
            .entries
            .iter()
            .find(|e| e.index == index)
            .ok_or_else(|| RpcError::new(-32001, "turn unavailable", "turn_unavailable"))?;
        let text = match params["field"].as_str() {
            Some("prompt") => &entry.prompt,
            Some("answer") => &entry.answer,
            _ => return Err(RpcError::invalid("field must be prompt or answer")),
        };
        if !text.is_char_boundary(offset) {
            return Err(RpcError::invalid(
                "offsetBytes must be a valid UTF-8 boundary",
            ));
        }
        let mut end = text.len().min(offset.saturating_add(limit));
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        Ok(json!({
            "turnIndex": index, "field": params["field"], "offsetBytes": offset,
            "totalBytes": text.len(), "text": &text[offset..end],
            "nextOffsetBytes": (end < text.len()).then_some(end),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_turn_eviction_and_utf8_pages() {
        let mut history = Recall::default();
        let record = history.record(1, "a🌍b".into(), "OK", 8);
        assert_eq!(record["storedBytes"], 8);
        assert_eq!(
            history.record(2, "too large".into(), "", 8)["retained"],
            false
        );
        let mut q = json!({"turnIndex":1, "field":"prompt", "limitBytes":4});
        for (offset, expected) in [(0, "a"), (1, "🌍"), (5, "b")] {
            q["offsetBytes"] = json!(offset);
            let page = history.read(&q).unwrap();
            assert_eq!(page["text"], expected);
            assert_eq!(
                page["nextOffsetBytes"],
                json!((offset < 5).then_some(offset + expected.len()))
            );
        }
        for bad in [
            json!({"offsetBytes":2}),
            json!({"offsetBytes":99}),
            json!({"limitBytes":3}),
            json!({"limitBytes":4097}),
            json!({"field":"hidden"}),
        ] {
            let mut invalid = q.clone();
            invalid
                .as_object_mut()
                .unwrap()
                .extend(bad.as_object().unwrap().clone());
            assert_eq!(
                history.read(&invalid).unwrap_err().category,
                "invalid_params"
            );
        }
        assert_eq!(history.record(3, "next".into(), "", 8)["storedBytes"], 4);
        assert_eq!(history.read(&q).unwrap_err().category, "turn_unavailable");
    }
}
