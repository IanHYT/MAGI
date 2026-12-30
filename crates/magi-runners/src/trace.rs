//! Full model transcripts, written only when `MAGI_TRANSCRIPTS` names a folder.

use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

/// One JSON-lines file per model call. Does nothing when tracing is off.
pub struct Trace(Option<File>);

pub fn enabled() -> bool {
    std::env::var_os("MAGI_TRANSCRIPTS").is_some()
}

fn now_ms() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0)
}

impl Trace {
    pub fn open(label: &str) -> Self {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let file = std::env::var_os("MAGI_TRANSCRIPTS").and_then(|dir| {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).ok()?;
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            File::create(dir.join(format!("{}-{seq:03}-{label}.jsonl", now_ms()))).ok()
        });
        Trace(file)
    }

    pub fn write(&mut self, kind: &str, data: Value) {
        if let Some(file) = self.0.as_mut() {
            let _ = writeln!(file, "{}", json!({ "at_ms": now_ms() as u64, "kind": kind, "data": data }));
        }
    }
}
