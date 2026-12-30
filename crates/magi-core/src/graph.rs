//! The whole CodeGraph index rolled up to files, for the Graph tab's map.

use crate::CoreError;
use rusqlite::{Connection, OpenFlags};
use serde_json::{json, Value};
use std::path::Path;

pub fn map(repo: &Path) -> Result<Value, CoreError> {
    let db = Connection::open_with_flags(repo.join(".codegraph").join("codegraph.db"), OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let files = db
        .prepare("SELECT path, node_count FROM files ORDER BY path")?
        .query_map([], |r| Ok(json!({ "path": r.get::<_, String>(0)?, "symbols": r.get::<_, i64>(1)? })))?
        .collect::<Result<Vec<_>, _>>()?;
    // "contains" is file-to-its-own-symbols, so it says nothing about how files connect.
    let edges = db
        .prepare(
            "SELECT s.file_path, t.file_path, COUNT(*) FROM edges e \
             JOIN nodes s ON s.id = e.source JOIN nodes t ON t.id = e.target \
             WHERE e.kind <> 'contains' AND s.file_path <> t.file_path GROUP BY 1, 2",
        )?
        .query_map([], |r| {
            Ok(json!({ "from": r.get::<_, String>(0)?, "to": r.get::<_, String>(1)?, "count": r.get::<_, i64>(2)? }))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(json!({ "files": files, "edges": edges }))
}
