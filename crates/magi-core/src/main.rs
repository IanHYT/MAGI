use std::path::Path;

use magi_core::db::Store;
use magi_core::mcp::serve_stdio;
use magi_core::CoreError;

#[tokio::main]
async fn main() -> Result<(), CoreError> {
    let db_path = std::env::var("HARNESS_DB").unwrap_or_else(|_| "harness.db".to_string());
    if let Some(parent) = Path::new(&db_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let store = Store::open(&db_path)?;
    store.init()?;
    serve_stdio(store).await
}
