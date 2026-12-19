//! Minimal MCP stdio client: newline-delimited JSON-RPC 2.0, protocol 2025-06-18.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

pub struct McpClient {
    _child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    next_id: i64,
}

impl McpClient {
    /// Start `program args` in `cwd` (also its PYTHONPATH) and complete the initialize handshake.
    pub async fn spawn(program: &str, args: &[&str], cwd: &str, client_name: &str) -> Result<Self> {
        let mut command = Command::new(program);
        command
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit())
            .kill_on_drop(true);
        if !cwd.is_empty() {
            command.current_dir(cwd);
            let sep = if cfg!(windows) { ";" } else { ":" };
            let py_path = match std::env::var("PYTHONPATH") {
                Ok(existing) if !existing.is_empty() => format!("{cwd}{sep}{existing}"),
                _ => cwd.to_string(),
            };
            command.env("PYTHONPATH", py_path);
        }
        let mut child = command.spawn().with_context(|| format!("spawning {program}"))?;
        let stdin = child.stdin.take().ok_or_else(|| anyhow!("MCP server has no stdin"))?;
        let stdout = BufReader::new(child.stdout.take().ok_or_else(|| anyhow!("MCP server has no stdout"))?).lines();
        let mut client = Self { _child: child, stdin, stdout, next_id: 0 };
        client
            .request(
                "initialize",
                json!({"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": client_name, "version": env!("CARGO_PKG_VERSION")}}),
            )
            .await?;
        client.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).await?;
        Ok(client)
    }

    /// List advertised tool names from the MCP server.
    pub async fn list_tools(&mut self) -> Result<Vec<String>> {
        let result = self.request("tools/list", json!({})).await?;
        Ok(result["tools"]
            .as_array()
            .map(|tools| {
                tools
                    .iter()
                    .filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default())
    }

    async fn send(&mut self, message: Value) -> Result<()> {
        let mut line = serde_json::to_vec(&message)?;
        line.push(b'\n');
        self.stdin.write_all(&line).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    pub async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        self.next_id += 1;
        let id = self.next_id;
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})).await?;
        while let Some(line) = self.stdout.next_line().await? {
            let message: Value = serde_json::from_str(&line)?;
            if message.get("id").and_then(Value::as_i64) == Some(id) {
                if let Some(error) = message.get("error") {
                    bail!("MCP error from {method}: {error}");
                }
                return Ok(message["result"].clone());
            }
        }
        bail!("MCP server closed its output")
    }

    /// Call a tool; an `isError` result becomes an error carrying the tool's payload.
    ///
    /// Supports both MCP 2025-06-18 `structuredContent` responses (PocketTl0n, goblin-gdk) and
    /// MCP 2024-11-05 JSON-in-`content[0].text` responses (`python -m wsi mcp`).
    pub async fn call_tool(&mut self, name: &str, arguments: Value) -> Result<Value> {
        let result = self.request("tools/call", json!({"name": name, "arguments": arguments})).await?;
        if result.get("isError").and_then(Value::as_bool) == Some(true) {
            if let Some(sc) = result.get("structuredContent") {
                bail!("tool {name} failed: {sc}");
            }
            if let Some(txt) = extract_first_text_content(&result) {
                bail!("tool {name} failed: {txt}");
            }
            bail!("tool {name} failed: {result}");
        }
        Ok(decode_tool_result(result))
    }
}

fn extract_first_text_content(result: &Value) -> Option<&str> {
    result
        .get("content")
        .and_then(Value::as_array)?
        .iter()
        .find_map(|item| {
            if item.get("type").and_then(Value::as_str) == Some("text") {
                item.get("text").and_then(Value::as_str)
            } else {
                None
            }
        })
}

/// Extract structured JSON from either MCP 2025-06-18 `structuredContent` or MCP 2024-11-05
/// JSON-encoded `content[0].text` (used by `wsi/mcp_server.py`).
pub fn decode_tool_result(result: Value) -> Value {
    if let Some(sc) = result.get("structuredContent") {
        if !sc.is_null() {
            return sc.clone();
        }
    }
    if let Some(txt) = extract_first_text_content(&result) {
        if let Ok(parsed) = serde_json::from_str::<Value>(txt) {
            return parsed;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_structured_content_preferentially() {
        let raw = json!({
            "structuredContent": {"snapshot": "abc"},
            "content": [{"type": "text", "text": "{\"snapshot\": \"fallback\"}"}],
            "isError": false
        });
        assert_eq!(decode_tool_result(raw)["snapshot"], json!("abc"));
    }

    #[test]
    fn decodes_wsi_mcp_text_json_content() {
        let raw = json!({
            "content": [{"type": "text", "text": "{\n  \"n_edits\": 2,\n  \"fingerprint_ok\": true\n}"}],
            "isError": false
        });
        let decoded = decode_tool_result(raw);
        assert_eq!(decoded["n_edits"], json!(2));
        assert_eq!(decoded["fingerprint_ok"], json!(true));
    }

    #[test]
    fn keeps_raw_result_when_text_is_not_json() {
        let raw = json!({
            "content": [{"type": "text", "text": "plain output"}],
            "isError": false
        });
        let decoded = decode_tool_result(raw.clone());
        assert_eq!(decoded, raw);
    }
}
