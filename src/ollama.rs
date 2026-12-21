use std::time::Duration;

use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::llm::{is_local_endpoint, normalize_base_url, truncate_error_body};

/// Default local Ollama REST API host.
pub const DEFAULT_OLLAMA_HOST: &str = "http://localhost:11434";

/// Default OpenAI-compatible base URL served by local Ollama.
pub const DEFAULT_OLLAMA_OPENAI_BASE_URL: &str = "http://localhost:11434/v1";

const LIST_TIMEOUT_SECS: u64 = 15;
const PULL_TIMEOUT_SECS: u64 = 600;

#[derive(Debug, Deserialize)]
struct TagsResponse {
    #[serde(default)]
    models: Vec<OllamaModelTag>,
}

#[derive(Debug, Deserialize)]
struct OllamaModelTag {
    name: String,
}

#[derive(Debug, Serialize)]
struct PullRequest<'a> {
    name: &'a str,
    stream: bool,
}

#[derive(Debug, Deserialize)]
struct PullResponse {
    error: Option<String>,
}

/// Derives the Ollama REST host from a configured `base_url`, falling back to [`DEFAULT_OLLAMA_HOST`].
pub fn host_from_base_url(base_url: &str) -> String {
    let trimmed = normalize_base_url(base_url);
    if !trimmed.is_empty() && is_local_endpoint(&trimmed) {
        let without_v1 = trimmed.strip_suffix("/v1").unwrap_or(&trimmed);
        return normalize_base_url(without_v1);
    }
    DEFAULT_OLLAMA_HOST.to_string()
}

/// Parses the JSON body from Ollama's `GET /api/tags` endpoint into model names.
pub fn parse_tags_response(body: &str) -> Result<Vec<String>> {
    let parsed: TagsResponse =
        serde_json::from_str(body).context("failed to parse Ollama /api/tags JSON response")?;
    Ok(parsed
        .models
        .into_iter()
        .map(|m| m.name)
        .filter(|name| !name.trim().is_empty())
        .collect())
}

/// Lists locally downloaded Ollama models via `GET /api/tags`.
pub async fn list_local_models(host: &str) -> Result<Vec<String>> {
    let base = effective_host(host);
    let url = format!("{base}/api/tags");
    let client = build_client(LIST_TIMEOUT_SECS)?;

    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|err| map_request_error(err, &base))?;

    let status = response.status();
    let body = response
        .text()
        .await
        .context("failed to read Ollama /api/tags response body")?;

    if !status.is_success() {
        bail!(
            "Ollama returned HTTP {status} for {url}: {}",
            truncate_error_body(&body)
        );
    }

    parse_tags_response(&body)
}

/// Pulls (downloads) a model into local Ollama via `POST /api/pull` with `stream: false`.
pub async fn pull_model(host: &str, model: &str) -> Result<()> {
    let model = model.trim();
    if model.is_empty() {
        bail!("model name must not be empty");
    }

    let base = effective_host(host);
    let url = format!("{base}/api/pull");
    let client = build_client(PULL_TIMEOUT_SECS)?;

    let payload = PullRequest {
        name: model,
        stream: false,
    };

    let response = client
        .post(&url)
        .json(&payload)
        .send()
        .await
        .map_err(|err| map_request_error(err, &base))?;

    let status = response.status();
    let body = response
        .text()
        .await
        .context("failed to read Ollama /api/pull response body")?;

    if !status.is_success() {
        bail!(
            "Ollama returned HTTP {status} while pulling '{model}': {}",
            truncate_error_body(&body)
        );
    }

    if let Ok(parsed) = serde_json::from_str::<PullResponse>(&body)
        && let Some(err_msg) = parsed.error
        && !err_msg.trim().is_empty()
    {
        bail!("Ollama pull error for '{model}': {}", err_msg.trim());
    }

    Ok(())
}

fn effective_host(host: &str) -> String {
    let normalized = normalize_base_url(host);
    if normalized.is_empty() {
        DEFAULT_OLLAMA_HOST.to_string()
    } else {
        normalized
    }
}

fn build_client(timeout_secs: u64) -> Result<Client> {
    Client::builder()
        .timeout(Duration::from_secs(timeout_secs))
        .build()
        .context("failed to initialize HTTP client for Ollama")
}

fn map_request_error(err: reqwest::Error, base: &str) -> anyhow::Error {
    if err.is_connect() {
        return anyhow::anyhow!(
            "Ollama is not running at {base}. Start Ollama locally (e.g., `ollama serve`) and try again."
        );
    }
    if err.is_timeout() {
        return anyhow::anyhow!("Timed out waiting for Ollama at {base}.");
    }
    anyhow::Error::new(err).context(format!("failed to reach Ollama at {base}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tags_response_extracts_model_names() {
        let json = r#"{
            "models": [
                {
                    "name": "llama3.2:latest",
                    "model": "llama3.2:latest",
                    "modified_at": "2025-01-15T10:00:00Z",
                    "size": 2019393189
                },
                {
                    "name": "qwen2.5-coder:7b",
                    "model": "qwen2.5-coder:7b",
                    "size": 4683087332
                }
            ]
        }"#;

        let models = parse_tags_response(json).unwrap();
        assert_eq!(models, vec!["llama3.2:latest", "qwen2.5-coder:7b"]);
    }

    #[test]
    fn parse_tags_response_handles_empty_and_invalid_json() {
        let empty = r#"{"models": []}"#;
        assert!(parse_tags_response(empty).unwrap().is_empty());

        let missing_models = r#"{}"#;
        assert!(parse_tags_response(missing_models).unwrap().is_empty());

        assert!(parse_tags_response("not json").is_err());
    }

    #[test]
    fn host_from_base_url_uses_local_host_or_default() {
        assert_eq!(
            host_from_base_url("http://localhost:11434/v1"),
            "http://localhost:11434"
        );
        assert_eq!(
            host_from_base_url("http://127.0.0.1:11435/v1/"),
            "http://127.0.0.1:11435"
        );
        assert_eq!(
            host_from_base_url("https://api.openai.com/v1"),
            DEFAULT_OLLAMA_HOST
        );
    }
}
