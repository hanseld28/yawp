use std::fmt;

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use super::{LlmProvider, build_http_client, normalize_base_url, truncate_error_body};

const DEFAULT_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com/v1";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const DEFAULT_MAX_TOKENS: u32 = 1024;

/// Anthropic Messages API provider.
pub struct AnthropicProvider {
    client: Client,
    base_url: String,
    api_key: String,
    model: String,
}

impl fmt::Debug for AnthropicProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicProvider")
            .field("base_url", &self.base_url)
            .field("has_api_key", &(!self.api_key.is_empty()))
            .field("model", &self.model)
            .finish()
    }
}

#[derive(Debug, Serialize)]
struct MessagesRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    system: &'a str,
    messages: [MessageItem<'a>; 1],
}

#[derive(Debug, Serialize)]
struct MessageItem<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Deserialize)]
struct MessagesResponse {
    content: Option<Vec<ContentBlock>>,
    error: Option<AnthropicErrorDetail>,
}

#[derive(Debug, Deserialize)]
struct ContentBlock {
    #[serde(rename = "type")]
    block_type: String,
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicErrorDetail {
    message: Option<String>,
}

impl AnthropicProvider {
    /// Creates a new [`AnthropicProvider`] with a shared HTTP client.
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Result<Self> {
        let client = build_http_client()?;
        let normalized = normalize_base_url(&base_url.into());
        let resolved_url = if normalized.is_empty() {
            DEFAULT_ANTHROPIC_BASE_URL.to_string()
        } else {
            normalized
        };

        Ok(Self {
            client,
            base_url: resolved_url,
            api_key: api_key.into().trim().to_string(),
            model: model.into().trim().to_string(),
        })
    }

    fn endpoint_url(&self) -> String {
        format!("{}/messages", self.base_url)
    }

    fn build_request_body<'a>(
        &'a self,
        system_prompt: &'a str,
        user_message: &'a str,
    ) -> MessagesRequest<'a> {
        MessagesRequest {
            model: &self.model,
            max_tokens: DEFAULT_MAX_TOKENS,
            system: system_prompt,
            messages: [MessageItem {
                role: "user",
                content: user_message,
            }],
        }
    }

    fn parse_response_body(body: &str) -> Result<String> {
        let parsed: MessagesResponse =
            serde_json::from_str(body).context("failed to parse Anthropic response JSON")?;

        if let Some(err) = parsed.error {
            let msg = err
                .message
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| "unknown API error".to_string());
            bail!(
                "Anthropic API returned an error: {}",
                truncate_error_body(&msg)
            );
        }

        let text = parsed
            .content
            .unwrap_or_default()
            .into_iter()
            .filter(|block| block.block_type == "text")
            .filter_map(|block| block.text)
            .map(|t| t.trim().to_string())
            .find(|t| !t.is_empty())
            .context("Anthropic response contained no non-empty text content block")?;

        Ok(text)
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    async fn send(&self, system_prompt: &str, user_message: &str) -> Result<String> {
        let url = self.endpoint_url();
        let body = self.build_request_body(system_prompt, user_message);

        let response = self
            .client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("content-type", "application/json")
            .json(&body)
            .send()
            .await
            .with_context(|| format!("failed to send request to Anthropic endpoint {url}"))?;

        let status = response.status();
        let response_text = response
            .text()
            .await
            .context("failed to read Anthropic response body")?;

        if !status.is_success() {
            bail!(
                "Anthropic request failed with HTTP {}: {}",
                status,
                truncate_error_body(&response_text)
            );
        }

        Self::parse_response_body(&response_text)
    }

    fn model_name(&self) -> &str {
        &self.model
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_normalization_handles_default_and_trailing_slashes() {
        let default_p = AnthropicProvider::new("", "sk-ant-test", "claude-3-5-sonnet-latest")
            .unwrap();
        assert_eq!(
            default_p.endpoint_url(),
            "https://api.anthropic.com/v1/messages"
        );

        let trailing_p = AnthropicProvider::new(
            "https://api.anthropic.com/v1/",
            "sk-ant-test",
            "claude-3-5-sonnet-latest",
        )
        .unwrap();
        assert_eq!(
            trailing_p.endpoint_url(),
            "https://api.anthropic.com/v1/messages"
        );
    }

    #[test]
    fn request_payload_puts_system_at_top_level() {
        let provider = AnthropicProvider::new(
            "https://api.anthropic.com/v1",
            "sk-ant-test",
            "claude-3-5-sonnet-latest",
        )
        .unwrap();
        let payload = provider.build_request_body("You are a tutor.", "Olá!");
        let json = serde_json::to_value(&payload).unwrap();

        assert_eq!(json["model"], "claude-3-5-sonnet-latest");
        assert_eq!(json["max_tokens"], 1024);
        assert_eq!(json["system"], "You are a tutor.");

        let messages = json["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"], "Olá!");
    }

    #[test]
    fn response_parsing_extracts_first_text_block_across_multiple_blocks() {
        let multi_block = r#"{
            "id": "msg_123",
            "content": [
                { "type": "thinking", "thinking": "internal thoughts" },
                { "type": "text", "text": "First text answer" },
                { "type": "text", "text": "Second text block" }
            ]
        }"#;
        assert_eq!(
            AnthropicProvider::parse_response_body(multi_block).unwrap(),
            "First text answer"
        );

        let no_text = r#"{
            "id": "msg_456",
            "content": [
                { "type": "tool_use", "id": "tool_1" }
            ]
        }"#;
        assert!(AnthropicProvider::parse_response_body(no_text).is_err());

        let error_payload = r#"{"error": {"message": "Overloaded"}}"#;
        let err = AnthropicProvider::parse_response_body(error_payload).unwrap_err();
        assert!(err.to_string().contains("Overloaded"));
    }
}
