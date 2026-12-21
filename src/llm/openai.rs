use std::fmt;

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use super::{
    LlmProvider, build_http_client, is_local_endpoint, normalize_base_url, truncate_error_body,
};

const DEFAULT_MAX_TOKENS: u32 = 512;
const LOCAL_KEEP_ALIVE: &str = "15m";

/// OpenAI-compatible chat completions provider.
pub struct OpenAiProvider {
    client: Client,
    base_url: String,
    api_key: String,
    model: String,
}

impl fmt::Debug for OpenAiProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiProvider")
            .field("base_url", &self.base_url)
            .field("has_api_key", &(!self.api_key.is_empty()))
            .field("model", &self.model)
            .finish()
    }
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: [ChatMessage<'a>; 2],
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    keep_alive: Option<&'static str>,
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Option<Vec<ChatChoice>>,
    error: Option<OpenAiErrorDetail>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: Option<ChatChoiceMessage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiErrorDetail {
    message: Option<String>,
}

impl OpenAiProvider {
    /// Creates a new [`OpenAiProvider`] with a shared HTTP client.
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Result<Self> {
        let client = build_http_client()?;
        Ok(Self {
            client,
            base_url: normalize_base_url(&base_url.into()),
            api_key: api_key.into().trim().to_string(),
            model: model.into().trim().to_string(),
        })
    }

    fn endpoint_url(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    fn build_request_body<'a>(
        &'a self,
        system_prompt: &'a str,
        user_message: &'a str,
    ) -> ChatCompletionRequest<'a> {
        let keep_alive = if is_local_endpoint(&self.base_url) {
            Some(LOCAL_KEEP_ALIVE)
        } else {
            None
        };
        ChatCompletionRequest {
            model: &self.model,
            messages: [
                ChatMessage {
                    role: "system",
                    content: system_prompt,
                },
                ChatMessage {
                    role: "user",
                    content: user_message,
                },
            ],
            max_tokens: DEFAULT_MAX_TOKENS,
            keep_alive,
        }
    }

    fn parse_response_body(body: &str) -> Result<String> {
        let parsed: ChatCompletionResponse =
            serde_json::from_str(body).context("failed to parse OpenAI response JSON")?;

        if let Some(err) = parsed.error {
            let msg = err
                .message
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| "unknown API error".to_string());
            bail!(
                "OpenAI API returned an error: {}",
                truncate_error_body(&msg)
            );
        }

        let content = parsed
            .choices
            .and_then(|mut choices| {
                if choices.is_empty() {
                    None
                } else {
                    Some(choices.swap_remove(0))
                }
            })
            .and_then(|choice| choice.message)
            .and_then(|msg| msg.content)
            .map(|text| text.trim().to_string())
            .filter(|text| !text.is_empty())
            .context("OpenAI response contained no message content in choices[0]")?;

        Ok(content)
    }
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    async fn send(&self, system_prompt: &str, user_message: &str) -> Result<String> {
        let url = self.endpoint_url();
        let body = self.build_request_body(system_prompt, user_message);

        let mut request = self.client.post(&url).json(&body);
        if !self.api_key.is_empty() {
            request = request.bearer_auth(&self.api_key);
        }

        let response = request
            .send()
            .await
            .with_context(|| format!("failed to send request to OpenAI endpoint {url}"))?;

        let status = response.status();
        let response_text = response
            .text()
            .await
            .context("failed to read OpenAI response body")?;

        if !status.is_success() {
            bail!(
                "OpenAI request failed with HTTP {}: {}",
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
    fn url_normalization_strips_trailing_slashes() {
        let p1 =
            OpenAiProvider::new("https://api.openai.com/v1/", "sk-test", "gpt-4o-mini").unwrap();
        assert_eq!(
            p1.endpoint_url(),
            "https://api.openai.com/v1/chat/completions"
        );

        let p2 = OpenAiProvider::new("http://localhost:11434/v1///", "", "llama3.2").unwrap();
        assert_eq!(
            p2.endpoint_url(),
            "http://localhost:11434/v1/chat/completions"
        );
    }

    #[test]
    fn request_payload_serializes_expected_json() {
        let provider =
            OpenAiProvider::new("https://api.openai.com/v1", "sk-test", "gpt-4o-mini").unwrap();
        let payload = provider.build_request_body("You are a tutor.", "Hello!");
        let json = serde_json::to_value(&payload).unwrap();

        assert_eq!(json["model"], "gpt-4o-mini");
        assert_eq!(json["messages"][0]["role"], "system");
        assert_eq!(json["messages"][0]["content"], "You are a tutor.");
        assert_eq!(json["messages"][1]["role"], "user");
        assert_eq!(json["messages"][1]["content"], "Hello!");
        assert_eq!(json["max_tokens"], DEFAULT_MAX_TOKENS);
        assert!(json.get("keep_alive").is_none());
    }

    #[test]
    fn local_endpoints_include_keep_alive_and_cloud_endpoints_omit_it() {
        for url in [
            "http://localhost:11434/v1",
            "http://127.0.0.1:11434/v1",
            "https://localhost:8443/v1",
        ] {
            let provider = OpenAiProvider::new(url, "", "llama3.2").unwrap();
            let payload = provider.build_request_body("sys", "usr");
            let json = serde_json::to_value(&payload).unwrap();
            assert_eq!(json["max_tokens"], DEFAULT_MAX_TOKENS);
            assert_eq!(json["keep_alive"], "15m", "expected keep_alive for {url}");
        }

        for url in [
            "https://api.openai.com/v1",
            "https://openrouter.ai/api/v1",
            "https://api.groq.com/openai/v1",
        ] {
            let provider = OpenAiProvider::new(url, "sk-test", "gpt-4o-mini").unwrap();
            let payload = provider.build_request_body("sys", "usr");
            let json = serde_json::to_value(&payload).unwrap();
            assert_eq!(json["max_tokens"], DEFAULT_MAX_TOKENS);
            assert!(
                json.get("keep_alive").is_none(),
                "expected no keep_alive for {url}"
            );
        }
    }

    #[test]
    fn response_parsing_handles_valid_missing_and_error_payloads() {
        let valid = r#"{
            "id": "chatcmpl-123",
            "choices": [
                {
                    "index": 0,
                    "message": { "role": "assistant", "content": "Bom dia!" }
                }
            ]
        }"#;
        assert_eq!(
            OpenAiProvider::parse_response_body(valid).unwrap(),
            "Bom dia!"
        );

        let missing_choices = r#"{"id": "chatcmpl-123", "choices": []}"#;
        assert!(OpenAiProvider::parse_response_body(missing_choices).is_err());

        let empty_content = r#"{"choices": [{"message": {"content": "   "}}]}"#;
        assert!(OpenAiProvider::parse_response_body(empty_content).is_err());

        let error_payload = r#"{"error": {"message": "Invalid model specified"}}"#;
        let err = OpenAiProvider::parse_response_body(error_payload).unwrap_err();
        assert!(err.to_string().contains("Invalid model specified"));
    }
}
