pub mod anthropic;
pub mod openai;

use std::time::Duration;

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use reqwest::Client;

use crate::config::{Config, ProviderKind};

use self::anthropic::AnthropicProvider;
use self::openai::OpenAiProvider;

const DEFAULT_TIMEOUT_SECS: u64 = 60;
const MAX_ERROR_BODY_CHARS: usize = 500;

/// Abstraction over chat-completion LLM providers.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Sends a system prompt and user message to the model and returns the assistant text.
    async fn send(&self, system_prompt: &str, user_message: &str) -> Result<String>;

    /// Returns the configured model identifier.
    fn model_name(&self) -> &str;
}

/// Builds an [`LlmProvider`] instance from the application [`Config`].
pub fn from_config(cfg: &Config) -> Result<Box<dyn LlmProvider>> {
    let base_url = cfg.base_url.trim();
    if base_url.is_empty() {
        bail!("base_url must not be empty");
    }
    if !base_url.starts_with("http://") && !base_url.starts_with("https://") {
        bail!("base_url must start with http:// or https://");
    }

    let model = cfg.model.trim();
    if model.is_empty() {
        bail!("model must not be empty");
    }

    let api_key = cfg.api_key.trim();

    match cfg.provider {
        ProviderKind::OpenAi => {
            if api_key.is_empty() && !is_local_endpoint(base_url) {
                bail!("api_key is required for non-local OpenAI endpoints");
            }
            let provider = OpenAiProvider::new(base_url, api_key, model)?;
            Ok(Box::new(provider))
        }
        ProviderKind::Anthropic => {
            if api_key.is_empty() {
                bail!("api_key is required for Anthropic endpoints");
            }
            let provider = AnthropicProvider::new(base_url, api_key, model)?;
            Ok(Box::new(provider))
        }
    }
}

/// Builds a shared `reqwest::Client` with the standard request timeout.
pub(crate) fn build_http_client() -> Result<Client> {
    Client::builder()
        .timeout(Duration::from_secs(DEFAULT_TIMEOUT_SECS))
        .build()
        .context("failed to initialize HTTP client")
}

/// Strips whitespace and trailing slashes from a base URL.
pub(crate) fn normalize_base_url(base_url: &str) -> String {
    base_url.trim().trim_end_matches('/').to_string()
}

/// Truncates an HTTP error body safely on a UTF-8 character boundary.
pub(crate) fn truncate_error_body(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.chars().count() <= MAX_ERROR_BODY_CHARS {
        return trimmed.to_string();
    }
    let truncated: String = trimmed.chars().take(MAX_ERROR_BODY_CHARS).collect();
    format!("{truncated}...")
}

/// Returns `true` when `base_url` targets a loopback host (`localhost`, `127.0.0.1`, `::1`).
pub(crate) fn is_local_endpoint(base_url: &str) -> bool {
    let without_scheme = base_url
        .strip_prefix("http://")
        .or_else(|| base_url.strip_prefix("https://"))
        .unwrap_or(base_url);

    let authority = without_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .trim();

    let host = if authority.starts_with('[') {
        authority
            .split(']')
            .next()
            .map(|h| h.trim_start_matches('['))
            .unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };

    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_config() -> Config {
        Config {
            provider: ProviderKind::OpenAi,
            base_url: "https://api.openai.com/v1".to_string(),
            api_key: "sk-test-secret".to_string(),
            model: "gpt-4o-mini".to_string(),
            lang: "en".to_string(),
            ..Config::default()
        }
    }

    #[test]
    fn factory_returns_openai_provider() {
        let cfg = base_config();
        let provider = from_config(&cfg).unwrap();
        assert_eq!(provider.model_name(), "gpt-4o-mini");
    }

    #[test]
    fn factory_returns_anthropic_provider() {
        let cfg = Config {
            provider: ProviderKind::Anthropic,
            base_url: "https://api.anthropic.com/v1".to_string(),
            api_key: "sk-ant-test-secret".to_string(),
            model: "claude-3-5-sonnet-latest".to_string(),
            lang: "en".to_string(),
            ..Config::default()
        };
        let provider = from_config(&cfg).unwrap();
        assert_eq!(provider.model_name(), "claude-3-5-sonnet-latest");
    }

    #[test]
    fn factory_allows_empty_key_for_localhost_and_loopback() {
        for url in [
            "http://localhost:11434/v1",
            "http://127.0.0.1:11434/v1",
            "http://[::1]:11434/v1",
        ] {
            let cfg = Config {
                provider: ProviderKind::OpenAi,
                base_url: url.to_string(),
                api_key: String::new(),
                model: "llama3.2".to_string(),
                lang: "en".to_string(),
                ..Config::default()
            };
            let provider = from_config(&cfg).unwrap();
            assert_eq!(provider.model_name(), "llama3.2");
        }
    }

    #[test]
    fn factory_rejects_empty_key_for_openai_cloud() {
        let cfg = Config {
            api_key: String::new(),
            ..base_config()
        };
        let err = from_config(&cfg).err().unwrap();
        assert!(err.to_string().contains("api_key"));
    }

    #[test]
    fn factory_rejects_empty_key_for_anthropic() {
        let cfg = Config {
            provider: ProviderKind::Anthropic,
            base_url: "https://api.anthropic.com/v1".to_string(),
            api_key: String::new(),
            model: "claude-3-5-sonnet-latest".to_string(),
            lang: "en".to_string(),
            ..Config::default()
        };
        let err = from_config(&cfg).err().unwrap();
        assert!(err.to_string().contains("api_key"));
    }

    #[test]
    fn factory_validates_base_url_and_model() {
        let empty_url = Config {
            base_url: "   ".to_string(),
            ..base_config()
        };
        assert!(from_config(&empty_url).is_err());

        let bad_scheme = Config {
            base_url: "ftp://api.openai.com/v1".to_string(),
            ..base_config()
        };
        assert!(from_config(&bad_scheme).is_err());

        let empty_model = Config {
            model: " ".to_string(),
            ..base_config()
        };
        assert!(from_config(&empty_model).is_err());
    }
}
