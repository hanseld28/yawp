use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

/// Supported UI/feedback languages.
pub const SUPPORTED_LANGS: &[&str] = &["pt-BR", "en", "es"];

/// CEFR English proficiency levels.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ProficiencyLevel {
    A1,
    A2,
    #[default]
    B1,
    B2,
    C1,
    C2,
}

impl fmt::Display for ProficiencyLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::A1 => "A1",
            Self::A2 => "A2",
            Self::B1 => "B1",
            Self::B2 => "B2",
            Self::C1 => "C1",
            Self::C2 => "C2",
        };
        f.write_str(label)
    }
}

impl FromStr for ProficiencyLevel {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "A1" => Ok(Self::A1),
            "A2" => Ok(Self::A2),
            "B1" => Ok(Self::B1),
            "B2" => Ok(Self::B2),
            "C1" => Ok(Self::C1),
            "C2" => Ok(Self::C2),
            other => bail!(
                "unsupported proficiency level '{other}'; expected one of: A1, A2, B1, B2, C1, C2"
            ),
        }
    }
}

/// Supported LLM API providers.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Default)]
pub enum ProviderKind {
    /// OpenAI-compatible chat completions API.
    #[default]
    OpenAi,
    /// Anthropic Messages API.
    Anthropic,
}

/// Application configuration persisted as JSON.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq)]
#[serde(default)]
pub struct Config {
    /// Selected LLM provider.
    pub provider: ProviderKind,
    /// Base URL for the provider API.
    pub base_url: String,
    /// API key used to authenticate requests.
    pub api_key: String,
    /// Model identifier.
    pub model: String,
    /// Active locale code (`"pt-BR"`, `"en"`, or `"es"`).
    pub lang: String,
    /// User's CEFR English proficiency level.
    #[serde(default)]
    pub level: ProficiencyLevel,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            provider: ProviderKind::OpenAi,
            base_url: "https://api.openai.com/v1".to_string(),
            api_key: String::new(),
            model: "gpt-4o-mini".to_string(),
            lang: "pt-BR".to_string(),
            level: ProficiencyLevel::default(),
        }
    }
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("api_key", &self.masked_api_key())
            .field("model", &self.model)
            .field("lang", &self.lang)
            .field("level", &self.level)
            .finish()
    }
}

impl Config {
    /// Validates configuration values such as the configured language.
    pub fn validate(&self) -> Result<()> {
        if !SUPPORTED_LANGS.contains(&self.lang.as_str()) {
            bail!(
                "unsupported language '{}'; expected one of: {}",
                self.lang,
                SUPPORTED_LANGS.join(", ")
            );
        }
        Ok(())
    }

    /// Loads configuration from `path`, returning `Config::default()` if the file does not exist.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let contents = match fs::read_to_string(path) {
            Ok(data) => data,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read config file at {}", path.display()));
            }
        };

        let config: Self = serde_json::from_str(&contents)
            .with_context(|| format!("failed to parse config JSON at {}", path.display()))?;
        config.validate()?;
        Ok(config)
    }

    /// Saves the configuration to `path`, creating parent directories if needed.
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        self.validate()?;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create config directory at {}", parent.display())
            })?;
        }

        let json =
            serde_json::to_string_pretty(self).context("failed to serialize configuration")?;
        fs::write(path, json)
            .with_context(|| format!("failed to write config file at {}", path.display()))?;
        Ok(())
    }

    /// Loads configuration from the default user config directory, or returns defaults if missing.
    pub fn load_or_default() -> Result<Self> {
        let path = Self::default_path()?;
        Self::load_from_path(&path)
    }

    /// Saves configuration to the default user config directory.
    pub fn save(&self) -> Result<()> {
        let path = Self::default_path()?;
        self.save_to_path(&path)
    }

    /// Returns a masked representation of `api_key` safe for logs and UI display.
    pub fn masked_api_key(&self) -> String {
        let char_count = self.api_key.chars().count();
        if char_count == 0 {
            return String::new();
        }
        if char_count <= 8 {
            return "*".repeat(char_count);
        }
        let prefix: String = self.api_key.chars().take(4).collect();
        let suffix: String = self.api_key.chars().skip(char_count - 4).collect();
        format!("{prefix}****{suffix}")
    }

    fn default_path() -> Result<PathBuf> {
        let dirs = ProjectDirs::from("com", "yawp", "yawp")
            .context("failed to determine user config directory")?;
        Ok(dirs.config_dir().join("config.json"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_config_path(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("yawp_test_{name}_{nanos}"))
            .join("nested")
            .join("config.json")
    }

    #[test]
    fn round_trip_save_and_load() {
        let path = temp_config_path("round_trip");
        let cfg = Config {
            provider: ProviderKind::Anthropic,
            base_url: "https://api.anthropic.com".to_string(),
            api_key: "sk-ant-secret-123456".to_string(),
            model: "claude-3-5-sonnet-latest".to_string(),
            lang: "en".to_string(),
            level: ProficiencyLevel::C1,
        };

        cfg.save_to_path(&path).unwrap();
        let loaded = Config::load_from_path(&path).unwrap();
        assert_eq!(cfg, loaded);
        assert_eq!(loaded.level, ProficiencyLevel::C1);

        let _ = fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn proficiency_level_parsing_and_display() {
        let cases = [
            ("A1", ProficiencyLevel::A1),
            ("a1", ProficiencyLevel::A1),
            ("A2", ProficiencyLevel::A2),
            ("a2", ProficiencyLevel::A2),
            ("B1", ProficiencyLevel::B1),
            ("b1", ProficiencyLevel::B1),
            ("B2", ProficiencyLevel::B2),
            ("b2", ProficiencyLevel::B2),
            ("C1", ProficiencyLevel::C1),
            ("c1", ProficiencyLevel::C1),
            ("C2", ProficiencyLevel::C2),
            (" c2 ", ProficiencyLevel::C2),
        ];
        for (input, expected) in cases {
            let parsed: ProficiencyLevel = input.parse().unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.to_string(), input.trim().to_ascii_uppercase());
        }

        assert_eq!(ProficiencyLevel::default(), ProficiencyLevel::B1);

        let err = "B3".parse::<ProficiencyLevel>().unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("A1"));
        assert!(msg.contains("C2"));
        assert!("".parse::<ProficiencyLevel>().is_err());
    }

    #[test]
    fn missing_file_returns_default() {
        let path = temp_config_path("missing");
        let loaded = Config::load_from_path(&path).unwrap();
        assert_eq!(loaded, Config::default());
        assert_eq!(loaded.provider, ProviderKind::OpenAi);
        assert_eq!(loaded.base_url, "https://api.openai.com/v1");
        assert_eq!(loaded.model, "gpt-4o-mini");
        assert_eq!(loaded.lang, "pt-BR");
        assert!(loaded.api_key.is_empty());
    }

    #[test]
    fn masked_api_key_hides_secret_and_debug_is_safe() {
        let empty_cfg = Config::default();
        assert_eq!(empty_cfg.masked_api_key(), "");

        let short_cfg = Config {
            api_key: "secret".to_string(),
            ..Config::default()
        };
        assert_eq!(short_cfg.masked_api_key(), "******");

        let long_cfg = Config {
            api_key: "sk-proj-1234567890abcd".to_string(),
            ..Config::default()
        };
        assert_eq!(long_cfg.masked_api_key(), "sk-p****abcd");

        let debug_output = format!("{long_cfg:?}");
        assert!(!debug_output.contains("1234567890"));
        assert!(debug_output.contains("sk-p****abcd"));
    }

    #[test]
    fn invalid_language_is_rejected() {
        let path = temp_config_path("invalid_lang");
        let invalid_cfg = Config {
            lang: "fr".to_string(),
            ..Config::default()
        };
        assert!(invalid_cfg.save_to_path(&path).is_err());

        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            r#"{"provider":"OpenAi","base_url":"https://api.openai.com/v1","api_key":"","model":"gpt-4o-mini","lang":"de"}"#,
        )
        .unwrap();
        assert!(Config::load_from_path(&path).is_err());

        let _ = fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }
}
