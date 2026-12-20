use std::collections::HashMap;
use std::sync::OnceLock;

const PT_BR_JSON: &str = include_str!("../locales/pt-BR.json");
const EN_JSON: &str = include_str!("../locales/en.json");
const ES_JSON: &str = include_str!("../locales/es.json");

type LocaleMap = HashMap<&'static str, HashMap<String, String>>;

static LOCALES: OnceLock<LocaleMap> = OnceLock::new();

fn locales() -> &'static LocaleMap {
    LOCALES.get_or_init(|| {
        let mut map = HashMap::new();
        map.insert(
            "pt-BR",
            serde_json::from_str(PT_BR_JSON).unwrap_or_default(),
        );
        map.insert("en", serde_json::from_str(EN_JSON).unwrap_or_default());
        map.insert("es", serde_json::from_str(ES_JSON).unwrap_or_default());
        map
    })
}

/// Looks up a localized string for `lang` and `key`.
///
/// Falls back to `"en"` if `lang` or `key` is not found in the requested locale,
/// and finally returns the raw `key` if missing from `"en"`.
pub fn t(lang: &str, key: &str) -> String {
    let all = locales();

    if let Some(value) = all.get(lang).and_then(|table| table.get(key)) {
        return value.clone();
    }

    if let Some(value) = all.get("en").and_then(|table| table.get(key)) {
        return value.clone();
    }

    key.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUIRED_KEYS: &[&str] = &[
        "welcome",
        "prompt_placeholder",
        "lang_changed",
        "config_saved",
        "no_api_key",
        "unknown_command",
        "streak_label",
        "vocab_empty",
        "vocab_added",
    ];

    #[test]
    fn all_locales_have_all_required_keys() {
        for lang in ["pt-BR", "en", "es"] {
            for key in REQUIRED_KEYS {
                let translated = t(lang, key);
                assert_ne!(
                    translated, *key,
                    "missing or untranslated key '{key}' for locale '{lang}'"
                );
                assert!(
                    !translated.trim().is_empty(),
                    "empty translation for key '{key}' in locale '{lang}'"
                );
            }
        }
    }

    #[test]
    fn unsupported_locale_falls_back_to_en() {
        assert_eq!(t("fr", "welcome"), t("en", "welcome"));
        assert_eq!(t("", "config_saved"), t("en", "config_saved"));
    }

    #[test]
    fn missing_key_falls_back_to_raw_key() {
        assert_eq!(t("pt-BR", "non_existent_key"), "non_existent_key");
        assert_eq!(t("fr", "non_existent_key"), "non_existent_key");
    }
}
