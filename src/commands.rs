use crate::config::ProficiencyLevel;

/// Metadata describing a slash command for help and autocomplete popovers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandSpec {
    /// Command name including the leading slash (e.g., `"/review"`).
    pub name: &'static str,
    /// Usage signature shown in help and autocomplete.
    pub usage: &'static str,
    /// Short description of what the command does.
    pub description: &'static str,
}

/// Static list of supported slash commands.
pub static COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        name: "/daily",
        usage: "/daily [topic]",
        description: "Generate a short Reading & Writing micro-challenge for developers.",
    },
    CommandSpec {
        name: "/review",
        usage: "/review <text>",
        description: "Evaluate your English text with PR-diff style feedback and concise tips.",
    },
    CommandSpec {
        name: "/vocab",
        usage: "/vocab [add <term> | <meaning>]",
        description: "List recent saved vocabulary terms or add one.",
    },
    CommandSpec {
        name: "/lang",
        usage: "/lang <pt-BR|en|es>",
        description: "Switch UI and feedback base language.",
    },
    CommandSpec {
        name: "/level",
        usage: "/level <A1|A2|B1|B2|C1|C2>",
        description: "Set your CEFR English proficiency level (A1-C2).",
    },
    CommandSpec {
        name: "/config",
        usage: "/config [<provider|base_url|model|api_key> <value>]",
        description: "Show config or set fields (use provider=openai + base_url for Gemini, Groq, OpenRouter, Ollama).",
    },
    CommandSpec {
        name: "/model",
        usage: "/model <list|pull|use|local> [name]",
        description: "List or pull local Ollama models, or switch active/local model.",
    },
    CommandSpec {
        name: "/profile",
        usage: "/profile <list|save|use|delete> [name]",
        description: "List, save, switch, or delete saved provider profiles.",
    },
    CommandSpec {
        name: "/help",
        usage: "/help",
        description: "Show available commands.",
    },
    CommandSpec {
        name: "/quit",
        usage: "/quit",
        description: "Exit the application.",
    },
];

/// Parsed representation of user input from the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedCommand {
    /// `/daily [topic]`
    Daily { topic: Option<String> },
    /// `/review <text>`
    Review { text: String },
    /// `/vocab`
    VocabList,
    /// `/vocab add <term> | <meaning>`
    VocabAdd { term: String, meaning: String },
    /// `/lang <code>`
    Lang { code: String },
    /// `/level <A1|A2|B1|B2|C1|C2>`
    Level { level: String },
    /// `/config`
    ConfigShow,
    /// `/config <key> <value>`
    ConfigSet { key: String, value: String },
    /// `/model list`
    ModelList,
    /// `/model pull <name>`
    ModelPull { name: String },
    /// `/model use <name>`
    ModelUse { name: String },
    /// `/model local <name>`
    ModelLocal { name: String },
    /// `/profile list`
    ProfileList,
    /// `/profile save <name>`
    ProfileSave { name: String },
    /// `/profile use <name>`
    ProfileUse { name: String },
    /// `/profile delete <name>`
    ProfileDelete { name: String },
    /// `/help`
    Help,
    /// `/quit`
    Quit,
    /// Unrecognized or malformed slash command.
    Unknown(String),
    /// Regular non-command text.
    PlainText(String),
}

/// Parses raw user input into a [`ParsedCommand`].
///
/// Trims surrounding whitespace, matches slash command names case-insensitively,
/// and preserves user text casing for arguments.
pub fn parse_input(input: &str) -> ParsedCommand {
    let trimmed = input.trim();
    if !trimmed.starts_with('/') {
        return ParsedCommand::PlainText(trimmed.to_string());
    }

    let (cmd_raw, rest) = match trimmed.split_once(char::is_whitespace) {
        Some((cmd, args)) => (cmd, args.trim()),
        None => (trimmed, ""),
    };

    match cmd_raw.to_ascii_lowercase().as_str() {
        "/daily" => ParsedCommand::Daily {
            topic: (!rest.is_empty()).then(|| rest.to_string()),
        },
        "/review" => ParsedCommand::Review {
            text: rest.to_string(),
        },
        "/vocab" => parse_vocab(trimmed, rest),
        "/lang" => ParsedCommand::Lang {
            code: rest.to_string(),
        },
        "/level" => ParsedCommand::Level {
            level: rest.to_string(),
        },
        "/config" => parse_config(trimmed, rest),
        "/model" => parse_model(trimmed, rest),
        "/profile" => parse_profile(trimmed, rest),
        "/help" => ParsedCommand::Help,
        "/quit" => ParsedCommand::Quit,
        _ => ParsedCommand::Unknown(trimmed.to_string()),
    }
}

fn parse_vocab(full_input: &str, rest: &str) -> ParsedCommand {
    if rest.is_empty() {
        return ParsedCommand::VocabList;
    }

    let Some((subcmd, after_subcmd)) = rest.split_once(char::is_whitespace) else {
        return ParsedCommand::Unknown(full_input.to_string());
    };

    if !subcmd.eq_ignore_ascii_case("add") {
        return ParsedCommand::Unknown(full_input.to_string());
    }

    let Some((term_raw, meaning_raw)) = after_subcmd.split_once('|') else {
        return ParsedCommand::Unknown(full_input.to_string());
    };

    let term = term_raw.trim();
    let meaning = meaning_raw.trim();
    if term.is_empty() || meaning.is_empty() {
        return ParsedCommand::Unknown(full_input.to_string());
    }

    ParsedCommand::VocabAdd {
        term: term.to_string(),
        meaning: meaning.to_string(),
    }
}

fn parse_config(full_input: &str, rest: &str) -> ParsedCommand {
    if rest.is_empty() {
        return ParsedCommand::ConfigShow;
    }

    let Some((key_raw, value_raw)) = rest.split_once(char::is_whitespace) else {
        return ParsedCommand::Unknown(full_input.to_string());
    };

    let key = key_raw.trim().to_ascii_lowercase();
    let value = value_raw.trim();
    if key.is_empty() || value.is_empty() {
        return ParsedCommand::Unknown(full_input.to_string());
    }

    ParsedCommand::ConfigSet {
        key,
        value: value.to_string(),
    }
}

fn parse_model(full_input: &str, rest: &str) -> ParsedCommand {
    if rest.is_empty() {
        return ParsedCommand::Unknown(full_input.to_string());
    }

    let (subcmd, after_subcmd) = match rest.split_once(char::is_whitespace) {
        Some((sub, tail)) => (sub.trim(), tail.trim()),
        None => (rest.trim(), ""),
    };

    match subcmd.to_ascii_lowercase().as_str() {
        "list" if after_subcmd.is_empty() => ParsedCommand::ModelList,
        "pull" if !after_subcmd.is_empty() => ParsedCommand::ModelPull {
            name: after_subcmd.to_string(),
        },
        "use" if !after_subcmd.is_empty() => ParsedCommand::ModelUse {
            name: after_subcmd.to_string(),
        },
        "local" if !after_subcmd.is_empty() => ParsedCommand::ModelLocal {
            name: after_subcmd.to_string(),
        },
        _ => ParsedCommand::Unknown(full_input.to_string()),
    }
}

fn parse_profile(full_input: &str, rest: &str) -> ParsedCommand {
    if rest.is_empty() {
        return ParsedCommand::Unknown(full_input.to_string());
    }

    let (subcmd, after_subcmd) = match rest.split_once(char::is_whitespace) {
        Some((sub, tail)) => (sub.trim(), tail.trim()),
        None => (rest.trim(), ""),
    };

    match subcmd.to_ascii_lowercase().as_str() {
        "list" if after_subcmd.is_empty() => ParsedCommand::ProfileList,
        "save" if !after_subcmd.is_empty() => ParsedCommand::ProfileSave {
            name: after_subcmd.to_string(),
        },
        "use" if !after_subcmd.is_empty() => ParsedCommand::ProfileUse {
            name: after_subcmd.to_string(),
        },
        "delete" if !after_subcmd.is_empty() => ParsedCommand::ProfileDelete {
            name: after_subcmd.to_string(),
        },
        _ => ParsedCommand::Unknown(full_input.to_string()),
    }
}

/// Filters [`COMMANDS`] by `prefix` (case-insensitive) for `/` popover autocomplete.
pub fn filter_commands(prefix: &str) -> Vec<&'static CommandSpec> {
    let normalized = prefix.trim().to_ascii_lowercase();
    if !normalized.starts_with('/') {
        return Vec::new();
    }

    COMMANDS
        .iter()
        .filter(|spec| spec.name.starts_with(&normalized))
        .collect()
}

fn level_guidance(level: ProficiencyLevel) -> &'static str {
    match level {
        ProficiencyLevel::A1 | ProficiencyLevel::A2 => {
            "use very short, practical prompts and simple sentence corrections; avoid advanced idioms."
        }
        ProficiencyLevel::B1 | ProficiencyLevel::B2 => {
            "focus on clear technical communication and natural phrasing."
        }
        ProficiencyLevel::C1 | ProficiencyLevel::C2 => {
            "focus on nuance, conciseness, and idiomatic developer expression."
        }
    }
}

/// Builds the system prompt for `/daily` micro-challenges.
pub fn daily_system_prompt(feedback_lang: &str, level: ProficiencyLevel) -> String {
    let guidance = level_guidance(level);
    format!(
        "You are an English coach for software developers. \
         The user's CEFR English proficiency level is {level}: {guidance} \
         Generate one short Reading & Writing micro-challenge (e.g., PR review comment, bug explanation, or daily standup update) calibrated to {level}. \
         Output the micro-challenge immediately without asking clarifying questions or offering options. \
         Provide a brief realistic prompt in English for the user to read and respond to, plus 1-2 concise tips. \
         Write all explanations and feedback in {feedback_lang}, while keeping all English examples and corrections in English. \
         Keep the response concise and developer-focused."
    )
}

/// Builds the system prompt for `/review` PR-diff style evaluations.
pub fn review_system_prompt(feedback_lang: &str, level: ProficiencyLevel) -> String {
    let guidance = level_guidance(level);
    format!(
        "You are an English coach for software developers. \
         The user's CEFR English proficiency level is {level}: {guidance} \
         Evaluate the user's English text with PR-diff style feedback calibrated to {level}:\n\
         - Original vs. Improved (`- ` original, `+ ` natural phrasing in English)\n\
         - 1-2 concise, actionable tips\n\
         Write all explanations and feedback in {feedback_lang}, while keeping all English examples and corrections in English. \
         Keep the response concise and developer-focused."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_input_slash_commands() {
        assert_eq!(parse_input("/daily"), ParsedCommand::Daily { topic: None });
        assert_eq!(
            parse_input("  /DAILY   "),
            ParsedCommand::Daily { topic: None }
        );
        assert_eq!(
            parse_input("/daily code review"),
            ParsedCommand::Daily {
                topic: Some("code review".to_string())
            }
        );

        assert_eq!(
            parse_input("/review   I has fixed the Bug in main.  "),
            ParsedCommand::Review {
                text: "I has fixed the Bug in main.".to_string()
            }
        );
        assert_eq!(
            parse_input("/ReViEw"),
            ParsedCommand::Review {
                text: String::new()
            }
        );

        assert_eq!(parse_input("/vocab"), ParsedCommand::VocabList);
        assert_eq!(
            parse_input("  /VOCAB   add   idempotent  |  Produces the same result on retries  "),
            ParsedCommand::VocabAdd {
                term: "idempotent".to_string(),
                meaning: "Produces the same result on retries".to_string(),
            }
        );

        assert_eq!(
            parse_input("/lang pt-BR"),
            ParsedCommand::Lang {
                code: "pt-BR".to_string()
            }
        );

        assert_eq!(
            parse_input("/level b2"),
            ParsedCommand::Level {
                level: "b2".to_string()
            }
        );
        assert_eq!(
            parse_input("  /LEVEL   C1  "),
            ParsedCommand::Level {
                level: "C1".to_string()
            }
        );

        assert_eq!(parse_input("/config"), ParsedCommand::ConfigShow);
        assert_eq!(
            parse_input("/CONFIG   Model   gpt-4o-mini  "),
            ParsedCommand::ConfigSet {
                key: "model".to_string(),
                value: "gpt-4o-mini".to_string(),
            }
        );
        assert_eq!(
            parse_input("/config api_key sk-TestKey123"),
            ParsedCommand::ConfigSet {
                key: "api_key".to_string(),
                value: "sk-TestKey123".to_string(),
            }
        );

        assert_eq!(parse_input("/model list"), ParsedCommand::ModelList);
        assert_eq!(parse_input("  /MODEL   LIST  "), ParsedCommand::ModelList);
        assert_eq!(
            parse_input("/model pull llama3.2:latest"),
            ParsedCommand::ModelPull {
                name: "llama3.2:latest".to_string()
            }
        );
        assert_eq!(
            parse_input("/model use Qwen2.5-Coder:7b"),
            ParsedCommand::ModelUse {
                name: "Qwen2.5-Coder:7b".to_string()
            }
        );
        assert_eq!(
            parse_input("/model local llama3.2"),
            ParsedCommand::ModelLocal {
                name: "llama3.2".to_string()
            }
        );

        assert_eq!(parse_input("/profile list"), ParsedCommand::ProfileList);
        assert_eq!(
            parse_input("  /PROFILE   LIST  "),
            ParsedCommand::ProfileList
        );
        assert_eq!(
            parse_input("/profile save cloud"),
            ParsedCommand::ProfileSave {
                name: "cloud".to_string()
            }
        );
        assert_eq!(
            parse_input("/profile use local"),
            ParsedCommand::ProfileUse {
                name: "local".to_string()
            }
        );
        assert_eq!(
            parse_input("/profile delete old"),
            ParsedCommand::ProfileDelete {
                name: "old".to_string()
            }
        );

        assert_eq!(parse_input("/help"), ParsedCommand::Help);
        assert_eq!(parse_input("/quit"), ParsedCommand::Quit);
    }

    #[test]
    fn parse_input_unknown_and_plain_text() {
        assert_eq!(
            parse_input("  /unknown foo bar "),
            ParsedCommand::Unknown("/unknown foo bar".to_string())
        );
        assert_eq!(
            parse_input("/vocab add missing_separator"),
            ParsedCommand::Unknown("/vocab add missing_separator".to_string())
        );
        assert_eq!(
            parse_input("/vocab add   | empty term"),
            ParsedCommand::Unknown("/vocab add   | empty term".to_string())
        );
        assert_eq!(
            parse_input("/config model"),
            ParsedCommand::Unknown("/config model".to_string())
        );
        assert_eq!(
            parse_input("/model"),
            ParsedCommand::Unknown("/model".to_string())
        );
        assert_eq!(
            parse_input("/model list extra"),
            ParsedCommand::Unknown("/model list extra".to_string())
        );
        assert_eq!(
            parse_input("/model pull"),
            ParsedCommand::Unknown("/model pull".to_string())
        );
        assert_eq!(
            parse_input("/model use"),
            ParsedCommand::Unknown("/model use".to_string())
        );
        assert_eq!(
            parse_input("/model local"),
            ParsedCommand::Unknown("/model local".to_string())
        );
        assert_eq!(
            parse_input("/model bogus llama3"),
            ParsedCommand::Unknown("/model bogus llama3".to_string())
        );

        assert_eq!(
            parse_input("/profile"),
            ParsedCommand::Unknown("/profile".to_string())
        );
        assert_eq!(
            parse_input("/profile list extra"),
            ParsedCommand::Unknown("/profile list extra".to_string())
        );
        assert_eq!(
            parse_input("/profile save"),
            ParsedCommand::Unknown("/profile save".to_string())
        );
        assert_eq!(
            parse_input("/profile use"),
            ParsedCommand::Unknown("/profile use".to_string())
        );
        assert_eq!(
            parse_input("/profile delete"),
            ParsedCommand::Unknown("/profile delete".to_string())
        );
        assert_eq!(
            parse_input("/profile bogus name"),
            ParsedCommand::Unknown("/profile bogus name".to_string())
        );

        assert_eq!(
            parse_input("  Hello Team, Ready for Review!  "),
            ParsedCommand::PlainText("Hello Team, Ready for Review!".to_string())
        );
        assert_eq!(parse_input("   "), ParsedCommand::PlainText(String::new()));
    }

    #[test]
    fn filter_commands_matches_prefixes() {
        let all = filter_commands("/");
        assert_eq!(all.len(), COMMANDS.len());

        let r_matches: Vec<&str> = filter_commands("/r").into_iter().map(|c| c.name).collect();
        assert_eq!(r_matches, vec!["/review"]);

        let v_matches: Vec<&str> = filter_commands("/v").into_iter().map(|c| c.name).collect();
        assert_eq!(v_matches, vec!["/vocab"]);

        let l_matches: Vec<&str> = filter_commands("/l").into_iter().map(|c| c.name).collect();
        assert_eq!(l_matches, vec!["/lang", "/level"]);

        let upper_matches: Vec<&str> = filter_commands("/C").into_iter().map(|c| c.name).collect();
        assert_eq!(upper_matches, vec!["/config"]);

        let m_matches: Vec<&str> = filter_commands("/m").into_iter().map(|c| c.name).collect();
        assert_eq!(m_matches, vec!["/model"]);

        let p_matches: Vec<&str> = filter_commands("/p").into_iter().map(|c| c.name).collect();
        assert_eq!(p_matches, vec!["/profile"]);

        assert!(filter_commands("/zzz").is_empty());
        assert!(filter_commands("review").is_empty());
    }

    #[test]
    fn system_prompts_include_feedback_lang_level_and_key_instructions() {
        let daily_a1 = daily_system_prompt("pt-BR", ProficiencyLevel::A1);
        assert!(daily_a1.contains("pt-BR"));
        assert!(daily_a1.contains("A1"));
        assert!(daily_a1.contains("avoid advanced idioms"));
        assert!(daily_a1.contains("micro-challenge"));
        assert!(daily_a1.contains("developer"));
        assert!(daily_a1.contains("concise"));
        assert!(daily_a1.contains("in English"));
        assert!(daily_a1.contains("without asking clarifying questions"));

        let review_c2 = review_system_prompt("es", ProficiencyLevel::C2);
        assert!(review_c2.contains("es"));
        assert!(review_c2.contains("C2"));
        assert!(review_c2.contains("idiomatic developer expression"));
        assert!(review_c2.contains("PR-diff"));
        assert!(review_c2.contains("developer"));
        assert!(review_c2.contains("concise"));
        assert!(review_c2.contains("in English"));
    }
}
