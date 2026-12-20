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
        usage: "/daily",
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
        name: "/config",
        usage: "/config [<provider|base_url|model|api_key> <value>]",
        description: "Show current config (masked API key) or update a field.",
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
    /// `/daily`
    Daily,
    /// `/review <text>`
    Review { text: String },
    /// `/vocab`
    VocabList,
    /// `/vocab add <term> | <meaning>`
    VocabAdd { term: String, meaning: String },
    /// `/lang <code>`
    Lang { code: String },
    /// `/config`
    ConfigShow,
    /// `/config <key> <value>`
    ConfigSet { key: String, value: String },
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
        "/daily" => ParsedCommand::Daily,
        "/review" => ParsedCommand::Review {
            text: rest.to_string(),
        },
        "/vocab" => parse_vocab(trimmed, rest),
        "/lang" => ParsedCommand::Lang {
            code: rest.to_string(),
        },
        "/config" => parse_config(trimmed, rest),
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

/// Builds the system prompt for `/daily` micro-challenges.
pub fn daily_system_prompt(feedback_lang: &str) -> String {
    format!(
        "You are an English coach for software developers. \
         Generate one short Reading & Writing micro-challenge (e.g., PR review comment, bug explanation, or daily standup update). \
         Provide a brief realistic prompt in English for the user to read and respond to, plus 1-2 concise tips. \
         Write all explanations and feedback in {feedback_lang}, while keeping all English examples and corrections in English. \
         Keep the response concise and developer-focused."
    )
}

/// Builds the system prompt for `/review` PR-diff style evaluations.
pub fn review_system_prompt(feedback_lang: &str) -> String {
    format!(
        "You are an English coach for software developers. \
         Evaluate the user's English text with PR-diff style feedback:\n\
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
        assert_eq!(parse_input("/daily"), ParsedCommand::Daily);
        assert_eq!(parse_input("  /DAILY  "), ParsedCommand::Daily);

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

        let upper_matches: Vec<&str> = filter_commands("/C").into_iter().map(|c| c.name).collect();
        assert_eq!(upper_matches, vec!["/config"]);

        assert!(filter_commands("/zzz").is_empty());
        assert!(filter_commands("review").is_empty());
    }

    #[test]
    fn system_prompts_include_feedback_lang_and_key_instructions() {
        let daily = daily_system_prompt("pt-BR");
        assert!(daily.contains("pt-BR"));
        assert!(daily.contains("micro-challenge"));
        assert!(daily.contains("developer"));
        assert!(daily.contains("concise"));
        assert!(daily.contains("in English"));

        let review = review_system_prompt("es");
        assert!(review.contains("es"));
        assert!(review.contains("PR-diff"));
        assert!(review.contains("developer"));
        assert!(review.contains("concise"));
        assert!(review.contains("in English"));
    }
}
