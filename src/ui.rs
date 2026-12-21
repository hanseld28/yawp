use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result};
use chrono::Local;
use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::queue;
use crossterm::style::{Attribute, Color, Print, ResetColor, SetAttribute, SetForegroundColor};
use crossterm::terminal::{
    Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use tokio::sync::mpsc;

use crate::commands::{self, CommandSpec, ParsedCommand};
use crate::config::{Config, ProficiencyLevel, ProviderKind, SUPPORTED_LANGS};
use crate::db::Db;
use crate::i18n;
use crate::llm;
use crate::ollama;

/// Formats the top 1-line status header.
pub fn format_status_header(
    model: &str,
    lang: &str,
    level: ProficiencyLevel,
    streak: u32,
) -> String {
    format!("❯ yawp v0.1 · {model} · {lang} · {level} · {streak}d streak")
}

/// Role of a message displayed in the linear feed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageRole {
    /// Input submitted by the user.
    User,
    /// Response from the LLM coach.
    Assistant,
    /// Local informational or command output.
    System,
    /// Error message rendered in the feed.
    Error,
}

/// A single entry in the chronological feed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedMessage {
    /// Who produced the message.
    pub role: MessageRole,
    /// Text content of the message.
    pub content: String,
}

/// Current interaction mode of the application.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ActiveMode {
    /// Standard prompt mode.
    #[default]
    Normal,
    /// User is responding to a `/daily` micro-challenge.
    DailyChallenge {
        /// The generated challenge prompt shown to the user.
        prompt: String,
    },
}

/// Pure, testable UI and input-buffer state.
#[derive(Debug, Clone, Default)]
pub struct AppState {
    input: String,
    cursor: usize,
    popover_index: usize,
    messages: Vec<FeedMessage>,
    active_mode: ActiveMode,
    is_loading: bool,
    loading_status: Option<String>,
    should_quit: bool,
}

impl AppState {
    /// Creates a new empty [`AppState`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the current input buffer.
    pub fn input(&self) -> &str {
        &self.input
    }

    /// Returns the current cursor byte offset in the input buffer.
    #[allow(dead_code)]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Returns the cursor position in Unicode scalar values (characters).
    pub fn cursor_char_index(&self) -> usize {
        self.input[..self.cursor].chars().count()
    }

    /// Returns the currently selected popover item index.
    pub fn popover_index(&self) -> usize {
        self.popover_index
    }

    /// Returns all feed messages in chronological order.
    pub fn messages(&self) -> &[FeedMessage] {
        &self.messages
    }

    /// Returns the active interaction mode.
    pub fn active_mode(&self) -> &ActiveMode {
        &self.active_mode
    }

    /// Sets the active interaction mode.
    pub fn set_active_mode(&mut self, mode: ActiveMode) {
        self.active_mode = mode;
    }

    /// Returns whether an async LLM request is currently in flight.
    pub fn is_loading(&self) -> bool {
        self.is_loading
    }

    /// Sets the loading indicator state.
    pub fn set_loading(&mut self, loading: bool) {
        self.is_loading = loading;
        if loading {
            if self.loading_status.is_none() {
                self.loading_status = Some("◌ Thinking...".to_string());
            }
        } else {
            self.loading_status = None;
        }
    }

    /// Sets the loading indicator with a custom status message shown in the feed.
    pub fn set_loading_status(&mut self, status: impl Into<String>) {
        self.is_loading = true;
        self.loading_status = Some(status.into());
    }

    /// Returns the active transient loading status line, if any.
    pub fn loading_status(&self) -> Option<&str> {
        self.loading_status.as_deref()
    }

    /// Returns whether the application should exit.
    pub fn should_quit(&self) -> bool {
        self.should_quit
    }

    /// Marks the application to exit.
    pub fn quit(&mut self) {
        self.should_quit = true;
    }

    /// Appends a message to the chronological feed.
    pub fn push_message(&mut self, role: MessageRole, content: impl Into<String>) {
        self.messages.push(FeedMessage {
            role,
            content: content.into(),
        });
    }

    /// Inserts a character at the current cursor position.
    pub fn insert_char(&mut self, ch: char) {
        self.input.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
        self.popover_index = 0;
    }

    /// Deletes the character immediately before the cursor.
    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        if let Some((prev_idx, _)) = self.input[..self.cursor].char_indices().next_back() {
            self.input.remove(prev_idx);
            self.cursor = prev_idx;
            self.popover_index = 0;
        }
    }

    /// Deletes the character at the current cursor position.
    pub fn delete_char(&mut self) {
        if self.cursor >= self.input.len() {
            return;
        }
        self.input.remove(self.cursor);
        self.popover_index = 0;
    }

    /// Moves the cursor one character to the left.
    pub fn move_left(&mut self) {
        if self.cursor == 0 {
            return;
        }
        if let Some((prev_idx, _)) = self.input[..self.cursor].char_indices().next_back() {
            self.cursor = prev_idx;
        }
    }

    /// Moves the cursor one character to the right.
    pub fn move_right(&mut self) {
        if self.cursor >= self.input.len() {
            return;
        }
        if let Some(ch) = self.input[self.cursor..].chars().next() {
            self.cursor += ch.len_utf8();
        }
    }

    /// Moves the cursor to the start of the input buffer.
    pub fn move_home(&mut self) {
        self.cursor = 0;
    }

    /// Moves the cursor to the end of the input buffer.
    pub fn move_end(&mut self) {
        self.cursor = self.input.len();
    }

    /// Returns matching slash commands when the popover should be visible.
    ///
    /// The popover opens when the input starts with `/` and closes once
    /// whitespace is typed or the buffer is cleared.
    pub fn popover_items(&self) -> Vec<&'static CommandSpec> {
        if !self.input.starts_with('/') || self.input.contains(char::is_whitespace) {
            return Vec::new();
        }
        commands::filter_commands(&self.input)
    }

    /// Returns `true` when the slash-command popover is open.
    pub fn is_popover_open(&self) -> bool {
        !self.popover_items().is_empty()
    }

    /// Moves the popover selection up, wrapping around safely.
    pub fn popover_up(&mut self) {
        let len = self.popover_items().len();
        if len == 0 {
            self.popover_index = 0;
            return;
        }
        if self.popover_index == 0 || self.popover_index >= len {
            self.popover_index = len - 1;
        } else {
            self.popover_index -= 1;
        }
    }

    /// Moves the popover selection down, wrapping around safely.
    pub fn popover_down(&mut self) {
        let len = self.popover_items().len();
        if len == 0 {
            self.popover_index = 0;
            return;
        }
        self.popover_index = (self.popover_index + 1) % len;
    }

    /// Autocompletes the selected slash command into the input buffer.
    pub fn autocomplete_popover(&mut self) -> bool {
        let items = self.popover_items();
        if items.is_empty() {
            return false;
        }
        let idx = self.popover_index.min(items.len() - 1);
        self.input = items[idx].name.to_string();
        self.cursor = self.input.len();
        self.popover_index = 0;
        true
    }

    /// Submits the current input buffer (resolving any active popover selection)
    /// and resets the buffer, cursor, and popover selection.
    pub fn submit(&mut self) -> String {
        let items = self.popover_items();
        let submitted = if !items.is_empty() {
            let idx = self.popover_index.min(items.len() - 1);
            items[idx].name.to_string()
        } else {
            self.input.clone()
        };
        self.input.clear();
        self.cursor = 0;
        self.popover_index = 0;
        submitted
    }
}

/// RAII guard that enables terminal raw mode and alternate screen on creation
/// and always restores the terminal on drop (including on error or panic).
struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode().context("failed to enable terminal raw mode")?;
        if let Err(err) = crossterm::execute!(io::stdout(), EnterAlternateScreen, Hide) {
            let _ = disable_raw_mode();
            return Err(err).context("failed to enter alternate screen");
        }
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = crossterm::execute!(io::stdout(), Show, LeaveAlternateScreen);
        let _ = disable_raw_mode();
    }
}

enum LlmOutcome {
    Daily(Result<String>),
    Review {
        user_input: String,
        system_prompt: String,
        result: Result<String>,
    },
    ModelList(Result<Vec<String>>),
    ModelPull {
        model: String,
        result: Result<()>,
    },
}

/// Runs the interactive terminal UI loop until the user exits.
pub async fn run(mut config: Config, db: Db) -> Result<()> {
    let _guard = TerminalGuard::enter()?;

    let mut state = AppState::new();
    let mut streak = db
        .current_streak(Local::now().date_naive())
        .unwrap_or_default();

    state.push_message(MessageRole::System, i18n::t(&config.lang, "welcome"));
    state.push_message(
        MessageRole::System,
        i18n::t(&config.lang, "prompt_placeholder"),
    );

    let (term_tx, mut term_rx) = mpsc::unbounded_channel::<Event>();
    let running = Arc::new(AtomicBool::new(true));
    let reader_running = Arc::clone(&running);

    let reader_handle = tokio::task::spawn_blocking(move || {
        while reader_running.load(Ordering::Relaxed) {
            match event::poll(Duration::from_millis(50)) {
                Ok(true) => {
                    if let Ok(ev) = event::read()
                        && term_tx.send(ev).is_err()
                    {
                        break;
                    }
                }
                Ok(false) => {}
                Err(_) => break,
            }
        }
    });

    let (llm_tx, mut llm_rx) = mpsc::unbounded_channel::<LlmOutcome>();

    render(&state, &config, streak)?;

    while !state.should_quit() {
        tokio::select! {
            maybe_event = term_rx.recv() => {
                let Some(ev) = maybe_event else {
                    break;
                };
                match ev {
                    Event::Key(key) if key.kind == KeyEventKind::Press => {
                        handle_key_event(key, &mut state, &mut config, &db, &mut streak, &llm_tx);
                    }
                    Event::Resize(_, _) => {}
                    _ => {}
                }
                render(&state, &config, streak)?;
            }
            maybe_llm = llm_rx.recv() => {
                if let Some(outcome) = maybe_llm {
                    state.set_loading(false);
                    handle_llm_outcome(outcome, &mut state, &db, &mut streak);
                    render(&state, &config, streak)?;
                }
            }
        }
    }

    running.store(false, Ordering::Relaxed);
    let _ = reader_handle.await;

    Ok(())
}

fn handle_key_event(
    key: KeyEvent,
    state: &mut AppState,
    config: &mut Config,
    db: &Db,
    streak: &mut u32,
    llm_tx: &mpsc::UnboundedSender<LlmOutcome>,
) {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    if ctrl && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('d')) {
        state.quit();
        return;
    }

    match key.code {
        KeyCode::Up => {
            if state.is_popover_open() {
                state.popover_up();
            }
        }
        KeyCode::Down => {
            if state.is_popover_open() {
                state.popover_down();
            }
        }
        KeyCode::Tab => {
            state.autocomplete_popover();
        }
        KeyCode::Left => state.move_left(),
        KeyCode::Right => state.move_right(),
        KeyCode::Home => state.move_home(),
        KeyCode::End => state.move_end(),
        KeyCode::Backspace => state.backspace(),
        KeyCode::Delete => state.delete_char(),
        KeyCode::Enter => {
            let raw = state.submit();
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return;
            }
            state.push_message(MessageRole::User, trimmed.to_string());
            execute_command(trimmed, state, config, db, streak, llm_tx);
        }
        KeyCode::Char(ch) if !ctrl => {
            state.insert_char(ch);
        }
        _ => {}
    }
}

fn execute_command(
    raw: &str,
    state: &mut AppState,
    config: &mut Config,
    db: &Db,
    _streak: &mut u32,
    llm_tx: &mpsc::UnboundedSender<LlmOutcome>,
) {
    match commands::parse_input(raw) {
        ParsedCommand::Quit => {
            state.quit();
        }
        ParsedCommand::Help => {
            let lines: Vec<String> = commands::COMMANDS
                .iter()
                .map(|c| format!("{:<36} {}", c.usage, c.description))
                .collect();
            state.push_message(MessageRole::System, lines.join("\n"));
        }
        ParsedCommand::VocabList => match db.list_vocab(20) {
            Ok(entries) if entries.is_empty() => {
                state.push_message(MessageRole::System, i18n::t(&config.lang, "vocab_empty"));
            }
            Ok(entries) => {
                let lines: Vec<String> = entries
                    .into_iter()
                    .map(|e| {
                        if e.context.is_empty() {
                            format!("• {} — {}", e.term, e.meaning)
                        } else {
                            format!("• {} — {} ({})", e.term, e.meaning, e.context)
                        }
                    })
                    .collect();
                state.push_message(MessageRole::System, lines.join("\n"));
            }
            Err(err) => {
                state.push_message(MessageRole::Error, format!("Database error: {err}"));
            }
        },
        ParsedCommand::VocabAdd { term, meaning } => {
            if let Err(err) = db.add_vocab(&term, &meaning, "") {
                state.push_message(MessageRole::Error, format!("Database error: {err}"));
            } else {
                state.push_message(
                    MessageRole::System,
                    format!(
                        "{} ({term} — {meaning})",
                        i18n::t(&config.lang, "vocab_added")
                    ),
                );
            }
        }
        ParsedCommand::Lang { code } => {
            if !SUPPORTED_LANGS.contains(&code.as_str()) {
                state.push_message(
                    MessageRole::Error,
                    format!(
                        "Unsupported language '{code}'. Expected one of: {}",
                        SUPPORTED_LANGS.join(", ")
                    ),
                );
                return;
            }
            let prev = config.lang.clone();
            config.lang = code;
            if let Err(err) = config.save() {
                config.lang = prev;
                state.push_message(MessageRole::Error, format!("Failed to save config: {err}"));
            } else {
                state.push_message(MessageRole::System, i18n::t(&config.lang, "lang_changed"));
            }
        }
        ParsedCommand::Level { level } => {
            if level.trim().is_empty() {
                state.push_message(MessageRole::System, "Usage: /level <A1|A2|B1|B2|C1|C2>");
                return;
            }
            let parsed = match level.parse::<ProficiencyLevel>() {
                Ok(lvl) => lvl,
                Err(err) => {
                    state.push_message(MessageRole::Error, err.to_string());
                    return;
                }
            };
            let prev = config.level;
            config.level = parsed;
            if let Err(err) = config.save() {
                config.level = prev;
                state.push_message(MessageRole::Error, format!("Failed to save config: {err}"));
            } else {
                state.push_message(
                    MessageRole::System,
                    format!("Proficiency level set to {}.", config.level),
                );
            }
        }
        ParsedCommand::ConfigShow => {
            let masked = config.masked_api_key();
            let key_display = if masked.is_empty() {
                "(not set)".to_string()
            } else {
                masked
            };
            let summary = format!(
                "provider: {:?}\nbase_url: {}\nmodel:    {}\nlang:     {}\nlevel:    {}\napi_key:  {}\n\nTip: For OpenAI-compatible endpoints (Gemini, Groq, OpenRouter, Ollama), set provider=openai and update base_url + model.",
                config.provider,
                config.base_url,
                config.model,
                config.lang,
                config.level,
                key_display
            );
            state.push_message(MessageRole::System, summary);
        }
        ParsedCommand::ConfigSet { key, value } => {
            let prev = config.clone();
            match key.as_str() {
                "provider" => match value.to_ascii_lowercase().as_str() {
                    "openai" => config.provider = ProviderKind::OpenAi,
                    "anthropic" => config.provider = ProviderKind::Anthropic,
                    _ => {
                        state.push_message(
                            MessageRole::Error,
                            format!(
                                "Unknown provider '{value}'. Expected 'openai' or 'anthropic'."
                            ),
                        );
                        return;
                    }
                },
                "base_url" => config.base_url = value,
                "model" => config.model = value,
                "api_key" => config.api_key = value,
                _ => {
                    state.push_message(
                        MessageRole::Error,
                        format!(
                            "Unknown config key '{key}'. Expected: provider, base_url, model, api_key."
                        ),
                    );
                    return;
                }
            }
            if let Err(err) = config.save() {
                *config = prev;
                state.push_message(MessageRole::Error, format!("Failed to save config: {err}"));
            } else {
                state.push_message(MessageRole::System, i18n::t(&config.lang, "config_saved"));
            }
        }
        ParsedCommand::ModelList => {
            if state.is_loading() {
                state.push_message(MessageRole::System, "Already waiting for a response...");
                return;
            }
            spawn_model_list_request(state, config, llm_tx);
        }
        ParsedCommand::ModelPull { name } => {
            if state.is_loading() {
                state.push_message(MessageRole::System, "Already waiting for a response...");
                return;
            }
            spawn_model_pull_request(name, state, config, llm_tx);
        }
        ParsedCommand::ModelUse { name } => {
            let prev = config.clone();
            config.model = name;
            if let Err(err) = config.save() {
                *config = prev;
                state.push_message(MessageRole::Error, format!("Failed to save config: {err}"));
            } else {
                state.push_message(
                    MessageRole::System,
                    format!("Active model switched to '{}'.", config.model),
                );
            }
        }
        ParsedCommand::ModelLocal { name } => {
            let prev = config.clone();
            config.provider = ProviderKind::OpenAi;
            config.base_url = ollama::DEFAULT_OLLAMA_OPENAI_BASE_URL.to_string();
            config.api_key = String::new();
            config.model = name;
            if let Err(err) = config.save() {
                *config = prev;
                state.push_message(MessageRole::Error, format!("Failed to save config: {err}"));
            } else {
                state.push_message(
                    MessageRole::System,
                    format!(
                        "Switched to local Ollama profile (model: '{}', base_url: {}).",
                        config.model, config.base_url
                    ),
                );
            }
        }
        ParsedCommand::ProfileList => {
            if config.profiles.is_empty() {
                state.push_message(
                    MessageRole::System,
                    "No saved profiles. Save the current config with: /profile save <name>",
                );
            } else {
                let lines: Vec<String> = config
                    .profiles
                    .iter()
                    .map(|(name, profile)| {
                        let masked = profile.masked_api_key();
                        let key_display = if masked.is_empty() {
                            "(not set)".to_string()
                        } else {
                            masked
                        };
                        format!(
                            "• {name} — provider: {:?}, model: {}, base_url: {}, api_key: {}",
                            profile.provider, profile.model, profile.base_url, key_display
                        )
                    })
                    .collect();
                state.push_message(
                    MessageRole::System,
                    format!("Saved profiles:\n{}", lines.join("\n")),
                );
            }
        }
        ParsedCommand::ProfileSave { name } => {
            let prev = config.clone();
            config.save_profile(&name);
            if let Err(err) = config.save() {
                *config = prev;
                state.push_message(MessageRole::Error, format!("Failed to save config: {err}"));
            } else {
                state.push_message(
                    MessageRole::System,
                    format!(
                        "Saved profile '{}' ({:?}, model: {}).",
                        name.trim(),
                        config.provider,
                        config.model
                    ),
                );
            }
        }
        ParsedCommand::ProfileUse { name } => {
            let prev = config.clone();
            if let Err(err) = config.apply_profile(&name) {
                state.push_message(MessageRole::Error, err.to_string());
                return;
            }
            if let Err(err) = config.save() {
                *config = prev;
                state.push_message(MessageRole::Error, format!("Failed to save config: {err}"));
            } else {
                state.push_message(
                    MessageRole::System,
                    format!(
                        "Switched to profile '{}' (provider: {:?}, model: {}, base_url: {}).",
                        name.trim(),
                        config.provider,
                        config.model,
                        config.base_url
                    ),
                );
            }
        }
        ParsedCommand::ProfileDelete { name } => {
            let prev = config.clone();
            if let Err(err) = config.delete_profile(&name) {
                state.push_message(MessageRole::Error, err.to_string());
                return;
            }
            if let Err(err) = config.save() {
                *config = prev;
                state.push_message(MessageRole::Error, format!("Failed to save config: {err}"));
            } else {
                state.push_message(
                    MessageRole::System,
                    format!("Deleted profile '{}'.", name.trim()),
                );
            }
        }
        ParsedCommand::Daily { topic } => {
            if state.is_loading() {
                state.push_message(MessageRole::System, "Already waiting for a response...");
                return;
            }
            spawn_daily_request(topic, state, config, llm_tx);
        }
        ParsedCommand::Review { text } => {
            if text.is_empty() {
                state.push_message(MessageRole::System, "Usage: /review <text>");
                return;
            }
            if state.is_loading() {
                state.push_message(MessageRole::System, "Already waiting for a response...");
                return;
            }
            spawn_review_request(text, state, config, llm_tx);
        }
        ParsedCommand::PlainText(text) => {
            if text.is_empty() {
                return;
            }
            if state.is_loading() {
                state.push_message(MessageRole::System, "Already waiting for a response...");
                return;
            }
            spawn_review_request(text, state, config, llm_tx);
        }
        ParsedCommand::Unknown(cmd) => {
            state.push_message(
                MessageRole::Error,
                format!("{} ({cmd})", i18n::t(&config.lang, "unknown_command")),
            );
        }
    }
}

fn build_provider_or_report(
    state: &mut AppState,
    config: &Config,
) -> Option<Box<dyn llm::LlmProvider>> {
    match llm::from_config(config) {
        Ok(provider) => Some(provider),
        Err(err) => {
            let msg = if config.api_key.trim().is_empty() {
                format!("{} ({err})", i18n::t(&config.lang, "no_api_key"))
            } else {
                format!("Configuration error: {err}")
            };
            state.push_message(MessageRole::Error, msg);
            None
        }
    }
}

fn spawn_daily_request(
    topic: Option<String>,
    state: &mut AppState,
    config: &Config,
    llm_tx: &mpsc::UnboundedSender<LlmOutcome>,
) {
    let Some(provider) = build_provider_or_report(state, config) else {
        return;
    };
    let system_prompt = commands::daily_system_prompt(&config.lang, config.level);
    let user_message = match topic {
        Some(t) => format!(
            "Generate today's short developer English micro-challenge focused on this topic: {t}. Do not ask clarifying questions; output the challenge directly."
        ),
        None => "Generate today's short developer English micro-challenge now. Pick a random realistic scenario (standup, PR comment, or bug report). Do not ask clarifying questions; output the challenge directly.".to_string(),
    };
    let tx = llm_tx.clone();
    state.set_loading_status("◌ Generating...");

    tokio::spawn(async move {
        let result = provider.send(&system_prompt, &user_message).await;
        let _ = tx.send(LlmOutcome::Daily(result));
    });
}

fn spawn_review_request(
    text: String,
    state: &mut AppState,
    config: &Config,
    llm_tx: &mpsc::UnboundedSender<LlmOutcome>,
) {
    let Some(provider) = build_provider_or_report(state, config) else {
        return;
    };
    let mut system_prompt = commands::review_system_prompt(&config.lang, config.level);
    if let ActiveMode::DailyChallenge { prompt } = state.active_mode() {
        system_prompt.push_str(&format!(
            "\n\nContext: The user is responding to this daily micro-challenge:\n{prompt}"
        ));
    }
    let tx = llm_tx.clone();
    state.set_loading_status("◌ Thinking...");

    tokio::spawn(async move {
        let result = provider.send(&system_prompt, &text).await;
        let _ = tx.send(LlmOutcome::Review {
            user_input: text,
            system_prompt,
            result,
        });
    });
}

fn spawn_model_list_request(
    state: &mut AppState,
    config: &Config,
    llm_tx: &mpsc::UnboundedSender<LlmOutcome>,
) {
    let host = ollama::host_from_base_url(&config.base_url);
    let tx = llm_tx.clone();
    state.set_loading_status("◌ Thinking...");

    tokio::spawn(async move {
        let result = ollama::list_local_models(&host).await;
        let _ = tx.send(LlmOutcome::ModelList(result));
    });
}

fn spawn_model_pull_request(
    model: String,
    state: &mut AppState,
    config: &Config,
    llm_tx: &mpsc::UnboundedSender<LlmOutcome>,
) {
    let host = ollama::host_from_base_url(&config.base_url);
    let tx = llm_tx.clone();
    state.push_message(
        MessageRole::System,
        format!("Pulling Ollama model '{model}' from {host}..."),
    );
    state.set_loading_status("◌ Pulling model...");

    tokio::spawn(async move {
        let result = ollama::pull_model(&host, &model).await;
        let _ = tx.send(LlmOutcome::ModelPull { model, result });
    });
}

fn handle_llm_outcome(outcome: LlmOutcome, state: &mut AppState, db: &Db, streak: &mut u32) {
    match outcome {
        LlmOutcome::Daily(Ok(response)) => {
            if let Err(err) = db.record_session("daily", "", "/daily", &response) {
                state.push_message(MessageRole::Error, format!("Failed to save session: {err}"));
            } else if let Err(err) = db.record_activity_today() {
                state.push_message(
                    MessageRole::Error,
                    format!("Failed to update streak: {err}"),
                );
            } else if let Ok(updated) = db.current_streak(Local::now().date_naive()) {
                *streak = updated;
            }
            state.set_active_mode(ActiveMode::DailyChallenge {
                prompt: response.clone(),
            });
            state.push_message(MessageRole::Assistant, response);
        }
        LlmOutcome::Daily(Err(err)) => {
            state.push_message(MessageRole::Error, format!("LLM error: {err}"));
        }
        LlmOutcome::Review {
            user_input,
            system_prompt,
            result: Ok(response),
        } => {
            if let Err(err) = db.record_session("review", &system_prompt, &user_input, &response) {
                state.push_message(MessageRole::Error, format!("Failed to save session: {err}"));
            } else if let Err(err) = db.record_activity_today() {
                state.push_message(
                    MessageRole::Error,
                    format!("Failed to update streak: {err}"),
                );
            } else if let Ok(updated) = db.current_streak(Local::now().date_naive()) {
                *streak = updated;
            }
            state.set_active_mode(ActiveMode::Normal);
            state.push_message(MessageRole::Assistant, response);
        }
        LlmOutcome::Review {
            result: Err(err), ..
        } => {
            state.push_message(MessageRole::Error, format!("LLM error: {err}"));
        }
        LlmOutcome::ModelList(Ok(models)) => {
            if models.is_empty() {
                state.push_message(
                    MessageRole::System,
                    "No local Ollama models found. Pull one with: /model pull <name>",
                );
            } else {
                let lines: Vec<String> = models.into_iter().map(|m| format!("• {m}")).collect();
                state.push_message(
                    MessageRole::System,
                    format!("Local Ollama models:\n{}", lines.join("\n")),
                );
            }
        }
        LlmOutcome::ModelList(Err(err)) => {
            state.push_message(MessageRole::Error, format!("Ollama error: {err}"));
        }
        LlmOutcome::ModelPull {
            model,
            result: Ok(()),
        } => {
            state.push_message(
                MessageRole::System,
                format!(
                    "Model '{model}' pulled successfully. Switch to it with: /model local {model}"
                ),
            );
        }
        LlmOutcome::ModelPull {
            model,
            result: Err(err),
        } => {
            state.push_message(
                MessageRole::Error,
                format!("Failed to pull model '{model}': {err}"),
            );
        }
    }
}

fn render(state: &AppState, config: &Config, streak: u32) -> Result<()> {
    let (cols, rows) = crossterm::terminal::size().unwrap_or((80, 24));
    let width = usize::from(cols.max(20));
    let height = usize::from(rows.max(6));

    let mut out = io::stdout();
    queue!(out, Hide, MoveTo(0, 0), Clear(ClearType::All))?;

    // 1. Top 1-line status header (muted gray / amber styling).
    let header_prefix = format!(
        "❯ yawp v0.1 · {} · {} · {} · ",
        config.model, config.lang, config.level
    );
    let header_streak = format!("{streak}d streak");
    let full_header = format_status_header(&config.model, &config.lang, config.level, streak);
    if full_header.chars().count() <= width {
        queue!(
            out,
            SetForegroundColor(Color::DarkGrey),
            Print(&header_prefix),
            SetForegroundColor(Color::Yellow),
            Print(&header_streak),
            ResetColor
        )?;
    } else {
        let truncated = truncate_chars(&full_header, width);
        queue!(
            out,
            SetForegroundColor(Color::DarkGrey),
            Print(truncated),
            ResetColor
        )?;
    }

    // Reserve bottom row for input prompt and optional popover.
    let prompt_row = height - 1;
    let popover_items = state.popover_items();
    let popover_rows = popover_items.len().min(7).min(height.saturating_sub(3));

    let feed_start_row = 2usize;
    let feed_end_row = prompt_row.saturating_sub(popover_rows);
    let feed_height = feed_end_row.saturating_sub(feed_start_row);

    // 2. Linear feed area.
    if feed_height > 0 {
        enum FeedLineStyle {
            Role(MessageRole),
            Loading,
        }

        let mut visual_lines: Vec<(FeedLineStyle, String)> = Vec::new();
        for msg in state.messages() {
            let prefix = match msg.role {
                MessageRole::User => "❯ ",
                MessageRole::Assistant => "● ",
                MessageRole::System => "  ",
                MessageRole::Error => "✗ ",
            };
            let indent = "  ";
            for (idx, raw_line) in msg.content.lines().enumerate() {
                let line_prefix = if idx == 0 { prefix } else { indent };
                let wrapped = wrap_line(raw_line, width.saturating_sub(2).max(1));
                for (w_idx, chunk) in wrapped.into_iter().enumerate() {
                    let p = if w_idx == 0 { line_prefix } else { indent };
                    visual_lines.push((FeedLineStyle::Role(msg.role), format!("{p}{chunk}")));
                }
            }
            if msg.content.is_empty() {
                visual_lines.push((FeedLineStyle::Role(msg.role), prefix.to_string()));
            }
        }

        if let Some(status) = state.loading_status() {
            for chunk in wrap_line(status, width.saturating_sub(2).max(1)) {
                visual_lines.push((FeedLineStyle::Loading, chunk));
            }
        }

        let start = visual_lines.len().saturating_sub(feed_height);
        for (offset, (style, line)) in visual_lines[start..].iter().enumerate() {
            let row = u16::try_from(feed_start_row + offset).unwrap_or(u16::MAX);
            queue!(out, MoveTo(0, row))?;
            match style {
                FeedLineStyle::Role(MessageRole::User) => {
                    queue!(
                        out,
                        SetAttribute(Attribute::Bold),
                        Print(line),
                        SetAttribute(Attribute::Reset)
                    )?;
                }
                FeedLineStyle::Role(MessageRole::Assistant) => {
                    queue!(out, Print(line))?;
                }
                FeedLineStyle::Role(MessageRole::System) => {
                    queue!(
                        out,
                        SetForegroundColor(Color::DarkGrey),
                        Print(line),
                        ResetColor
                    )?;
                }
                FeedLineStyle::Role(MessageRole::Error) => {
                    queue!(out, SetForegroundColor(Color::Red), Print(line), ResetColor)?;
                }
                FeedLineStyle::Loading => {
                    queue!(
                        out,
                        SetForegroundColor(Color::Yellow),
                        Print(line),
                        ResetColor
                    )?;
                }
            }
        }
    }

    // 4. Slash command popover immediately above the prompt.
    if popover_rows > 0 {
        let popover_start = prompt_row - popover_rows;
        for (i, cmd) in popover_items.iter().take(popover_rows).enumerate() {
            let row = u16::try_from(popover_start + i).unwrap_or(0);
            let is_selected = i == state.popover_index().min(popover_items.len() - 1);
            let line = truncate_chars(&format!("  {:<28} {}", cmd.usage, cmd.description), width);
            queue!(out, MoveTo(0, row))?;
            if is_selected {
                queue!(
                    out,
                    SetForegroundColor(Color::Yellow),
                    SetAttribute(Attribute::Bold),
                    Print(line),
                    SetAttribute(Attribute::Reset),
                    ResetColor
                )?;
            } else {
                queue!(
                    out,
                    SetForegroundColor(Color::DarkGrey),
                    Print(line),
                    ResetColor
                )?;
            }
        }
    }

    // 3. Bottom input prompt: `❯ <input>`
    let prompt_y = u16::try_from(prompt_row).unwrap_or(0);
    let max_input_width = width.saturating_sub(2);
    let visible_input = truncate_chars(state.input(), max_input_width);
    queue!(
        out,
        MoveTo(0, prompt_y),
        SetForegroundColor(Color::Yellow),
        Print("❯ "),
        ResetColor,
        Print(visible_input)
    )?;

    let cursor_x = u16::try_from(2 + state.cursor_char_index().min(max_input_width)).unwrap_or(2);
    queue!(out, MoveTo(cursor_x, prompt_y), Show)?;
    out.flush()?;
    Ok(())
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

fn wrap_line(text: &str, max_width: usize) -> Vec<String> {
    if text.is_empty() {
        return vec![String::new()];
    }
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut count = 0usize;
    for ch in text.chars() {
        if count >= max_width {
            lines.push(std::mem::take(&mut current));
            count = 0;
        }
        current.push(ch);
        count += 1;
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typing_backspace_cursor_movement_and_clear_on_submit() {
        let mut state = AppState::new();
        for ch in ['h', 'e', 'l', 'o'] {
            state.insert_char(ch);
        }
        assert_eq!(state.input(), "helo");
        assert_eq!(state.cursor_char_index(), 4);

        // Move left once and insert missing 'l'
        state.move_left();
        assert_eq!(state.cursor_char_index(), 3);
        state.insert_char('l');
        assert_eq!(state.input(), "hello");
        assert_eq!(state.cursor_char_index(), 4);

        // Backspace removes the 'l' before cursor
        state.backspace();
        assert_eq!(state.input(), "helo");
        assert_eq!(state.cursor_char_index(), 3);

        state.move_right();
        assert_eq!(state.cursor_char_index(), 4);

        // Moving past bounds is a safe no-op
        state.move_right();
        assert_eq!(state.cursor_char_index(), 4);
        state.move_home();
        assert_eq!(state.cursor_char_index(), 0);
        state.move_left();
        assert_eq!(state.cursor_char_index(), 0);
        state.move_end();
        assert_eq!(state.cursor_char_index(), 4);

        let submitted = state.submit();
        assert_eq!(submitted, "helo");
        assert_eq!(state.input(), "");
        assert_eq!(state.cursor(), 0);
    }

    #[test]
    fn popover_opens_on_slash_and_closes_on_clear_or_space() {
        let mut state = AppState::new();
        assert!(!state.is_popover_open());

        state.insert_char('/');
        assert!(state.is_popover_open());
        assert_eq!(state.popover_items().len(), commands::COMMANDS.len());

        // Typing space closes the popover
        state.insert_char(' ');
        assert!(!state.is_popover_open());
        assert!(state.popover_items().is_empty());

        // Backspacing space re-opens it
        state.backspace();
        assert!(state.is_popover_open());

        // Backspacing '/' closes it
        state.backspace();
        assert_eq!(state.input(), "");
        assert!(!state.is_popover_open());
    }

    #[test]
    fn popover_navigation_wraps_safely() {
        let mut state = AppState::new();

        // Navigation when closed must not panic
        state.popover_up();
        state.popover_down();
        assert_eq!(state.popover_index(), 0);

        state.insert_char('/');
        let count = state.popover_items().len();
        assert!(count > 1);
        assert_eq!(state.popover_index(), 0);

        // Up from 0 wraps to last item
        state.popover_up();
        assert_eq!(state.popover_index(), count - 1);

        // Down from last item wraps back to 0
        state.popover_down();
        assert_eq!(state.popover_index(), 0);

        state.popover_down();
        assert_eq!(state.popover_index(), 1);
    }

    #[test]
    fn tab_autocompletes_selected_slash_command() {
        let mut state = AppState::new();
        state.insert_char('/');
        state.insert_char('r');
        assert!(state.is_popover_open());
        assert_eq!(state.popover_items()[0].name, "/review");

        assert!(state.autocomplete_popover());
        assert_eq!(state.input(), "/review");
        assert_eq!(state.cursor(), "/review".len());

        // Selecting second item with Down and pressing Tab
        let mut state2 = AppState::new();
        state2.insert_char('/');
        let second_name = state2.popover_items()[1].name;
        state2.popover_down();
        assert!(state2.autocomplete_popover());
        assert_eq!(state2.input(), second_name);
    }

    #[test]
    fn status_header_matches_expected_format() {
        let header = format_status_header("gpt-4o-mini", "pt-BR", ProficiencyLevel::B2, 7);
        assert_eq!(header, "❯ yawp v0.1 · gpt-4o-mini · pt-BR · B2 · 7d streak");
    }
}
