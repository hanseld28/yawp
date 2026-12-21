# yawp

```text
▀▄  ▀▄ ▄▀
 ▀▄  ▀▄▀ 
  █   █  
 ▄▀   █  
▀     ▀  
```

[![Crates.io](https://img.shields.io/crates/v/yawp.svg)](https://crates.io/crates/yawp)
[![GitHub Release](https://img.shields.io/github/v/release/hanseld28/yawp)](https://github.com/hanseld28/yawp/releases)
[![Release](https://github.com/hanseld28/yawp/actions/workflows/release.yml/badge.svg)](https://github.com/hanseld28/yawp/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

**English for devs · Direct from the terminal**

`yawp` is a local-first, Bring Your Own Model (BYOM) English coaching CLI with a minimalist, Claude Code–inspired terminal UX. Practice realistic developer English calibrated to your CEFR level (`A1`–`C2`) with PR-diff style feedback in your preferred language (`pt-BR`, `en`, or `es`).

<!-- Add terminal screenshot/GIF here -->

### Core Features

- **PR-Diff English Feedback:** Submit any technical text (or use `/review`) and get `-` original / `+` improved suggestions with concise tips.
- **Daily Micro-Challenges:** Run `/daily` (or `/daily <topic>`) for quick, realistic standup, PR comment, or bug report exercises.
- **CEFR-Calibrated Coaching:** Tune feedback complexity from `A1` (beginner) to `C2` (mastery) with `/level`.
- **Multi-Language Feedback:** Explanations in `pt-BR`, `en`, or `es` while keeping English examples and corrections in English.
- **BYOM (Cloud or Local):** Works with Gemini, OpenAI, Groq, OpenRouter, Anthropic, or completely offline via Ollama.
- **Saved Profiles & Vocabulary:** Switch between cloud and local setups in one command (`/profile`) and build your personal tech glossary (`/vocab`).

---

## Quick Setup

### Option A — Pre-built Binaries (No Rust Required)

Download the latest binary for your OS from [GitHub Releases](https://github.com/hanseld28/yawp/releases):

- **Linux:** `yawp-linux-x86_64`
- **Windows:** `yawp-windows-x86_64.exe`
- **macOS:** `yawp-macos-arm64` (Apple Silicon) or `yawp-macos-x86_64` (Intel)

On Linux/macOS, make the binary executable and move it to your `PATH` (e.g., `/usr/local/bin/yawp`):

```bash
chmod +x ./yawp-linux-x86_64
mv ./yawp-linux-x86_64 /usr/local/bin/yawp
```

On macOS, if Gatekeeper blocks the unsigned binary on first run, clear the quarantine attribute:

```bash
xattr -d com.apple.quarantine ./yawp
```

### Option B — Install via Cargo

Requires the Rust toolchain:

```bash
cargo install yawp
```

---

### Choose Your AI Provider

`yawp` supports both **Cloud APIs** (no extra software needed) and **Local / Offline models** (via Ollama).

#### Cloud (Recommended for Instant Setup)

Use any OpenAI-compatible provider (Gemini, OpenAI, Groq, OpenRouter) or Anthropic. For example, to configure **Gemini** using Google AI Studio's OpenAI-compatible endpoint inside `yawp`:

```text
/config provider openai
/config base_url https://generativelanguage.googleapis.com/v1beta/openai
/config model gemini-2.5-flash
/config api_key YOUR_GEMINI_API_KEY
```

#### Local / Offline (Optional — Requires Ollama)

Ollama is **optional** and only needed if you want to run models locally and offline.

1. Install Ollama on Linux/macOS:
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ```
   *(For Windows or other platforms, see [ollama.com](https://ollama.com).)*
2. Inside `yawp`, pull a lightweight model and activate it:
   ```text
   /model pull qwen2.5:1.5b
   /model local qwen2.5:1.5b
   ```
   > **Tip:** Smaller models (`qwen2.5:1.5b` or `qwen2.5:3b`) are much faster on CPU-only laptops.

---

## Usage & Quick Workflow

Launch `yawp` from your terminal:

```bash
yawp
```

A typical first session:

1. **Set your feedback language and CEFR level:**
   ```text
   /lang pt-BR
   /level B1
   ```
2. **Start a daily micro-challenge** (random or focused on a topic):
   ```text
   /daily
   /daily code review
   ```
3. **Reply directly in English** (plain text or `/review <text>`) to receive PR-diff style feedback and tips.
4. **Save useful terms to your glossary:**
   ```text
   /vocab add idempotent | Produces the same result on repeated retries
   ```
5. **Save provider profiles** so you can switch between cloud and offline in one command:
   ```text
   /profile save cloud
   /model local qwen2.5:1.5b
   /profile save local
   /profile use cloud
   ```

---

## Command Reference

| Command | Description |
| :--- | :--- |
| `/daily [topic]` | Generate a short developer Reading & Writing micro-challenge, optionally focused on `topic`. |
| `/review <text>` | Evaluate your English text with PR-diff style feedback (`-` original / `+` improved) and concise tips. |
| `/vocab` | List your recently saved vocabulary terms. |
| `/vocab add <term> \| <meaning>` | Save a new vocabulary term and meaning to your local glossary. |
| `/lang <pt-BR\|en\|es>` | Switch UI and feedback explanation language. |
| `/level <A1\|A2\|B1\|B2\|C1\|C2>` | Set your CEFR English proficiency level (`A1`–`C2`). |
| `/config` | Display the current provider configuration (with API key masked). |
| `/config <provider\|base_url\|model\|api_key> <value>` | Update a configuration field (e.g., `provider`, `base_url`, `model`, or `api_key`). |
| `/model list` | List locally installed Ollama models. |
| `/model pull <name>` | Pull a model via Ollama (e.g., `qwen2.5:1.5b`). |
| `/model use <name>` | Set the active model name in your current config. |
| `/model local <name>` | Switch provider to Ollama at `http://localhost:11434/v1` and activate `<name>`. |
| `/profile list` | List all saved provider profiles. |
| `/profile save <name>` | Save the current provider/model/endpoint/key setup as a named profile. |
| `/profile use <name>` | Switch active configuration to a saved profile. |
| `/profile delete <name>` | Delete a saved profile. |
| `/help` | Show available commands. |
| `/quit` | Exit the application. |

**Navigation:** Type `/` to open the command autocomplete popover, use `Up`/`Down` to navigate, `Tab` to autocomplete, `Enter` to submit, and `Ctrl+C` or `Ctrl+D` to exit.

---

## Data & Privacy (Local-First)

- **Strictly Local Storage:** All configuration, profiles, API keys, chat history, vocabulary, and daily streaks are stored locally on your machine using standard OS application directories (`directories::ProjectDirs::from("com", "yawp", "yawp")`).
- **No Telemetry:** `yawp` has no analytics or tracking servers. Your API keys are masked in UI displays and are never sent anywhere except to the LLM endpoint you configure.

---

## Contributing & Local Development

### Prerequisites

- Rust stable toolchain (edition 2024)

### Build & Run

```bash
cargo run
```

### Quality Gate

Before opening a pull request, ensure formatting, linting, and all tests pass:

```bash
cargo fmt --check && cargo clippy -- -D warnings && cargo test
```

### Contribution Guidelines

1. Fork the repository and create a feature branch.
2. Keep commits small and focused using [Conventional Commits](https://www.conventionalcommits.org/).
3. Open a PR with tests covering your changes.

### Adding a New UI Locale

1. Add a new translation file under `locales/` (e.g., `locales/fr.json`) matching the keys in `locales/en.json`.
2. Register the locale in `src/i18n.rs`.

---

## License

MIT License
