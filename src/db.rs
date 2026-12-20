use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use chrono::{Duration, Local, NaiveDate, Utc};
use directories::ProjectDirs;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

/// A saved vocabulary entry from the local SQLite database.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabEntry {
    /// Auto-incremented database row ID.
    pub id: i64,
    /// English word or expression.
    pub term: String,
    /// Explanation or translation.
    pub meaning: String,
    /// Example sentence or usage context.
    pub context: String,
    /// RFC 3339 creation timestamp.
    pub created_at: String,
}

/// Local SQLite database wrapper for sessions, vocabulary, and practice streaks.
pub struct Db {
    conn: Connection,
}

impl Db {
    /// Opens (or creates) the default database in the user's application data directory.
    pub fn open_default() -> Result<Self> {
        let path = Self::default_path()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create database directory at {}",
                    parent.display()
                )
            })?;
        }

        let conn = Connection::open(&path)
            .with_context(|| format!("failed to open database at {}", path.display()))?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    /// Opens an in-memory SQLite database initialized with the application schema.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("failed to open in-memory database")?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    fn default_path() -> Result<PathBuf> {
        let dirs = ProjectDirs::from("com", "yawp", "yawp")
            .context("failed to determine user data directory")?;
        Ok(dirs.data_dir().join("yawp.db"))
    }

    fn init_schema(&self) -> Result<()> {
        self.conn
            .execute_batch(
                "PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    user_input TEXT NOT NULL,
                    feedback TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vocab (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    term TEXT NOT NULL UNIQUE,
                    meaning TEXT NOT NULL,
                    context TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS streaks (
                    date TEXT PRIMARY KEY
                );",
            )
            .context("failed to initialize database schema")?;
        Ok(())
    }

    /// Records a completed practice session and returns its row ID.
    pub fn record_session(
        &self,
        mode: &str,
        prompt: &str,
        user_input: &str,
        feedback: &str,
    ) -> Result<i64> {
        let created_at = Utc::now().to_rfc3339();
        self.conn
            .execute(
                "INSERT INTO sessions (mode, prompt, user_input, feedback, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![mode, prompt, user_input, feedback, created_at],
            )
            .context("failed to record practice session")?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Inserts or updates a vocabulary entry keyed by `term`.
    pub fn add_vocab(&self, term: &str, meaning: &str, context: &str) -> Result<()> {
        let created_at = Utc::now().to_rfc3339();
        self.conn
            .execute(
                "INSERT INTO vocab (term, meaning, context, created_at)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(term) DO UPDATE SET
                     meaning = excluded.meaning,
                     context = excluded.context",
                params![term, meaning, context, created_at],
            )
            .context("failed to upsert vocabulary entry")?;
        Ok(())
    }

    /// Lists up to `limit` vocabulary entries ordered from most recent to oldest.
    pub fn list_vocab(&self, limit: usize) -> Result<Vec<VocabEntry>> {
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, term, meaning, context, created_at
                 FROM vocab
                 ORDER BY id DESC
                 LIMIT ?1",
            )
            .context("failed to prepare vocabulary query")?;

        let rows = stmt
            .query_map(params![limit_i64], |row| {
                Ok(VocabEntry {
                    id: row.get(0)?,
                    term: row.get(1)?,
                    meaning: row.get(2)?,
                    context: row.get(3)?,
                    created_at: row.get(4)?,
                })
            })
            .context("failed to query vocabulary entries")?;

        let mut entries = Vec::new();
        for row in rows {
            entries.push(row.context("failed to read vocabulary row")?);
        }
        Ok(entries)
    }

    /// Records practice activity for today's local date.
    pub fn record_activity_today(&self) -> Result<()> {
        let today = Local::now().date_naive();
        self.record_activity_on(today)
    }

    /// Records practice activity for a specific date (idempotent).
    pub fn record_activity_on(&self, date: NaiveDate) -> Result<()> {
        let date_str = date.format("%Y-%m-%d").to_string();
        self.conn
            .execute(
                "INSERT OR IGNORE INTO streaks (date) VALUES (?1)",
                params![date_str],
            )
            .context("failed to record streak activity")?;
        Ok(())
    }

    /// Computes the number of consecutive active days ending on `today`.
    pub fn current_streak(&self, today: NaiveDate) -> Result<u32> {
        let today_str = today.format("%Y-%m-%d").to_string();
        let mut stmt = self
            .conn
            .prepare(
                "SELECT date FROM streaks
                 WHERE date <= ?1
                 ORDER BY date DESC",
            )
            .context("failed to prepare streak query")?;

        let rows = stmt
            .query_map(params![today_str], |row| row.get::<_, String>(0))
            .context("failed to query streak dates")?;

        let mut expected = today;
        let mut streak: u32 = 0;

        for row in rows {
            let date_str = row.context("failed to read streak date")?;
            let parsed = NaiveDate::parse_from_str(&date_str, "%Y-%m-%d")
                .with_context(|| format!("invalid date '{date_str}' in streaks table"))?;

            if parsed == expected {
                streak += 1;
                expected -= Duration::days(1);
            } else {
                break;
            }
        }

        Ok(streak)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_initializes_tables() {
        let db = Db::open_in_memory().unwrap();
        let mut stmt = db
            .conn
            .prepare(
                "SELECT name FROM sqlite_master
                 WHERE type = 'table' AND name IN ('sessions', 'vocab', 'streaks')",
            )
            .unwrap();
        let tables: Vec<String> = stmt
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(tables.len(), 3);
    }

    #[test]
    fn vocab_insert_upsert_and_list() {
        let db = Db::open_in_memory().unwrap();

        assert!(db.list_vocab(10).unwrap().is_empty());

        db.add_vocab(
            "resilient",
            "able to recover quickly",
            "Our service is resilient.",
        )
        .unwrap();
        db.add_vocab("concise", "brief and clear", "Keep your PR concise.")
            .unwrap();

        // Upsert existing term should update meaning/context without duplicating.
        db.add_vocab(
            "resilient",
            "strong and adaptable",
            "Resilient systems handle failure.",
        )
        .unwrap();

        let entries = db.list_vocab(10).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].term, "concise");
        assert_eq!(entries[1].term, "resilient");
        assert_eq!(entries[1].meaning, "strong and adaptable");
        assert_eq!(entries[1].context, "Resilient systems handle failure.");

        let limited = db.list_vocab(1).unwrap();
        assert_eq!(limited.len(), 1);
        assert_eq!(limited[0].term, "concise");
    }

    #[test]
    fn record_session_persists_row() {
        let db = Db::open_in_memory().unwrap();
        let id = db
            .record_session(
                "rewrite",
                "Make this more natural",
                "I am agree with you",
                "Say 'I agree with you.'",
            )
            .unwrap();
        assert!(id > 0);

        let (mode, user_input): (String, String) = db
            .conn
            .query_row(
                "SELECT mode, user_input FROM sessions WHERE id = ?1",
                params![id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(mode, "rewrite");
        assert_eq!(user_input, "I am agree with you");
    }

    #[test]
    fn current_streak_handles_edge_cases() {
        let today = NaiveDate::from_ymd_opt(2026, 12, 20).unwrap();

        // Empty DB -> 0
        let db = Db::open_in_memory().unwrap();
        assert_eq!(db.current_streak(today).unwrap(), 0);

        // Single day today -> 1
        db.record_activity_on(today).unwrap();
        db.record_activity_on(today).unwrap(); // idempotent
        assert_eq!(db.current_streak(today).unwrap(), 1);

        // Consecutive days: today, today - 1, today - 2 -> 3
        db.record_activity_on(today - Duration::days(1)).unwrap();
        db.record_activity_on(today - Duration::days(2)).unwrap();
        assert_eq!(db.current_streak(today).unwrap(), 3);

        // Broken streak gap: today - 4 (missing today - 3) -> still 3
        db.record_activity_on(today - Duration::days(4)).unwrap();
        assert_eq!(db.current_streak(today).unwrap(), 3);

        // Querying a future day with no activity on that day -> 0
        assert_eq!(db.current_streak(today + Duration::days(1)).unwrap(), 0);
    }
}
