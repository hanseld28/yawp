mod commands;
mod config;
#[allow(dead_code)]
mod db;
mod i18n;
#[allow(dead_code)]
mod llm;
mod ollama;
mod ui;

use anyhow::Result;

use crate::config::Config;
use crate::db::Db;

#[tokio::main]
async fn main() -> Result<()> {
    let config = Config::load_or_default()?;
    let db = Db::open_default()?;
    ui::run(config, db).await
}
