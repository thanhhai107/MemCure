"""Local daily reservations for Cloudflare Workers AI BGE-M3 requests."""

from contextlib import closing
from datetime import datetime, timezone
import os
import sqlite3
from pathlib import Path

from memcure.core.errors import ConfigurationError, IntegrationUnavailable


MAX_DAILY_NEURONS = 8000
MICRONEURONS_PER_TOKEN = 1075


class CloudflareEmbeddingBudget:
    def __init__(self, database, account, tokenizer, daily_neurons):
        self.database = database
        self.account = account
        self.tokenizer = tokenizer
        self.limit = daily_neurons * 1_000_000

    @classmethod
    def from_environment(cls, account):
        database = os.environ.get("CLOUDFLARE_EMBEDDING_BUDGET_DB")
        tokenizer_path = os.environ.get("CLOUDFLARE_EMBEDDING_TOKENIZER")
        limit = os.environ.get("CLOUDFLARE_EMBEDDING_BUDGET_NEURONS")
        if not any((database, tokenizer_path, limit)):
            return None
        if not database or not Path(database).is_absolute() or not tokenizer_path:
            raise ConfigurationError("Cloudflare budgeting requires an absolute database path and a BGE-M3 tokenizer file")
        try:
            daily_neurons = int(limit) if limit else MAX_DAILY_NEURONS
        except ValueError as error:
            raise ConfigurationError("Invalid Cloudflare embedding neuron limit") from error
        if not 0 <= daily_neurons <= MAX_DAILY_NEURONS:
            raise ConfigurationError("Cloudflare embedding neuron limit must be between 0 and 8000")
        try:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(tokenizer_path)
            tokenizer.no_truncation()
            tokenizer.no_padding()
        except Exception as error:
            raise ConfigurationError("Cannot load the local BGE-M3 tokenizer for Cloudflare budgeting") from error
        return cls(database, account, tokenizer, daily_neurons)

    def reserve(self, texts):
        if texts is None:
            raise ConfigurationError("Cloudflare budgeting requires string embedding inputs")
        tokens = sum(len(row.ids) for row in self.tokenizer.encode_batch(texts, add_special_tokens=True))
        cost = tokens * MICRONEURONS_PER_TOKEN
        try:
            with closing(sqlite3.connect(self.database)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS embedding_usage (
                    account TEXT NOT NULL, utc_day TEXT NOT NULL, used INTEGER NOT NULL,
                    PRIMARY KEY (account, utc_day))""")
                db.execute("BEGIN IMMEDIATE")
                day = datetime.now(timezone.utc).date().isoformat()
                row = db.execute("SELECT used FROM embedding_usage WHERE account = ? AND utc_day = ?",
                                 (self.account, day)).fetchone()
                used = row[0] if row else 0
                if used + cost > self.limit:
                    raise IntegrationUnavailable("Cloudflare BGE-M3 daily embedding budget exhausted")
                db.execute("INSERT OR REPLACE INTO embedding_usage VALUES (?, ?, ?)",
                           (self.account, day, used + cost))
        except sqlite3.Error as error:
            raise IntegrationUnavailable("Cloudflare embedding budget database is unavailable") from error
