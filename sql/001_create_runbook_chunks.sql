BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS runbook_chunks (

    langchain_id TEXT PRIMARY KEY,

    content TEXT NOT NULL,

    embedding VECTOR(768) NOT NULL,

    langchain_metadata JSONB NOT NULL
        DEFAULT '{}'::JSONB

);

COMMIT;
