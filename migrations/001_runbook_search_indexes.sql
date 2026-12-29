
-- Lesson 9.6.7: Production RAG storage enhancements
-- Target: public.runbook_chunks in the existing development database.
-- Requires pgvector with HNSW support and a vector(768) embedding column.
-- This migration adds indexes only; it does not change runbook contents.

BEGIN;

-- Fail rather than waiting indefinitely for a conflicting table lock.

SET LOCAL lock_timeout = '5s';


-- 1. Approximate nearest-neighbor search using cosine distance.

CREATE INDEX IF NOT EXISTS idx_runbook_chunks_embedding_hnsw
    ON public.runbook_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (
        m = 16,
        ef_construction = 64
    );


-- 2. JSONB containment queries.

CREATE INDEX IF NOT EXISTS idx_runbook_chunks_metadata_gin
    ON public.runbook_chunks
    USING gin (langchain_metadata jsonb_path_ops);


-- 3. Exact lookup of all chunks belonging to a document.

CREATE INDEX IF NOT EXISTS idx_runbook_chunks_document_id
    ON public.runbook_chunks
    ((langchain_metadata ->> 'document_id'));


-- Refresh query-planner statistics.

ANALYZE public.runbook_chunks;

COMMIT;

