-- Enable pgvector extension in the primary PR-Sentinel database
CREATE EXTENSION IF NOT EXISTS vector;

-- Create a dedicated database for self-hosted Langfuse telemetry
SELECT 'CREATE DATABASE langfuse'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'langfuse')\gexec
