import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import pg from "pg";

const { Pool } = pg;
let pool;
let migration;

export function database() {
  const connectionString = process.env.KALEIDO_DATABASE_URL || process.env.DATABASE_URL;
  if (!connectionString) throw new Error("Database is not configured.");
  pool ??= new Pool({
    connectionString,
    max: 2,
    idleTimeoutMillis: 10_000,
    connectionTimeoutMillis: 8_000,
    statement_timeout: 10_000,
    application_name: "kaleido-support-qa",
  });
  return pool;
}

export async function ensureSchema(db = database()) {
  migration ??= (async () => {
    let client;
    try {
      const sql = readFileSync(fileURLToPath(new URL("../migrations/001_schema.sql", import.meta.url)), "utf8");
      client = await db.connect();
      await client.query("BEGIN");
      await client.query("SELECT pg_advisory_xact_lock(90427161)");
      await client.query(sql);
      await client.query("INSERT INTO kaleido_schema_migrations(version) VALUES (1) ON CONFLICT (version) DO NOTHING");
      await client.query("COMMIT");
    } catch (error) {
      if (client) await client.query("ROLLBACK").catch(() => {});
      migration = undefined;
      throw error;
    } finally {
      client?.release();
    }
  })();
  return migration;
}

export function resetSchemaCacheForTests() {
  migration = undefined;
}
