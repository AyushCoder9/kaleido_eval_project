import test from "node:test";
import assert from "node:assert/strict";
import { ensureSchema, resetSchemaCacheForTests } from "../api/_db.js";

function fakeClient() {
  const queries = [];
  let released = 0;
  return {
    queries,
    get released() { return released; },
    async query(sql) {
      queries.push(sql);
      return { rowCount: 1, rows: [] };
    },
    release() { released += 1; },
  };
}

test("schema initialization is shared across concurrent requests", async () => {
  resetSchemaCacheForTests();
  const client = fakeClient();
  let connections = 0;
  const db = { async connect() { connections += 1; return client; } };

  await Promise.all([ensureSchema(db), ensureSchema(db), ensureSchema(db)]);

  assert.equal(connections, 1);
  assert.equal(client.released, 1);
  assert.equal(client.queries.filter((query) => query === "BEGIN").length, 1);
  assert.ok(client.queries.some((query) => query.includes("pg_advisory_xact_lock")));
  assert.ok(client.queries.some((query) => query.includes("CREATE TABLE IF NOT EXISTS kaleido_evaluations")));
  assert.equal(client.queries.at(-1), "COMMIT");
});

test("a failed connection does not poison schema initialization for a warm function", async () => {
  resetSchemaCacheForTests();
  const client = fakeClient();
  let attempts = 0;
  const db = {
    async connect() {
      attempts += 1;
      if (attempts === 1) throw new Error("temporary database connection failure");
      return client;
    },
  };

  await assert.rejects(ensureSchema(db), /temporary database connection failure/);
  await ensureSchema(db);

  assert.equal(attempts, 2);
  assert.equal(client.released, 1);
  assert.equal(client.queries.at(-1), "COMMIT");
});

test("a failed migration rolls back, releases its connection, and can retry", async () => {
  resetSchemaCacheForTests();
  const failedClient = fakeClient();
  const originalQuery = failedClient.query.bind(failedClient);
  failedClient.query = async (sql) => {
    if (sql.includes("CREATE TABLE IF NOT EXISTS kaleido_evaluations")) throw new Error("migration failed");
    return originalQuery(sql);
  };
  const successfulClient = fakeClient();
  let connections = 0;
  const db = {
    async connect() {
      connections += 1;
      return connections === 1 ? failedClient : successfulClient;
    },
  };

  await assert.rejects(ensureSchema(db), /migration failed/);
  await ensureSchema(db);

  assert.equal(connections, 2);
  assert.equal(failedClient.queries.at(-1), "ROLLBACK");
  assert.equal(failedClient.released, 1);
  assert.equal(successfulClient.queries.at(-1), "COMMIT");
});
