import { randomUUID } from "node:crypto";
import { database, ensureSchema } from "./_db.js";
import { evaluateWithGemini, ProviderError } from "./_gemini.js";
import { InputError, validateEvaluationInput } from "./_domain.js";
import { allowMethod, bodyObject, errorResponse, GLOBAL_DAILY_LIMIT, isSameOrigin, requireUser, send, USER_DAILY_LIMIT, uuid } from "./_http.js";

async function reserveEvaluation(db, ownerId, idempotencyKey, input) {
  const client = await db.connect();
  const id = randomUUID();
  const day = new Date().toISOString().slice(0, 10);
  try {
    await client.query("BEGIN");
    await client.query("INSERT INTO kaleido_accounts(owner_id) VALUES ($1) ON CONFLICT (owner_id) DO NOTHING", [ownerId]);
    const inserted = await client.query(
      `INSERT INTO kaleido_evaluations(id, owner_id, idempotency_key, status, input)
       VALUES ($1, $2, $3, 'pending', $4::jsonb)
       ON CONFLICT (owner_id, idempotency_key) DO NOTHING
       RETURNING id`,
      [id, ownerId, idempotencyKey, JSON.stringify(input)],
    );
    if (!inserted.rowCount) {
      const existing = await client.query(
        "SELECT id, status, input, result, created_at FROM kaleido_evaluations WHERE owner_id = $1 AND idempotency_key = $2",
        [ownerId, idempotencyKey],
      );
      await client.query("COMMIT");
      return { duplicate: true, evaluation: existing.rows[0] };
    }
    const global = await client.query(
      `INSERT INTO kaleido_global_usage_daily(day, used) VALUES ($1, 1)
       ON CONFLICT (day) DO UPDATE SET used = kaleido_global_usage_daily.used + 1
       WHERE kaleido_global_usage_daily.used < $2 RETURNING used`,
      [day, GLOBAL_DAILY_LIMIT],
    );
    if (!global.rowCount) throw Object.assign(new Error("Shared daily limit reached."), { code: "QUOTA_GLOBAL" });
    const personal = await client.query(
      `INSERT INTO kaleido_usage_daily(owner_id, day, used) VALUES ($1, $2, 1)
       ON CONFLICT (owner_id, day) DO UPDATE SET used = kaleido_usage_daily.used + 1
       WHERE kaleido_usage_daily.used < $3 RETURNING used`,
      [ownerId, day, USER_DAILY_LIMIT],
    );
    if (!personal.rowCount) throw Object.assign(new Error("Personal daily limit reached."), { code: "QUOTA_USER" });
    await client.query("COMMIT");
    return { duplicate: false, id, usedToday: personal.rows[0].used };
  } catch (error) {
    await client.query("ROLLBACK").catch(() => {});
    throw error;
  } finally {
    client.release();
  }
}

export default async function handler(req, res) {
  if (!allowMethod(req, res, "POST")) return;
  if (!isSameOrigin(req)) return send(res, 403, { error: "This request must come from Kaleido." });
  try {
    const ownerId = await requireUser(req);
    if (!ownerId) return send(res, 401, { error: "Sign in to evaluate a reply." });
    const body = bodyObject(req);
    if (!body || Buffer.byteLength(JSON.stringify(body), "utf8") > 20_000) return send(res, 413, { error: "The request is too large or invalid." });
    if (!uuid(body.idempotencyKey)) throw new InputError("Refresh the page and try again.");
    const input = validateEvaluationInput(body.input);
    const db = database();
    await ensureSchema(db);
    const reservation = await reserveEvaluation(db, ownerId, body.idempotencyKey, input);
    if (reservation.duplicate) {
      const existing = reservation.evaluation;
      if (existing.status === "completed") return send(res, 200, { evaluation: { id: existing.id, status: existing.status, input: existing.input, result: existing.result, createdAt: existing.created_at }, replayed: true });
      if (existing.status === "pending") return send(res, 202, { evaluation: { id: existing.id, status: existing.status }, replayed: true });
      return send(res, 409, { error: "This attempt has already failed. Start a new evaluation to retry; the attempt remains counted toward today's allowance." });
    }
    try {
      const result = await evaluateWithGemini(input);
      const updated = await db.query(
        `UPDATE kaleido_evaluations SET status = 'completed', result = $3::jsonb
         WHERE id = $1 AND owner_id = $2 RETURNING id, status, input, result, created_at`,
        [reservation.id, ownerId, JSON.stringify(result)],
      );
      return send(res, 201, { evaluation: { id: updated.rows[0].id, status: updated.rows[0].status, input: updated.rows[0].input, result: updated.rows[0].result, createdAt: updated.rows[0].created_at }, usage: { usedToday: reservation.usedToday, dailyLimit: USER_DAILY_LIMIT } });
    } catch (error) {
      await db.query("UPDATE kaleido_evaluations SET status = 'failed', error_code = $3 WHERE id = $1 AND owner_id = $2", [reservation.id, ownerId, error?.code || "evaluation_failed"]).catch(() => {});
      if (error instanceof ProviderError) {
        return send(res, error.status, { error: error.code === "provider_not_configured" ? "Gemini is not configured yet. Please contact the Kaleido owner." : "Gemini could not complete this review. The attempt has been counted; you can start a new evaluation." });
      }
      throw error;
    }
  } catch (error) {
    return errorResponse(res, error);
  }
}
