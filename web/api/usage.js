import { database, ensureSchema } from "./_db.js";
import { allowMethod, errorResponse, requireUser, send, USER_DAILY_LIMIT, GLOBAL_DAILY_LIMIT } from "./_http.js";

export default async function handler(req, res) {
  if (!allowMethod(req, res, "GET")) return;
  try {
    const ownerId = await requireUser(req);
    if (!ownerId) return send(res, 401, { error: "Sign in to see your usage." });
    const db = database();
    await ensureSchema(db);
    const day = new Date().toISOString().slice(0, 10);
    const [personal, shared] = await Promise.all([
      db.query("SELECT used FROM kaleido_usage_daily WHERE owner_id = $1 AND day = $2", [ownerId, day]),
      db.query("SELECT used FROM kaleido_global_usage_daily WHERE day = $1", [day]),
    ]);
    const reset = new Date();
    reset.setUTCDate(reset.getUTCDate() + 1);
    reset.setUTCHours(0, 0, 0, 0);
    return send(res, 200, {
      used: Number(personal.rows[0]?.used || 0),
      limit: USER_DAILY_LIMIT,
      remaining: Math.max(0, USER_DAILY_LIMIT - Number(personal.rows[0]?.used || 0)),
      sharedUsed: Number(shared.rows[0]?.used || 0),
      sharedLimit: GLOBAL_DAILY_LIMIT,
      resetAt: reset.toISOString(),
    });
  } catch (error) {
    return errorResponse(res, error);
  }
}
