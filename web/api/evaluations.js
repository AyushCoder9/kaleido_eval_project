import { database, ensureSchema } from "./_db.js";
import { allowMethod, errorResponse, isSameOrigin, requireUser, send, uuid } from "./_http.js";

export default async function handler(req, res) {
  if (!allowMethod(req, res, "GET, DELETE")) return;
  if (req.method === "DELETE" && !isSameOrigin(req)) return send(res, 403, { error: "This request must come from Kaleido." });
  try {
    const ownerId = await requireUser(req);
    if (!ownerId) return send(res, 401, { error: "Sign in to access your review history." });
    const db = database();
    await ensureSchema(db);
    if (req.method === "GET") {
      const id = req.query?.id;
      if (id !== undefined) {
        if (!uuid(id)) return send(res, 400, { error: "Invalid evaluation ID." });
        const found = await db.query("SELECT id, status, input, result, created_at FROM kaleido_evaluations WHERE owner_id = $1 AND id = $2", [ownerId, id]);
        if (!found.rowCount) return send(res, 404, { error: "Evaluation not found." });
        const row = found.rows[0];
        return send(res, 200, { evaluation: { id: row.id, status: row.status, input: row.input, result: row.result, createdAt: row.created_at } });
      }
      const history = await db.query(
        "SELECT id, status, input, result, created_at FROM kaleido_evaluations WHERE owner_id = $1 ORDER BY created_at DESC LIMIT 30",
        [ownerId],
      );
      return send(res, 200, { evaluations: history.rows.map((row) => ({ id: row.id, status: row.status, input: row.input, result: row.result, createdAt: row.created_at })) });
    }
    if (req.query?.all === "true") {
      const deleted = await db.query("DELETE FROM kaleido_evaluations WHERE owner_id = $1", [ownerId]);
      return send(res, 200, { deleted: deleted.rowCount });
    }
    const id = req.query?.id;
    if (!uuid(id)) return send(res, 400, { error: "Choose a valid evaluation to delete." });
    const deleted = await db.query("DELETE FROM kaleido_evaluations WHERE owner_id = $1 AND id = $2", [ownerId, id]);
    if (!deleted.rowCount) return send(res, 404, { error: "Evaluation not found." });
    return send(res, 200, { deleted: 1 });
  } catch (error) {
    return errorResponse(res, error);
  }
}
