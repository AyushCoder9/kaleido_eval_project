import { database, ensureSchema } from "./_db.js";
import { allowMethod, send } from "./_http.js";

export default async function handler(req, res) {
  if (!allowMethod(req, res, "GET")) return;
  try {
    const db = database();
    await ensureSchema(db);
    await db.query("SELECT 1");
    const authConfigured = Boolean(process.env.NEON_AUTH_BASE_URL || process.env.KALEIDO_NEON_AUTH_BASE_URL || process.env.KALEIDO_VITE_NEON_AUTH_URL || process.env.VITE_NEON_AUTH_URL);
    const geminiConfigured = Boolean(process.env.GEMINI_API_KEY);
    return send(res, authConfigured && geminiConfigured ? 200 : 503, { status: authConfigured && geminiConfigured ? "ready" : "configuration_required", database: "connected", authentication: authConfigured ? "configured" : "missing", evaluator: geminiConfigured ? "configured" : "missing", model: process.env.GEMINI_MODEL || "gemini-3.8-flash" });
  } catch {
    return send(res, 503, { status: "unavailable", database: "unavailable" });
  }
}
