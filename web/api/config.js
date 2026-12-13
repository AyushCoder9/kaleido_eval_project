import { DEFAULT_FACETS } from "./_domain.js";
import { allowMethod, send, USER_DAILY_LIMIT } from "./_http.js";

export default function handler(req, res) {
  if (!allowMethod(req, res, "GET")) return;
  const authUrl = process.env.NEON_AUTH_BASE_URL || process.env.KALEIDO_NEON_AUTH_BASE_URL || process.env.KALEIDO_VITE_NEON_AUTH_URL || process.env.VITE_NEON_AUTH_URL || "";
  send(res, 200, { authUrl, facets: DEFAULT_FACETS, dailyLimit: USER_DAILY_LIMIT, productName: "Kaleido" });
}
