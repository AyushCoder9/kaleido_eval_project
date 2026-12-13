import { createRemoteJWKSet, jwtVerify } from "jose";

export const USER_DAILY_LIMIT = 8;
export const GLOBAL_DAILY_LIMIT = 50;
export const MAX_BODY_BYTES = 20_000;

let jwks;

export function send(res, status, body) {
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  return res.status(status).json(body);
}

export function allowMethod(req, res, method) {
  const allowed = Array.isArray(method) ? method : method.split(",").map((item) => item.trim());
  if (allowed.includes(req.method)) return true;
  res.setHeader("Allow", allowed.join(", "));
  send(res, 405, { error: "Method not allowed." });
  return false;
}

export function isSameOrigin(req) {
  const origin = req.headers.origin;
  if (!origin) return process.env.NODE_ENV !== "production";
  const requestHost = req.headers["x-forwarded-host"] || req.headers.host;
  try { return new URL(origin).host === requestHost; } catch { return false; }
}

export async function requireUser(req) {
  const authHeader = req.headers.authorization;
  if (typeof authHeader !== "string" || !authHeader.toLowerCase().startsWith("bearer ")) return null;
  const authBase = process.env.NEON_AUTH_BASE_URL || process.env.KALEIDO_NEON_AUTH_BASE_URL || process.env.KALEIDO_VITE_NEON_AUTH_URL || process.env.VITE_NEON_AUTH_URL;
  const jwksUrl = process.env.NEON_AUTH_JWKS_URL || process.env.KALEIDO_NEON_AUTH_JWKS_URL;
  if (!authBase) throw new Error("Authentication is not configured.");
  const baseUrl = new URL(authBase);
  const url = jwksUrl || `${authBase.replace(/\/$/, "")}/.well-known/jwks.json`;
  jwks ??= createRemoteJWKSet(new URL(url));
  try {
    const { payload } = await jwtVerify(authHeader.slice(7).trim(), jwks, {
      algorithms: ["EdDSA"],
      issuer: baseUrl.origin,
      audience: baseUrl.origin,
    });
    return typeof payload.sub === "string" && payload.sub ? payload.sub : null;
  } catch {
    return null;
  }
}

export function bodyObject(req) {
  if (Number(req.headers["content-length"] || 0) > MAX_BODY_BYTES) return null;
  if (typeof req.body === "string") {
    try { return JSON.parse(req.body); } catch { return null; }
  }
  return req.body && typeof req.body === "object" && !Array.isArray(req.body) ? req.body : null;
}

export function uuid(value) {
  return typeof value === "string" && /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(value);
}

export function errorResponse(res, error) {
  if (error?.name === "InputError") return send(res, 400, { error: error.message });
  if (error?.code === "QUOTA_USER" || error?.code === "QUOTA_GLOBAL") {
    return send(res, 429, { error: error.code === "QUOTA_USER" ? "You have reached today's evaluation limit. Come back after the UTC daily reset." : "Kaleido has reached today's shared evaluation limit. Please try again tomorrow." });
  }
  console.error("Kaleido request failed", { name: error?.name, code: error?.code || "internal" });
  return send(res, 500, { error: "The evaluation could not be completed. Your usage allowance remains reserved for this attempt." });
}
