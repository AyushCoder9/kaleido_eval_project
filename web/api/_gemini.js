import { geminiRequest, parseGeminiOutput } from "./_domain.js";

export class ProviderError extends Error {
  constructor(code, status = 502) { super("Evaluation provider request failed."); this.name = "ProviderError"; this.code = code; this.status = status; }
}

export async function evaluateWithGemini(input) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) throw new ProviderError("provider_not_configured", 503);
  const model = process.env.GEMINI_MODEL || "gemini-3.8-flash";
  let response;
  try {
    response = await fetch("https://generativelanguage.googleapis.com/v1beta/interactions", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
      body: JSON.stringify({ ...geminiRequest(input, model), store: false }),
      signal: AbortSignal.timeout(25_000),
    });
  } catch (error) {
    throw new ProviderError(error?.name === "TimeoutError" ? "provider_timeout" : "provider_network");
  }
  if (!response.ok) throw new ProviderError(response.status === 429 ? "provider_rate_limit" : "provider_error", response.status === 429 ? 503 : 502);
  let payload;
  try { payload = await response.json(); } catch { throw new ProviderError("provider_invalid_json"); }
  try { return parseGeminiOutput(payload, input); } catch { throw new ProviderError("provider_invalid_output"); }
}
