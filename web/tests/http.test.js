import test from "node:test";
import assert from "node:assert/strict";
import { allowMethod, bodyObject, isSameOrigin, uuid } from "../api/_http.js";

function responseStub() {
  return { headers: {}, statusCode: 0, body: null, setHeader(key, value) { this.headers[key] = value; }, status(code) { this.statusCode = code; return this; }, json(body) { this.body = body; return this; } };
}

test("HTTP method guard accepts one of its allowed methods and rejects others", () => {
  const req = { method: "DELETE" };
  const res = responseStub();
  assert.equal(allowMethod(req, res, "GET, DELETE"), true);
  req.method = "POST";
  assert.equal(allowMethod(req, res, "GET, DELETE"), false);
  assert.equal(res.statusCode, 405);
  assert.equal(res.headers.Allow, "GET, DELETE");
});

test("same-origin check rejects cross-site mutation origins", () => {
  assert.equal(isSameOrigin({ headers: { origin: "https://kaleido.example", host: "kaleido.example" } }), true);
  assert.equal(isSameOrigin({ headers: { origin: "https://evil.example", host: "kaleido.example" } }), false);
});

test("body parser accepts object or JSON and rejects malformed and oversized requests", () => {
  assert.deepEqual(bodyObject({ headers: {}, body: { ok: true } }), { ok: true });
  assert.deepEqual(bodyObject({ headers: {}, body: "{\"ok\":true}" }), { ok: true });
  assert.equal(bodyObject({ headers: {}, body: "not-json" }), null);
  assert.equal(bodyObject({ headers: { "content-length": "25000" }, body: {} }), null);
});

test("evaluation IDs accept UUIDs only", () => {
  assert.equal(uuid("c589c3d1-775d-4cad-a3c9-8da2f7387d13"), true);
  assert.equal(uuid("../1"), false);
  assert.equal(uuid("not-a-uuid"), false);
});
