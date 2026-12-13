import { createAuthClient } from "@neon/neon-js/auth";
import { BetterAuthVanillaAdapter } from "@neon/neon-js/auth/vanilla/adapters";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const state = { config: null, auth: null, user: null, token: null, evaluations: [], usage: null, view: "review", authMode: "signin", currentEvaluation: null, busy: false };
const fallbackFacets = [
  { id: "accuracy", label: "Accuracy", description: "Correct, internally consistent, and does not invent facts." },
  { id: "policy_adherence", label: "Policy fit", description: "Follows the supplied support policy and stated limits." },
  { id: "relevance", label: "Relevance", description: "Directly addresses the customer's request and next step." },
  { id: "clarity", label: "Clarity", description: "Easy to understand, specific, and well structured." },
  { id: "empathy", label: "Empathy", description: "Acknowledges the customer's situation without sounding scripted." },
];
const sample = {
  title: "Delayed parcel · sample case",
  customerMessage: "My parcel was supposed to arrive yesterday, but the tracking page has not changed in four days. I need it before Friday. Can you tell me what is happening?",
  agentReply: "I’m sorry the tracking has been stuck, especially with Friday coming up. I can see the shipment has not received a carrier scan since Monday. I’ve opened a trace with the carrier; it usually takes one business day for an update. If there’s still no movement by tomorrow afternoon, reply here and I’ll arrange the next available option. I can’t promise a delivery date until the carrier confirms it.",
  policyContext: "For a parcel with no carrier scan for 72 hours, open a carrier trace. Do not promise a delivery date without carrier confirmation. If the trace is unresolved after one business day, offer the customer the available reship or refund options under the order policy.",
};

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]);
}

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.classList.remove("show"), 3000);
}

function setService(stateName, label) {
  $("#service-dot").className = `status-dot ${stateName}`;
  $("#service-label").textContent = label;
}

function currentInput() {
  return {
    title: $("#review-title").value.trim(),
    customerMessage: $("#customer-message").value,
    agentReply: $("#agent-reply").value,
    policyContext: $("#policy-context").value,
    facets: $$("#criteria-list input:checked").map((input) => input.value),
  };
}

function updateCounts() {
  $("#customer-count").textContent = `${$("#customer-message").value.length.toLocaleString()} / 4,000`;
  $("#reply-count").textContent = `${$("#agent-reply").value.length.toLocaleString()} / 4,000`;
  updatePolicyCriterion();
}

function updateCriteriaCount() {
  const count = $$("#criteria-list input:checked").length;
  $("#criteria-count").textContent = `${count} selected`;
  $("#criteria-count").classList.toggle("invalid", count < 3);
}

function updatePolicyCriterion() {
  const policy = $("#policy-context");
  const criterion = $("#facet-policy_adherence");
  if (!policy || !criterion) return;
  if (policy.value.trim()) {
    if (criterion.disabled) criterion.checked = true;
    criterion.disabled = false;
  } else {
    criterion.checked = false;
    criterion.disabled = true;
  }
  updateCriteriaCount();
}

function renderCriteria() {
  const facets = state.config?.facets?.length ? state.config.facets : fallbackFacets;
  $("#criteria-list").innerHTML = facets.map((facet) => `<div class="criterion"><input id="facet-${escapeHtml(facet.id)}" type="checkbox" value="${escapeHtml(facet.id)}" checked /><label for="facet-${escapeHtml(facet.id)}" title="${escapeHtml(facet.description)}"><span class="checkmark">✓</span><span>${escapeHtml(facet.label)}</span></label></div>`).join("");
  $("#criteria-list").addEventListener("change", updateCriteriaCount);
  updatePolicyCriterion();
}

function renderUsage() {
  if (!state.user || !state.usage) {
    $("#usage-wrap").hidden = true;
    return;
  }
  $("#usage-wrap").hidden = false;
  $("#usage-text").textContent = `${state.usage.remaining} of ${state.usage.limit} left`;
  $("#usage-bar").style.width = `${Math.min(100, (state.usage.used / state.usage.limit) * 100)}%`;
}

function renderAccount() {
  const button = $("#account-button");
  $("#account-label").textContent = state.user?.name || state.user?.email?.split("@")[0] || "Sign in";
  $(".account-avatar").textContent = (state.user?.name || state.user?.email || "A").trim().charAt(0).toUpperCase();
  button.title = state.user ? "Open account options" : "Sign in or create an account";
  renderUsage();
}

function setView(view) {
  state.view = view;
  $("#review-view").hidden = view !== "review";
  $("#history-view").hidden = view !== "history";
  $$("[data-view]").forEach((button) => {
    const active = button.dataset.view === view;
    button.classList.toggle("active", active);
    if (button.getAttribute("role") === "tab") button.setAttribute("aria-selected", String(active));
  });
  if (view === "history" && state.user) refreshHistory();
}

function setAuthMode(mode) {
  state.authMode = mode;
  const signup = mode === "signup";
  $("#auth-title").textContent = signup ? "Make space for better reviews." : "Welcome back.";
  $("#auth-description").textContent = signup ? "Create a private workspace for your support quality reviews." : "Sign in to run evaluations and keep your review history.";
  $("#auth-submit span:first-child").textContent = signup ? "Create account" : "Sign in";
  $("#auth-password").autocomplete = signup ? "new-password" : "current-password";
  $("#auth-name-wrap").hidden = !signup;
  $("#auth-name").required = signup;
  $("#auth-switch-copy").textContent = signup ? "Already have an account?" : "New to Kaleido?";
  $("#auth-switch").textContent = signup ? "Sign in" : "Create an account";
  $("#auth-error").hidden = true;
}

function openAuth() {
  if (!state.auth) {
    showToast("Authentication is not configured for this deployment yet.");
    return;
  }
  if (!$("#auth-dialog").open) $("#auth-dialog").showModal();
}

async function getSession() {
  if (!state.auth) return null;
  const response = await state.auth.getSession();
  if (response?.error) throw response.error;
  const session = response?.data?.session || response?.session || null;
  state.token = session?.token || null;
  return session?.user || null;
}

async function refreshAccount() {
  try { state.user = await getSession(); }
  catch { state.user = null; state.token = null; }
  renderAccount();
  if (state.user) {
    await Promise.all([refreshUsage(), refreshHistory()]);
    setService("ready", "Secure workspace");
  }
}

async function api(path, options = {}) {
  const session = await getSession();
  const token = session?.token || state.token;
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.body) headers.set("Content-Type", "application/json");
  const response = await fetch(path, { ...options, headers, credentials: "same-origin" });
  let payload;
  try { payload = await response.json(); } catch { payload = {}; }
  if (!response.ok) {
    const error = new Error(payload.error || `Request failed (${response.status}).`);
    error.status = response.status;
    throw error;
  }
  return payload;
}

async function refreshUsage() {
  if (!state.user) return;
  try { state.usage = await api("/api/usage"); }
  catch { state.usage = null; }
  renderUsage();
}

function evaluationTitle(evaluation) {
  return evaluation?.input?.title || evaluation?.input?.customerMessage?.slice(0, 74) || "Untitled review";
}

async function refreshHistory() {
  if (!state.user) {
    state.evaluations = [];
    renderHistory();
    return;
  }
  try {
    const payload = await api("/api/evaluations");
    state.evaluations = payload.evaluations || [];
  } catch (error) {
    state.evaluations = [];
    if (error.status === 401) showToast("Your sign-in expired. Please sign in again.");
  }
  renderHistory();
}

function renderHistory() {
  $("#history-count").textContent = String(state.evaluations.length);
  $("#clear-history").hidden = !state.evaluations.length;
  if (!state.user) {
    $("#history-list").innerHTML = `<div class="history-empty"><strong>Your history is private.</strong>Sign in to see your saved reviews.<br><br><button class="inline-button" id="history-signin">Sign in to continue</button></div>`;
    $("#history-signin")?.addEventListener("click", openAuth);
    return;
  }
  if (!state.evaluations.length) {
    $("#history-list").innerHTML = `<div class="history-empty"><strong>No reviews saved yet.</strong>Start a new review and it will be waiting here when you need it.</div>`;
    return;
  }
  $("#history-list").innerHTML = state.evaluations.map((evaluation) => {
    const score = evaluation.result?.overallScore;
    const date = new Date(evaluation.createdAt).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
    return `<div class="history-row"><div class="history-main"><strong>${escapeHtml(evaluationTitle(evaluation))}</strong><span>${escapeHtml(evaluation.input?.customerMessage || "")}</span></div><span class="history-score">${score == null ? escapeHtml(evaluation.status) : `${Number(score).toFixed(1)} / 5`}</span><span class="history-time">${escapeHtml(date)}</span><span><button class="history-open" data-open="${escapeHtml(evaluation.id)}">Open</button> <button class="history-delete" data-delete="${escapeHtml(evaluation.id)}" aria-label="Delete ${escapeHtml(evaluationTitle(evaluation))}">Delete</button></span></div>`;
  }).join("");
  $$("[data-open]").forEach((button) => button.addEventListener("click", () => openEvaluation(button.dataset.open)));
  $$("[data-delete]").forEach((button) => button.addEventListener("click", () => deleteEvaluation(button.dataset.delete)));
}

function renderEvaluation(evaluation) {
  state.currentEvaluation = evaluation;
  $("#empty-result").hidden = true;
  $("#loading-result").hidden = true;
  const result = evaluation.result;
  if (!result) {
    $("#evaluation-result").hidden = true;
    return;
  }
  $("#evaluation-result").hidden = false;
  const date = new Date(result.evaluatedAt || evaluation.createdAt).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  const facets = result.facets.map((facet) => {
    const low = facet.score <= 2;
    return `<div class="facet-result"><div class="facet-head"><span class="facet-name">${escapeHtml(facet.label)}</span><span class="facet-score ${low ? "low" : ""}">${facet.score} <span style="color:#9aa39d">/ 5</span></span></div><p class="facet-rationale">${escapeHtml(facet.rationale)}</p><div class="evidence-box ${facet.evidence ? "" : "evidence-empty"}"><strong>${facet.evidence ? "Evidence" : "No direct quote"}</strong>${facet.evidence ? `“${escapeHtml(facet.evidence)}”` : "The model did not provide an exact excerpt from the reply."}</div>${facet.improvement ? `<p class="improvement"><strong>Try:</strong> ${escapeHtml(facet.improvement)}</p>` : ""}</div>`;
  }).join("");
  $("#evaluation-result").innerHTML = `<div class="result-content"><div class="result-top"><div><div class="section-kicker">REVIEW COMPLETE <span class="live-mark"></span></div><h2>${escapeHtml(evaluationTitle(evaluation))}</h2><div class="result-meta">${escapeHtml(date)} · ${escapeHtml(result.model || "Gemini")}</div></div><div class="overall-score"><span class="score-number">${Number(result.overallScore).toFixed(1)}</span><span class="score-scale">/ 5</span></div></div><p class="result-summary">${escapeHtml(result.summary)}</p><div class="facet-results">${facets}</div><div class="next-step"><strong>Reviewer next step</strong>${escapeHtml(result.nextStep)}</div>${result.suggestedReply ? `<div class="suggested"><div class="suggested-head"><strong>Suggested rewrite</strong><button id="copy-reply">Copy text</button></div><div class="suggested-copy" id="suggested-copy">${escapeHtml(result.suggestedReply)}</div></div>` : ""}<div class="result-bottom"><small>ADVISORY · NOT A CALIBRATED OR AUTOMATED DECISION</small><button id="delete-current">Delete review</button></div></div>`;
  $("#copy-reply")?.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(result.suggestedReply); showToast("Suggested reply copied."); }
    catch { showToast("Clipboard access is unavailable in this browser."); }
  });
  $("#delete-current")?.addEventListener("click", () => deleteEvaluation(evaluation.id));
}

function showLoading(isLoading) {
  state.busy = isLoading;
  const button = $("#evaluate-button");
  button.disabled = isLoading;
  $(".button-label", button).textContent = isLoading ? "Reviewing reply…" : "Review this reply";
  $("#empty-result").hidden = isLoading || Boolean(state.currentEvaluation?.result);
  $("#evaluation-result").hidden = isLoading || !state.currentEvaluation?.result;
  $("#loading-result").hidden = !isLoading;
}

async function runEvaluation(event) {
  event.preventDefault();
  if (state.busy) return;
  const input = currentInput();
  if (input.facets.length < 3) return showToast("Choose at least three review criteria.");
  if (!input.customerMessage.trim() || !input.agentReply.trim()) return showToast("Add both the customer message and agent reply.");
  if (!state.auth) return showToast("The sign-in service is not configured for this deployment.");
  if (!state.user) { openAuth(); return; }
  if (state.usage && state.usage.remaining <= 0) return showToast("You've used today's review allowance. It resets at midnight UTC.");
  state.currentEvaluation = null;
  showLoading(true);
  const idempotencyKey = crypto.randomUUID();
  try {
    const payload = await api("/api/evaluate", { method: "POST", body: JSON.stringify({ idempotencyKey, input }) });
    if (payload.evaluation?.result) {
      renderEvaluation(payload.evaluation);
      state.evaluations = [payload.evaluation, ...state.evaluations.filter((item) => item.id !== payload.evaluation.id)].slice(0, 30);
      await Promise.all([refreshUsage(), refreshHistory()]);
      showToast("Review saved to your private history.");
    } else {
      showToast("The review is still processing. Open History in a moment to check it.");
      await refreshHistory();
    }
  } catch (error) {
    $("#loading-result").hidden = true;
    $("#empty-result").hidden = false;
    showToast(error.message || "The review could not be completed.");
    if (error.status === 401) { state.user = null; state.token = null; renderAccount(); openAuth(); }
    await refreshUsage();
  } finally {
    showLoading(false);
  }
}

async function openEvaluation(id) {
  let evaluation = state.evaluations.find((item) => item.id === id);
  try {
    const payload = await api(`/api/evaluations?id=${encodeURIComponent(id)}`);
    evaluation = payload.evaluation;
  } catch { showToast("This review could not be opened."); return; }
  if (!evaluation) return;
  $("#review-title").value = evaluation.input?.title || "";
  $("#customer-message").value = evaluation.input?.customerMessage || "";
  $("#agent-reply").value = evaluation.input?.agentReply || "";
  $("#policy-context").value = evaluation.input?.policyContext || "";
  const selected = new Set(evaluation.input?.facets || []);
  $$("#criteria-list input").forEach((input) => { input.checked = selected.has(input.value); });
  updateCounts();
  renderEvaluation(evaluation);
  setView("review");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function deleteEvaluation(id) {
  if (!window.confirm("Delete this saved review? This cannot be undone.")) return;
  try {
    await api(`/api/evaluations?id=${encodeURIComponent(id)}`, { method: "DELETE" });
    state.evaluations = state.evaluations.filter((evaluation) => evaluation.id !== id);
    if (state.currentEvaluation?.id === id) {
      state.currentEvaluation = null;
      $("#evaluation-result").hidden = true;
      $("#empty-result").hidden = false;
    }
    renderHistory();
    showToast("Review deleted.");
  } catch (error) { showToast(error.message || "Could not delete this review."); }
}

async function clearHistory() {
  if (!window.confirm("Delete all of your saved reviews? This cannot be undone.")) return;
  try {
    await api("/api/evaluations?all=true", { method: "DELETE" });
    state.evaluations = [];
    state.currentEvaluation = null;
    $("#evaluation-result").hidden = true;
    $("#empty-result").hidden = false;
    renderHistory();
    showToast("Your saved review history was cleared.");
  } catch (error) { showToast(error.message || "Could not clear review history."); }
}

async function submitAuth(event) {
  event.preventDefault();
  const email = $("#auth-email").value.trim();
  const password = $("#auth-password").value;
  const signup = state.authMode === "signup";
  const button = $("#auth-submit");
  button.disabled = true;
  $("#auth-error").hidden = true;
  try {
    const response = signup
      ? await state.auth.signUp.email({ email, password, name: $("#auth-name").value.trim() })
      : await state.auth.signIn.email({ email, password });
    if (response?.error) throw new Error(response.error.message || "Authentication failed.");
    const user = await getSession();
    if (user) {
      state.user = user;
      $("#auth-dialog").close();
      renderAccount();
      await Promise.all([refreshUsage(), refreshHistory()]);
      showToast(signup ? "Your workspace is ready." : "Signed in.");
    } else if (signup) {
      setAuthMode("signin");
      $("#auth-error").textContent = "Account created. Check your inbox for any verification step, then sign in.";
      $("#auth-error").hidden = false;
    } else {
      throw new Error("Your session could not be loaded. Check the trusted domain settings and try again.");
    }
  } catch (error) {
    $("#auth-error").textContent = error.message || "Could not complete authentication. Check your details and try again.";
    $("#auth-error").hidden = false;
  } finally { button.disabled = false; }
}

async function initialize() {
  $("#evaluation-form").addEventListener("submit", runEvaluation);
  $("#auth-form").addEventListener("submit", submitAuth);
  $("#auth-switch").addEventListener("click", () => setAuthMode(state.authMode === "signup" ? "signin" : "signup"));
  $("#account-button").addEventListener("click", async () => {
    if (!state.user) return openAuth();
    if (window.confirm(`Sign out of ${state.user.email || "Kaleido"}?`)) {
      try { await state.auth.signOut(); } catch { /* local view is still cleared below */ }
      state.user = null; state.token = null; state.usage = null; state.evaluations = [];
      renderAccount(); renderHistory(); setService("ready", "Public workspace");
      showToast("Signed out.");
    }
  });
  $$("[data-view]").forEach((button) => button.addEventListener("click", () => setView(button.dataset.view)));
  $("#load-example").addEventListener("click", () => {
    $("#review-title").value = sample.title;
    $("#customer-message").value = sample.customerMessage;
    $("#agent-reply").value = sample.agentReply;
    $("#policy-context").value = sample.policyContext;
    updateCounts();
    showToast("Sample case loaded. Edit it or review as-is.");
  });
  $("#clear-history").addEventListener("click", clearHistory);
  for (const selector of ["#customer-message", "#agent-reply"]) $(selector).addEventListener("input", updateCounts);
  $("#policy-context").addEventListener("input", updatePolicyCriterion);
  $("#auth-dialog").addEventListener("click", (event) => { if (event.target === $("#auth-dialog")) $("#auth-dialog").close(); });
  try {
    const configResponse = await fetch("/api/config", { cache: "no-store" });
    if (!configResponse.ok) throw new Error("Config endpoint unavailable");
    state.config = await configResponse.json();
    if (state.config.authUrl) {
      state.auth = createAuthClient(state.config.authUrl, { adapter: BetterAuthVanillaAdapter({ fetchOptions: { credentials: "include" } }) });
      await refreshAccount();
    }
  } catch {
    state.config = { facets: fallbackFacets };
    setService("down", "API unavailable");
  }
  if (!state.auth) {
    setService("down", "Setup needed");
    renderHistory();
  }
  renderCriteria();
  try {
    const health = await fetch("/api/health", { cache: "no-store" });
    const data = await health.json();
    if (data.status === "ready") setService("ready", state.user ? "Secure workspace" : "Service ready");
    else setService("down", "Setup needed");
  } catch { if (state.auth) setService("down", "Service unreachable"); }
}

initialize();
