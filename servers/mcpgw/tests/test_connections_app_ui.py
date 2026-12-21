"""Executable behavior tests for servers/mcpgw/apps/connections.html.

Runs the real inline script inside Node's vm module against a minimal fake DOM,
fake host postMessage bridge, and controlled fake timers so UI state races,
URL validation, confirmation identity, teardown, and error persistence are
verified directly rather than by string inspection alone.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

NODE_BIN: str | None = shutil.which("node")
HTML_PATH: Path = Path(__file__).resolve().parents[1] / "apps" / "connections.html"

JS_TEST_HARNESS: str = r"""
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const htmlPath = process.argv[1];
const html = fs.readFileSync(htmlPath, "utf8");
const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
assert.ok(scriptMatch, "expected inline <script> in connections.html");
const appScript = scriptMatch[1];

class FakeNode {
  constructor(tag, id = null) {
    this.tagName = tag.toUpperCase();
    this.id = id || "";
    this.className = "";
    this.attrs = new Map();
    this.styleMap = new Map();
    this.dataset = {};
    this.children = [];
    this.listeners = new Map();
    this.focused = false;
    this._text = null;
    this.style = {
      setProperty: (k, v) => this.styleMap.set(k, v),
      getPropertyValue: (k) => this.styleMap.get(k) || "",
      get width() { return this._width || ""; },
      set width(v) { this._width = v; },
    };
  }
  get textContent() {
    if (this.children.length === 0) return this._text || "";
    return this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
  }
  set textContent(v) {
    this.children = [];
    this._text = String(v);
  }
  setAttribute(k, v) {
    this.attrs.set(k, String(v));
  }
  getAttribute(k) {
    return this.attrs.has(k) ? this.attrs.get(k) : null;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  click() {
    if (this.attrs.has("disabled")) return;
    for (const fn of this.listeners.get("click") || []) fn({ target: this });
  }
  focus() {
    this.focused = true;
    if (this._doc) this._doc.activeElement = this;
  }
  append(...items) {
    for (const item of items) {
      if (item instanceof FakeNode) item._doc = this._doc;
      this.children.push(item);
    }
  }
  replaceChildren(...items) {
    this.children = [];
    this._text = null;
    this.append(...items);
  }
  getBoundingClientRect() {
    return { width: 420, height: 280 };
  }
  findAll(predicate, out = []) {
    for (const child of this.children) {
      if (child instanceof FakeNode) {
        if (predicate(child)) out.push(child);
        child.findAll(predicate, out);
      }
    }
    return out;
  }
  querySelectorAll(selector) {
    if (selector === "button[data-focus-key]") {
      return this.findAll((n) => n.tagName === "BUTTON" && n.attrs.has("data-focus-key"));
    }
    return [];
  }
}

function createHarness() {
  let now = 1_700_000_000_000;
  let nextTimerId = 1;
  const timers = new Map();
  const sent = [];
  const messageListeners = [];
  const resizeObservers = [];

  const elements = new Map();
  const doc = {
    activeElement: null,
    documentElement: new FakeNode("html"),
    createElement(tag) {
      const node = new FakeNode(tag);
      node._doc = doc;
      return node;
    },
    createTextNode(text) {
      return String(text);
    },
    getElementById(id) {
      return elements.get(id) || null;
    },
  };
  for (const [id, tag] of [
    ["summary", "div"],
    ["meter", "span"],
    ["refresh", "button"],
    ["notice", "div"],
    ["attention", "div"],
    ["list", "ul"],
  ]) {
    const node = doc.createElement(tag);
    node.id = id;
    elements.set(id, node);
  }

  const fakeParent = {
    postMessage(msg) {
      sent.push(msg);
    },
  };
  const fakeWindow = {
    parent: fakeParent,
    addEventListener(type, fn) {
      if (type === "message") messageListeners.push(fn);
    },
  };

  class FakeResizeObserver {
    constructor(cb) {
      this.cb = cb;
      this.disconnected = false;
      resizeObservers.push(this);
    }
    observe() {
      // Simulate real ResizeObserver firing immediately upon observe (before init).
      this.cb();
    }
    disconnect() {
      this.disconnected = true;
    }
  }

  class FakeDate extends Date {
    constructor(...args) {
      if (args.length === 0) super(now);
      else super(...args);
    }
    static now() {
      return now;
    }
  }

  const sandbox = {
    window: fakeWindow,
    document: doc,
    Node: FakeNode,
    URL,
    Date: FakeDate,
    ResizeObserver: FakeResizeObserver,
    setTimeout(fn, ms) {
      const id = nextTimerId++;
      timers.set(id, { id, fn, at: now + (ms || 0) });
      return id;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    console,
  };

  vm.runInNewContext(appScript, sandbox);

  async function flushMicrotasks() {
    for (let i = 0; i < 8; i++) await Promise.resolve();
  }

  async function advanceTime(ms) {
    const target = now + ms;
    while (true) {
      let earliest = null;
      for (const t of timers.values()) {
        if (t.at <= target && (!earliest || t.at < earliest.at)) earliest = t;
      }
      if (!earliest) break;
      now = earliest.at;
      timers.delete(earliest.id);
      earliest.fn();
      await flushMicrotasks();
    }
    now = target;
  }

  async function deliver(msg) {
    for (const fn of messageListeners) fn({ source: fakeParent, data: msg });
    await flushMicrotasks();
  }

  function findRpc(method, fromIndex = 0) {
    for (let i = fromIndex; i < sent.length; i++) {
      if (sent[i].method === method) return sent[i];
    }
    return null;
  }

  function buttons() {
    return elements.get("list").findAll((n) => n.tagName === "BUTTON");
  }

  function buttonByText(text) {
    return buttons().find((b) => b.textContent === text) || null;
  }

  async function boot(hostCapabilities = {}, initialConnections = null) {
    const initReq = findRpc("ui/initialize");
    assert.ok(initReq, "must send ui/initialize");
    assert.equal(
      sent.some((m) => m.method === "ui/notifications/size-changed"),
      false,
      "size-changed must not fire before ui/notifications/initialized"
    );
    await deliver({
      jsonrpc: "2.0",
      id: initReq.id,
      result: { hostCapabilities, hostContext: { theme: "dark" } },
    });
    assert.equal(doc.documentElement.dataset.theme, "dark");
    assert.ok(sent.some((m) => m.method === "ui/notifications/initialized"));
    assert.ok(sent.some((m) => m.method === "ui/notifications/size-changed"));
    if (initialConnections !== null) {
      await deliver({
        jsonrpc: "2.0",
        method: "ui/notifications/tool-result",
        params: { structuredContent: { status: "success", connections: initialConnections } },
      });
    }
  }

  return {
    doc,
    elements,
    sent,
    timers,
    resizeObservers,
    deliver,
    advanceTime,
    flushMicrotasks,
    findRpc,
    buttons,
    buttonByText,
    boot,
  };
}

function conn(overrides = {}) {
  return {
    server_path: "/demo",
    server_name: "Demo",
    provider: "github",
    status: "connected",
    scopes: [],
    expires_at: null,
    last_refreshed_at: null,
    connect_url: "https://gw.example.com/oauth2/egress/connect?server=%2Fdemo",
    ...overrides,
  };
}

async function runTests() {
  // 1. Confirmation is bound to (provider, server_path): provider swap invalidates confirmation.
  {
    const h = createHarness();
    await h.boot({}, [conn({ provider: "github", server_path: "/demo", status: "connected" })]);
    h.buttonByText("Disconnect").click();
    assert.ok(h.buttonByText("Cancel"), "confirmation should appear");

    await h.deliver({
      jsonrpc: "2.0",
      method: "ui/notifications/tool-result",
      params: {
        structuredContent: {
          status: "success",
          connections: [conn({ provider: "slack", server_path: "/demo", status: "connected" })],
        },
      },
    });
    assert.equal(h.buttonByText("Cancel"), null, "provider change must clear confirmation");
    assert.equal(
      h.sent.filter((m) => m.method === "tools/call" && m.params.name === "disconnect_connection").length,
      0
    );
  }

  // 2. Disconnect error banner persists across follow-up refresh; failed refresh never leaves stuck spinner.
  {
    const h = createHarness();
    await h.boot({}, [conn({ status: "connected" })]);
    h.buttonByText("Disconnect").click();
    const sentBefore = h.sent.length;
    h.buttonByText("Disconnect").click();
    await h.flushMicrotasks();

    const discReq = h.findRpc("tools/call", sentBefore);
    assert.equal(discReq.params.name, "disconnect_connection");
    await h.deliver({
      jsonrpc: "2.0",
      id: discReq.id,
      result: { structuredContent: { status: "failed", error: "Registry API error: 500" } },
    });

    const refReq = h.findRpc("tools/call", sentBefore + 1);
    assert.equal(refReq.params.name, "manage_connections");
    await h.deliver({
      jsonrpc: "2.0",
      id: refReq.id,
      result: { structuredContent: { status: "success", connections: [conn({ status: "connected" })] } },
    });

    assert.match(h.elements.get("notice").textContent, /Disconnect failed: Registry API error: 500/);
    assert.ok(h.buttonByText("Disconnect"), "row must not remain a spinner");
  }

  // 3. Successful disconnect followed by failed refresh clears busy spinner and updates context factually.
  {
    const h = createHarness();
    await h.boot({}, [conn({ status: "connected" })]);
    h.buttonByText("Disconnect").click();
    const sentBefore = h.sent.length;
    h.buttonByText("Disconnect").click();
    await h.flushMicrotasks();

    const discReq = h.findRpc("tools/call", sentBefore);
    await h.deliver({
      jsonrpc: "2.0",
      id: discReq.id,
      result: { structuredContent: { status: "revoked", provider: "github", server_path: "/demo" } },
    });
    assert.ok(h.buttonByText("Disconnect"), "busy spinner must clear even before refresh completes");

    const refReq = h.findRpc("tools/call", sentBefore + 1);
    await h.deliver({
      jsonrpc: "2.0",
      id: refReq.id,
      error: { message: "network down" },
    });
    assert.match(h.elements.get("notice").textContent, /Could not refresh connections: network down/);
    const ctxMsg = h.findRpc("ui/update-model-context", sentBefore);
    assert.ok(ctxMsg, "model context should still be updated on confirmed revoke");
    assert.match(ctxMsg.params.content[0].text, /\/demo \(github\): disconnected/);
  }

  // 4. Unsafe URL is rejected BEFORE pending: never displayed as fallback, never starts polling.
  for (const badUrl of [
    "http://evil.example.com/phish",
    "javascript:alert(1)",
    "https://user:pass@gw.example.com/oauth2/egress/connect?server=%2Fdemo", // pragma: allowlist secret
  ]) {
    const h = createHarness();
    await h.boot({}, [conn({ status: "not_connected", connect_url: badUrl })]);
    const sentBefore = h.sent.length;
    h.buttonByText("Connect").click();
    await h.flushMicrotasks();

    assert.equal(h.findRpc("ui/open-link", sentBefore), null, "must not call ui/open-link for " + badUrl);
    assert.equal(h.elements.get("list").textContent.includes(badUrl), false, "must not display unsafe fallback");
    assert.match(h.elements.get("notice").textContent, /Blocked a sign-in link/);
    assert.equal(h.timers.size, 0, "must not start polling after unsafe URL rejection");
  }

  // 5. Loopback HTTP is allowed and falls back to copy-paste when host lacks openLinks capability;
  //    explicit host denial cancels pending without offering a fallback URL.
  {
    const localUrl = "http://localhost:7860/oauth2/egress/connect?server=%2Fdemo";
    const h = createHarness();
    await h.boot({ openLinks: false }, [conn({ status: "not_connected", connect_url: localUrl })]);
    h.buttonByText("Connect").click();
    await h.flushMicrotasks();
    assert.ok(h.elements.get("list").textContent.includes(localUrl), "valid loopback fallback should appear");

    const h2 = createHarness();
    await h2.boot({}, [conn({ status: "not_connected", connect_url: localUrl })]);
    const sentBefore = h2.sent.length;
    h2.buttonByText("Connect").click();
    await h2.flushMicrotasks();
    const openReq = h2.findRpc("ui/open-link", sentBefore);
    await h2.deliver({
      jsonrpc: "2.0",
      id: openReq.id,
      result: { isError: true, content: [{ type: "text", text: "User denied link" }] },
    });
    assert.equal(h2.elements.get("list").textContent.includes(localUrl), false, "explicit denial must not show fallback");
    assert.match(h2.elements.get("notice").textContent, /did not open the sign-in link/);
    assert.equal(h2.timers.size, 0, "explicit denial must stop polling");
  }

  // 6. Cancel during in-flight ui/open-link does not crash; Cancel + retry + simultaneous connects share ONE poll timer.
  {
    const h = createHarness();
    const a = conn({ server_path: "/a", server_name: "A", provider: "github", status: "not_connected" });
    const b = conn({ server_path: "/b", server_name: "B", provider: "slack", status: "not_connected" });
    await h.boot({}, [a, b]);

    // Click Connect on A, immediately Cancel before ui/open-link resolves, then reject the old open-link.
    let sentBefore = h.sent.length;
    h.buttons().filter((x) => x.textContent === "Connect")[0].click();
    await h.flushMicrotasks();
    const firstOpen = h.findRpc("ui/open-link", sentBefore);
    h.buttonByText("Cancel").click();
    await h.deliver({ jsonrpc: "2.0", id: firstOpen.id, error: { message: "failed" } });
    assert.equal(h.timers.size, 0, "cancel must clear poll timer");

    // Connect both A and B simultaneously -> still only ONE active poll timer.
    h.buttons().filter((x) => x.textContent === "Connect")[0].click();
    h.buttons().filter((x) => x.textContent === "Connect")[0].click();
    await h.flushMicrotasks();
    assert.equal(h.timers.size, 3, "only 2 inflight open-link timers + 1 shared poll timer");

    // Advance 3s: only ONE manage_connections poll RPC fires for both pending rows.
    sentBefore = h.sent.length;
    await h.advanceTime(3000);
    const polls = h.sent.slice(sentBefore).filter((m) => m.method === "tools/call" && m.params.name === "manage_connections");
    assert.equal(polls.length, 1, "shared polling scheduler must issue exactly one refresh");

    // Settle both in one poll -> single consolidated model context update, both rows flashed.
    await h.deliver({
      jsonrpc: "2.0",
      id: polls[0].id,
      result: {
        structuredContent: {
          status: "success",
          connections: [{ ...a, status: "connected" }, { ...b, status: "connected" }],
        },
      },
    });
    const ctxUpdates = h.sent.slice(sentBefore).filter((m) => m.method === "ui/update-model-context");
    assert.equal(ctxUpdates.length, 1, "must send one consolidated context update");
    assert.match(ctxUpdates[0].params.content[0].text, /\/a \(github\): connected; \/b \(slack\): connected/);
  }

  // 7. Out-of-order refresh response does not overwrite newer tool-result state.
  {
    const h = createHarness();
    await h.boot({}, [conn({ status: "not_connected" })]);
    const sentBefore = h.sent.length;
    h.elements.get("refresh").click();
    await h.flushMicrotasks();
    const slowRefresh = h.findRpc("tools/call", sentBefore);

    // Newer tool-result arrives first showing connected.
    await h.deliver({
      jsonrpc: "2.0",
      method: "ui/notifications/tool-result",
      params: { structuredContent: { status: "success", connections: [conn({ status: "connected" })] } },
    });
    assert.equal(h.elements.get("summary").textContent, "1 of 1 connected");

    // Stale refresh resolves afterwards with not_connected -> must be discarded.
    await h.deliver({
      jsonrpc: "2.0",
      id: slowRefresh.id,
      result: { structuredContent: { status: "success", connections: [conn({ status: "not_connected" })] } },
    });
    assert.equal(h.elements.get("summary").textContent, "1 of 1 connected");
  }

  // 8. Disconnect missing structuredContent is rejected; disconnect timeout warns & refreshes.
  {
    const h = createHarness();
    await h.boot({}, [conn({ status: "connected" })]);
    h.buttonByText("Disconnect").click();
    let sentBefore = h.sent.length;
    h.buttonByText("Disconnect").click();
    await h.flushMicrotasks();
    const discReq = h.findRpc("tools/call", sentBefore);
    await h.deliver({
      jsonrpc: "2.0",
      id: discReq.id,
      result: { content: [{ type: "text", text: "not json" }] },
    });
    assert.match(h.elements.get("notice").textContent, /Disconnect failed/);
    assert.equal(h.findRpc("ui/update-model-context", sentBefore), null);

    // Complete follow-up refresh then test disconnect timeout.
    const refReq = h.findRpc("tools/call", sentBefore + 1);
    await h.deliver({
      jsonrpc: "2.0",
      id: refReq.id,
      result: { structuredContent: { status: "success", connections: [conn({ status: "connected" })] } },
    });

    h.buttonByText("Disconnect").click();
    sentBefore = h.sent.length;
    h.buttonByText("Disconnect").click();
    await h.flushMicrotasks();
    await h.advanceTime(65000);
    assert.match(h.elements.get("notice").textContent, /Disconnect timed out/);
    assert.ok(h.findRpc("tools/call", sentBefore + 1), "timeout must trigger refresh");
  }

  // 9. ui/resource-teardown replies {}, stops polling timers, and disconnects ResizeObserver.
  {
    const h = createHarness();
    await h.boot({}, [conn({ status: "not_connected" })]);
    h.buttonByText("Connect").click();
    await h.flushMicrotasks();
    assert.ok(h.timers.size > 0);

    await h.deliver({ jsonrpc: "2.0", id: 999, method: "ui/resource-teardown", params: {} });
    assert.ok(h.sent.some((m) => m.id === 999 && m.result && Object.keys(m.result).length === 0));
    assert.equal(h.timers.size, 0, "teardown must clear all timers");
    assert.equal(h.resizeObservers[0].disconnected, true, "teardown must disconnect ResizeObserver");
  }

  // 10. ui/notifications/tool-cancelled stops initial loading spinner and discards late boot refresh.
  {
    const h = createHarness();
    await h.boot({}, null);
    const sentBefore = h.sent.length;
    await h.advanceTime(150);
    const bootRefresh = h.findRpc("tools/call", sentBefore);
    assert.ok(bootRefresh, "boot fallback refresh should start after grace period");

    await h.deliver({
      jsonrpc: "2.0",
      method: "ui/notifications/tool-cancelled",
      params: { reason: "User stopped generation" },
    });
    assert.match(h.elements.get("list").textContent, /User stopped generation/);
    assert.equal(h.elements.get("summary").textContent, "Unavailable");

    // Late response from the pre-cancellation boot refresh must be discarded.
    await h.deliver({
      jsonrpc: "2.0",
      id: bootRefresh.id,
      result: { structuredContent: { status: "success", connections: [conn({ status: "connected" })] } },
    });
    assert.equal(h.elements.get("summary").textContent, "Unavailable");
  }

  // 11. Stale pre-delete refresh is NOT reused after disconnect; post-delete fresh refresh wins.
  {
    const h = createHarness();
    await h.boot({}, [conn({ status: "connected" })]);
    const sentBefore = h.sent.length;
    h.elements.get("refresh").click();
    await h.flushMicrotasks();
    const staleRefresh = h.findRpc("tools/call", sentBefore);
    assert.equal(staleRefresh.params.name, "manage_connections");

    h.buttonByText("Disconnect").click();
    const afterConfirm = h.sent.length;
    h.buttonByText("Disconnect").click();
    await h.flushMicrotasks();
    const discReq = h.findRpc("tools/call", afterConfirm);
    assert.equal(discReq.params.name, "disconnect_connection");

    await h.deliver({
      jsonrpc: "2.0",
      id: discReq.id,
      result: { structuredContent: { status: "revoked", provider: "github", server_path: "/demo" } },
    });
    const postDeleteRefresh = h.sent
      .slice(afterConfirm)
      .find((m) => m.method === "tools/call" && m.params.name === "manage_connections");
    assert.ok(postDeleteRefresh, "disconnect must issue a fresh post-delete manage_connections call");
    assert.notEqual(postDeleteRefresh.id, staleRefresh.id);

    // Pre-delete stale refresh resolves first showing connected -> must be discarded.
    await h.deliver({
      jsonrpc: "2.0",
      id: staleRefresh.id,
      result: { structuredContent: { status: "success", connections: [conn({ status: "connected" })] } },
    });
    // Fresh post-delete refresh resolves showing not_connected -> applied and reported.
    await h.deliver({
      jsonrpc: "2.0",
      id: postDeleteRefresh.id,
      result: { structuredContent: { status: "success", connections: [conn({ status: "not_connected" })] } },
    });
    assert.equal(h.elements.get("summary").textContent, "0 of 1 connected");
    const ctxMsg = h.findRpc("ui/update-model-context", afterConfirm);
    assert.ok(ctxMsg);
    assert.match(ctxMsg.params.content[0].text, /\/demo \(github\): not_connected/);
  }

  // 12. Invalid initial tool-result (bad JSON or missing status="success") shows error instead of hanging.
  {
    const h = createHarness();
    await h.boot({}, null);
    await h.deliver({
      jsonrpc: "2.0",
      method: "ui/notifications/tool-result",
      params: { content: [{ type: "text", text: "not valid json" }] },
    });
    assert.equal(h.elements.get("summary").textContent, "Unavailable");
    assert.match(h.elements.get("list").textContent, /unexpected response/);

    const h2 = createHarness();
    await h2.boot({}, null);
    await h2.deliver({
      jsonrpc: "2.0",
      method: "ui/notifications/tool-result",
      params: { structuredContent: { connections: [conn()] } },
    });
    assert.equal(h2.elements.get("summary").textContent, "Unavailable");
    assert.match(h2.elements.get("list").textContent, /unexpected response/);

    const h3 = createHarness();
    await h3.boot({}, null);
    await h3.deliver({
      jsonrpc: "2.0",
      method: "ui/notifications/tool-result",
      params: { structuredContent: { status: "success", connections: [null] } },
    });
    assert.equal(h3.elements.get("summary").textContent, "Unavailable");
    assert.match(h3.elements.get("list").textContent, /unexpected response/);
  }

  // 13. Policy errors (including "Unsupported destination domain") stop pending without fallback;
  //     -32601 unsupported method shows validated fallback.
  {
    const url = "https://gw.example.com/oauth2/egress/connect?server=%2Fdemo";
    for (const policyMsg of [
      "Opening links is not allowed by policy",
      "Unsupported destination domain: blocked by policy",
    ]) {
      const h = createHarness();
      await h.boot({}, [conn({ status: "not_connected", connect_url: url })]);
      const sentBefore = h.sent.length;
      h.buttonByText("Connect").click();
      await h.flushMicrotasks();
      const openReq = h.findRpc("ui/open-link", sentBefore);
      await h.deliver({
        jsonrpc: "2.0",
        id: openReq.id,
        error: { code: -32000, message: policyMsg },
      });
      assert.equal(h.elements.get("list").textContent.includes(url), false, "policy error must not display fallback: " + policyMsg);
      assert.match(h.elements.get("notice").textContent, /did not open the sign-in link/);
      assert.equal(h.timers.size, 0, "policy error must stop polling");
    }

    // Unsupported method (-32601) DOES offer copy-paste fallback for validated URL.
    const h = createHarness();
    await h.boot({}, [conn({ status: "not_connected", connect_url: url })]);
    const sentBefore = h.sent.length;
    h.buttonByText("Connect").click();
    await h.flushMicrotasks();
    const openReq = h.findRpc("ui/open-link", sentBefore);
    await h.deliver({
      jsonrpc: "2.0",
      id: openReq.id,
      error: { code: -32601, message: "Method not found" },
    });
    assert.ok(h.elements.get("list").textContent.includes(url), "unsupported method should offer fallback");
  }

  // 14. Earlier manual refresh resolving after a disconnect failure does not clear the disconnect error.
  {
    const h = createHarness();
    await h.boot({}, [conn({ status: "connected" })]);
    let sentBefore = h.sent.length;
    h.elements.get("refresh").click();
    await h.flushMicrotasks();
    const earlierRefresh = h.findRpc("tools/call", sentBefore);

    h.buttonByText("Disconnect").click();
    const afterConfirm = h.sent.length;
    h.buttonByText("Disconnect").click();
    await h.flushMicrotasks();
    const discReq = h.findRpc("tools/call", afterConfirm);
    await h.deliver({
      jsonrpc: "2.0",
      id: discReq.id,
      result: { structuredContent: { status: "failed", error: "Registry API error: 500" } },
    });

    // Resolve earlier manual refresh -> must be discarded and must not clear disconnect notice.
    await h.deliver({
      jsonrpc: "2.0",
      id: earlierRefresh.id,
      result: { structuredContent: { status: "success", connections: [conn({ status: "connected" })] } },
    });
    assert.match(h.elements.get("notice").textContent, /Disconnect failed: Registry API error: 500/);
  }

  // 15. Disconnect refresh that also settles a pending connection publishes only one model context update.
  {
    const h = createHarness();
    const a = conn({ server_path: "/a", server_name: "A", provider: "github", status: "connected" });
    const b = conn({ server_path: "/b", server_name: "B", provider: "slack", status: "not_connected" });
    await h.boot({}, [a, b]);

    h.buttonByText("Connect").click();
    await h.flushMicrotasks();
    h.buttonByText("Disconnect").click();
    const afterConfirm = h.sent.length;
    h.buttonByText("Disconnect").click();
    await h.flushMicrotasks();
    const discReq = h.findRpc("tools/call", afterConfirm);
    await h.deliver({
      jsonrpc: "2.0",
      id: discReq.id,
      result: { structuredContent: { status: "revoked", provider: "github", server_path: "/a" } },
    });
    const postRefresh = h.sent
      .slice(afterConfirm)
      .find((m) => m.method === "tools/call" && m.params.name === "manage_connections");
    await h.deliver({
      jsonrpc: "2.0",
      id: postRefresh.id,
      result: {
        structuredContent: {
          status: "success",
          connections: [{ ...a, status: "not_connected" }, { ...b, status: "connected" }],
        },
      },
    });
    const ctxUpdates = h.sent.slice(afterConfirm).filter((m) => m.method === "ui/update-model-context");
    assert.equal(ctxUpdates.length, 1, "must publish exactly one model-context update");
    assert.match(ctxUpdates[0].params.content[0].text, /\/a \(github\): not_connected; \/b \(slack\): connected/);
  }

  console.log("ALL_UI_TESTS_PASSED");
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


@pytest.mark.skipif(NODE_BIN is None, reason="node binary not available")
def test_connections_app_ui_behaviors():
    """Execute the Connections App inline script against simulated host/DOM scenarios."""
    assert NODE_BIN is not None
    result = subprocess.run(  # nosec B603 - fixed local node binary and test-authored script
        [NODE_BIN, "-e", JS_TEST_HARNESS, "--", str(HTML_PATH)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ALL_UI_TESTS_PASSED" in result.stdout
