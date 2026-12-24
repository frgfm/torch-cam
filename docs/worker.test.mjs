import assert from "node:assert/strict";
import test from "node:test";

import worker, { prefersMarkdown } from "./worker.mjs";

test("Markdown is served only when preferred", () => {
  for (const accept of ["text/markdown", "text/markdown, text/html, */*", "text/html;q=0.5, text/markdown;q=0.9"]) {
    assert.equal(prefersMarkdown(accept), true, accept);
  }
  for (const accept of [null, "*/*", "text/html,application/xhtml+xml,*/*;q=0.8", "text/html, text/markdown;q=0.5", "text/markdown;q=0"]) {
    assert.equal(prefersMarkdown(accept), false, String(accept));
  }
});

test("pages without a Markdown copy fall back to HTML", async () => {
  const files = { "/a/": "html a", "/a/index.md": "markdown a", "/b/": "html b" };
  const env = {
    ASSETS: {
      fetch: async (request) => {
        const body = files[new URL(request.url).pathname];
        return new Response(body ?? "missing", { status: body ? 200 : 404 });
      },
    },
  };
  for (const [path, status, body] of [["/a/", 200, "markdown a"], ["/b/", 200, "html b"], ["/c/", 404, "missing"]]) {
    const request = new Request(`https://docs.test${path}`, { headers: { Accept: "text/markdown" } });
    const response = await worker.fetch(request, env);
    assert.equal(response.headers.get("Content-Type") === "text/markdown; charset=utf-8", body === "markdown a");
    assert.deepEqual([response.status, response.headers.get("Vary")], [status, "Accept"]);
    const text = await response.text();
    assert.ok(text.endsWith(body), text);
    assert.equal(text.includes('endpoint: "https://docs.test/torch-cam/.well-known/search?q={query}"'), body === "markdown a");
  }
});

test("search ranks sections and rejects bad requests", async () => {
  const docs = [
    { location: "a/", title: "Hooks", text: "<p>Remove the hooks &lt;after&gt; use.</p>" },
    { location: "a/#layer", title: "Choosing the <code>target_layer</code>", text: "<p>Pick a late layer.</p>" },
  ];
  const ask = (query, { method = "GET", status = 200 } = {}) =>
    worker.fetch(new Request(`https://docs.test/torch-cam/.well-known/search${query}`, { method }), {
      ASSETS: { fetch: async () => new Response(JSON.stringify({ docs }), { status }) },
    });

  // Runs first: a successful load keeps the index in memory.
  assert.equal((await ask("?q=layer", { status: 404 })).status, 503);

  const found = await ask("?q=which+layer%3F");
  assert.equal(found.headers.get("Content-Type"), "text/markdown; charset=utf-8");
  const text = await found.text();
  assert.match(text, /^# Search results for: which layer\?\n\n## \[Choosing the target\\_layer\]\(https:\/\/docs\.test\/torch-cam\/a\/#layer\)/);
  assert.doesNotMatch(text, /Hooks/);

  assert.match(await (await ask("?q=hooks")).text(), /hooks \\<after\\> use/);
  assert.match(await (await ask("?q=zzzz")).text(), /No matching pages/);
  assert.match(await (await ask("?q=%5Bx%5D(http%3A%2F%2Fevil)")).text(), /^# Search results for: \\\[x\\\]/);
  for (const query of ["", "?q=", `?q=${"a".repeat(201)}`]) assert.equal((await ask(query)).status, 400);
  assert.equal((await ask("?q=hooks", { method: "POST" })).status, 405);
});
