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
    assert.deepEqual([response.status, await response.text(), response.headers.get("Vary")], [status, body, "Accept"]);
  }
});
