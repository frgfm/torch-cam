// Serves the Markdown copy of a page to clients that prefer it over HTML.

export function prefersMarkdown(accept) {
  const quality = new Map();
  for (const range of (accept ?? "").toLowerCase().split(",")) {
    const [type, ...parameters] = range.split(";").map((part) => part.trim());
    const weight = parameters.find((parameter) => /^q\s*=/.test(parameter));
    quality.set(type, weight === undefined ? 1 : Number(weight.split("=")[1]));
  }
  const markdown = quality.get("text/markdown") ?? 0;
  const html = quality.get("text/html") ?? quality.get("text/*") ?? quality.get("*/*") ?? 0;
  return markdown > 0 && markdown >= html;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    let asset;
    let markdown = false;
    if (url.pathname.endsWith("/") && prefersMarkdown(request.headers.get("Accept"))) {
      asset = await env.ASSETS.fetch(new Request(new URL("index.md", url), request));
      markdown = asset.ok || asset.status === 304;
    }
    // Pages without a Markdown copy fall back to HTML.
    if (!markdown) asset = await env.ASSETS.fetch(request);

    const response = new Response(asset.body, asset);
    response.headers.append("Vary", "Accept");
    if (markdown) response.headers.set("Content-Type", "text/markdown; charset=utf-8");
    return response;
  },
};
