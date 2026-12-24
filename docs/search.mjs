// Answers GET /torch-cam/.well-known/search?q=… from the index that MkDocs builds for the search box.

export const BASE = "/torch-cam/";

const STOP_WORDS = new Set(
  "a an and are can do does for how i in is it my of on or that the this to use what when where which why with".split(" "),
);
const ENTITIES = { "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&amp;": "&" };

let cachedSections; // Reused while this Worker instance lives; a new deployment starts a new one.

function words(text) {
  return text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
}

function escapeMarkdown(text) {
  return text.replace(/[\\`*_[\]<>&]/g, "\\$&");
}

function plainText(html) {
  return html
    .replace(/<[^>]+>/g, "")
    .replace(/&(lt|gt|quot|#39|amp);/g, (entity) => ENTITIES[entity])
    .replace(/\s+/g, " ")
    .trim();
}

export function parseIndex({ docs }) {
  return docs.map(({ location, title: titleHtml, text }) => {
    const title = plainText(titleHtml);
    const plain = plainText(text);
    return { location, title, plain, titleLower: title.toLowerCase(), plainLower: plain.toLowerCase() };
  });
}

export function rank(sections, query) {
  const all = [...new Set(words(query))];
  const useful = all.filter((term) => !STOP_WORDS.has(term));
  // Eight words keep the longest queries within the free plan's CPU limit.
  const terms = (useful.length ? useful : all).slice(0, 8);
  const averageSize = sections.reduce((sum, { plain }) => sum + plain.length, 0) / sections.length || 1;
  const scores = new Map();
  for (const term of terms) {
    const wordStart = new RegExp(`(?<![\\p{L}\\p{N}])${term}`, "gu");
    const matches = [];
    for (const section of sections) {
      const inBody = section.plainLower.match(wordStart)?.length ?? 0;
      const inTitle = section.titleLower.search(wordStart) >= 0;
      if (inBody || inTitle) matches.push([section, inBody, inTitle]);
    }
    // BM25: rare words count more, and long sections don't win just by being long.
    const rarity = Math.log(1 + sections.length / (matches.length || 1));
    for (const [section, inBody, inTitle] of matches) {
      const body = (inBody * 2.2) / (inBody + 0.3 + (0.9 * section.plain.length) / averageSize);
      const entry = scores.get(section) ?? { section, score: 0, term, rarity: 0 };
      entry.score += rarity * (body + (inTitle ? 3 : 0));
      if (inBody && rarity > entry.rarity) Object.assign(entry, { term, rarity });
      scores.set(section, entry);
    }
  }
  return [...scores.values()].sort((a, b) => b.score - a.score).slice(0, 10);
}

function excerpt({ plain }, term) {
  const start = Math.max(0, plain.toLowerCase().indexOf(term) - 80);
  const end = start + 300;
  return `${start ? "…" : ""}${plain.slice(start, end).trim()}${end < plain.length ? "…" : ""}`;
}

export async function search(request, url, assets) {
  const respond = (body, status = 200, headers = {}) =>
    new Response(request.method === "HEAD" ? null : body, {
      status,
      headers: { "Content-Type": "text/markdown; charset=utf-8", ...headers },
    });

  if (request.method !== "GET" && request.method !== "HEAD") {
    return respond("Use GET with the `q` query parameter.\n", 405, { Allow: "GET, HEAD" });
  }
  const query = (url.searchParams.get("q") ?? "").trim().replace(/\s+/g, " ");
  if (!query || query.length > 200) {
    return respond("Supply a `q` query parameter between 1 and 200 characters.\n", 400);
  }

  if (!cachedSections) {
    const index = await assets.fetch(new URL(`${BASE}search/search_index.json`, url));
    if (!index.ok) return respond("Search is temporarily unavailable.\n", 503, { "Retry-After": "60" });
    cachedSections = parseIndex(await index.json());
  }
  const results = rank(cachedSections, query).map(({ section, term }) => {
    const link = `## [${escapeMarkdown(section.title)}](${url.origin}${BASE}${section.location})`;
    return section.plain ? `${link}\n\n> ${escapeMarkdown(excerpt(section, term))}` : link;
  });
  return respond(`# Search results for: ${escapeMarkdown(query)}\n\n${results.join("\n\n") || "No matching pages."}\n`);
}
