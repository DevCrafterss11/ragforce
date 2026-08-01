import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);
  return worker.fetch(new Request("http://localhost/", { headers: { accept: "text/html" } }), {
    ASSETS: { fetch: async () => new Response("Not found", { status: 404 }) },
  }, { waitUntil() {}, passThroughOnException() {} });
}

test("server-renders the RAGForge application shell", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);
  const html = await response.text();
  assert.match(html, /RAGForge/);
  assert.match(html, /保险智能问答工作台/);
  assert.match(html, /智能问答/);
  assert.match(html, /文档导入/);
  assert.doesNotMatch(html, /Your site is taking shape/);
});

test("knowledge-library rows constrain long titles and source URLs", async () => {
  const [page, css] = await Promise.all([
    readFile(new URL("../app/page.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/globals.css", import.meta.url), "utf8"),
  ]);

  assert.match(page, /className="document-copy"/);
  assert.match(page, /<b title=\{document\.title\}>/);
  assert.match(page, /<small title=\{document\.source_uri\}>/);
  assert.match(css, /grid-template-columns:minmax\(0,1fr\) 75px 80px 90px 155px 190px/);
  assert.match(css, /\.document-copy \{[^}]*min-width:0;[^}]*overflow:hidden;/);
  assert.match(css, /\.document-copy b,\.document-copy small \{[^}]*text-overflow:ellipsis;[^}]*white-space:nowrap;/);
});
