"use client";

import { ChangeEvent, DragEvent, FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";

type View = "chat" | "library" | "upload" | "metrics";
type Connection = "checking" | "online" | "offline";

type Anchor = {
  evidence_id: string;
  document_id: string;
  document_title: string;
  version_no: number;
  page?: number | null;
  heading?: string;
  source_type?: string;
  start_time?: string | null;
  end_time?: string | null;
  table_html?: string[];
};

type Evidence = {
  anchor: Anchor;
  text: string;
  bm25_score: number;
  vector_score: number;
  fused_score: number;
  rerank_score: number;
  verified: boolean;
};

type AskResponse = {
  answer: string;
  evidence: Evidence[];
  grounded: boolean;
  model: string;
  latency_ms: number;
  verification_status: "verified" | "partial" | "not_assessed" | "failed";
  covered_aspects: string[];
  missing_aspects: string[];
};

type DocumentItem = {
  id: string;
  title: string;
  source_uri: string;
  created_at: string;
  active_version_no?: number;
  chunk_count?: number;
  format?: string;
};

type Stats = {
  document_count: number;
  version_count: number;
  active_chunk_count: number;
  evaluation_count: number;
  latest_evaluation: null | {
    dataset_name: string;
    config?: { top_k?: number; candidate_k?: number; strategy?: string; rerank?: boolean };
    metrics: Record<string, number>;
    latency_ms: number;
    created_at: string;
  };
};

type Capabilities = {
  ocr_available: boolean;
  deepdoc_available: boolean;
  media_available: boolean;
  llm_configured: boolean;
  llm_model?: string | null;
  supported_formats: string[];
};

type EvaluationRun = NonNullable<Stats["latest_evaluation"]> & { id: string };

type UploadRow = {
  id: string;
  file: File;
  status: "queued" | "uploading" | "processing" | "done" | "error";
  message?: string;
  chunkCount?: number;
};

const DEFAULT_API = process.env.NEXT_PUBLIC_RAGFORGE_API || "http://127.0.0.1:8090";
const accepted = ".pdf,.docx,.pptx,.xlsx,.xlsm,.xls,.txt,.md,.html,.csv,.json,.srt,.vtt,.mp4,.mov,.mkv,.avi,.webm,.mp3,.m4a,.wav,.flac";

const nav: Array<{ id: View; label: string; icon: string; hint: string }> = [
  { id: "chat", label: "智能问答", icon: "✦", hint: "引用式回答" },
  { id: "library", label: "知识库", icon: "▤", hint: "文档与版本" },
  { id: "upload", label: "文档导入", icon: "↑", hint: "文件与视频" },
  { id: "metrics", label: "评测指标", icon: "⌁", hint: "真实运行数据" },
];

function cleanApi(value: string) {
  return value.trim().replace(/\/$/, "");
}

function sizeLabel(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function dateLabel(raw?: string) {
  if (!raw) return "—";
  const normalized = raw.includes("T") ? raw : `${raw.replace(" ", "T")}Z`;
  const date = new Date(normalized);
  return Number.isNaN(date.getTime()) ? raw : date.toLocaleString("zh-CN", { hour12: false });
}

function sourceLabel(anchor: Anchor) {
  const points = [`${anchor.document_title} v${anchor.version_no}`];
  if (anchor.page) points.push(`第 ${anchor.page} 页`);
  if (anchor.start_time) points.push(anchor.start_time);
  return points.join(" · ");
}

function metricLabel(key: string, value: number) {
  if (key === "latency_count") return String(Math.round(value));
  if (key.includes("latency")) return `${value.toFixed(1)} ms`;
  return value.toFixed(4);
}

function timestampSeconds(value?: string | null) {
  if (!value) return null;
  const parts = value.split(":").map(Number);
  if (parts.some(Number.isNaN)) return null;
  return parts.length === 3 ? parts[0] * 3600 + parts[1] * 60 + parts[2] : parts[0] * 60 + parts[1];
}

function evidenceSourceHref(apiBase: string, anchor: Anchor) {
  const base = `${cleanApi(apiBase)}/documents/${anchor.document_id}/download?inline=true`;
  const seconds = timestampSeconds(anchor.start_time);
  if (seconds !== null) return `${base}#t=${seconds}`;
  if (anchor.page) return `${base}#page=${anchor.page}`;
  return base;
}

export default function Home() {
  const [view, setView] = useState<View>("chat");
  const [apiBase, setApiBase] = useState(DEFAULT_API);
  const [draftApi, setDraftApi] = useState(DEFAULT_API);
  const [showSettings, setShowSettings] = useState(false);
  const [connection, setConnection] = useState<Connection>("checking");
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [evaluations, setEvaluations] = useState<EvaluationRun[]>([]);
  const [loadingData, setLoadingData] = useState(false);
  const [query, setQuery] = useState("");
  const [asking, setAsking] = useState(false);
  const [answer, setAnswer] = useState<AskResponse | null>(null);
  const [chatError, setChatError] = useState("");
  const [answerMode, setAnswerMode] = useState<"fast" | "precise">("fast");
  const [rows, setRows] = useState<UploadRow[]>([]);
  const [dragging, setDragging] = useState(false);
  const [ocr, setOcr] = useState(false);
  const [pdfParser, setPdfParser] = useState("native");
  const [uploading, setUploading] = useState(false);
  const [libraryMessage, setLibraryMessage] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);

  const request = useCallback(async (path: string, options?: RequestInit) => {
    let response: Response;
    try {
      response = await fetch(`${cleanApi(apiBase)}${path}`, options);
    } catch {
      throw new Error(`无法连接 RAGForge API：${cleanApi(apiBase)}`);
    }
    if (!response.ok) {
      let message = `${response.status} ${response.statusText}`;
      try {
        const body = await response.json();
        if (body.detail) message = body.detail;
      } catch {}
      throw new Error(message);
    }
    if (response.status === 204) return null;
    return response.json();
  }, [apiBase]);

  const refresh = useCallback(async () => {
    setLoadingData(true);
    try {
      const [documentData, statsData, evaluationData] = await Promise.all([request("/documents"), request("/stats"), request("/evaluations?limit=10")]);
      setDocuments(documentData);
      setStats(statsData);
      setEvaluations(evaluationData);
      try {
        const capabilityData = await request("/capabilities");
        setCapabilities(capabilityData);
        if (!capabilityData.ocr_available) setOcr(false);
        if (!capabilityData.deepdoc_available) setPdfParser("native");
      } catch {
        setCapabilities(null);
      }
      setConnection("online");
    } catch {
      setConnection("offline");
    } finally {
      setLoadingData(false);
    }
  }, [request]);

  useEffect(() => {
    const saved = window.localStorage.getItem("ragforge-api");
    if (saved) {
      setApiBase(saved);
      setDraftApi(saved);
    }
  }, []);

  useEffect(() => {
    let active = true;
    setConnection("checking");
    fetch(`${cleanApi(apiBase)}/health`)
      .then((response) => {
        if (!response.ok) throw new Error();
        if (active) {
          setConnection("online");
          refresh();
        }
      })
      .catch(() => active && setConnection("offline"));
    return () => { active = false; };
  }, [apiBase, refresh]);

  const saveApi = (event: FormEvent) => {
    event.preventDefault();
    const next = cleanApi(draftApi);
    setApiBase(next);
    window.localStorage.setItem("ragforge-api", next);
    setShowSettings(false);
  };

  const ask = async (event: FormEvent) => {
    event.preventDefault();
    if (!query.trim() || asking) return;
    setAsking(true);
    setChatError("");
    setAnswer(null);
    try {
      const result = await request("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: query.trim(),
          top_k: 5,
          candidate_k: answerMode === "precise" ? 100 : 50,
          strategy: "rrf",
          rerank: answerMode === "precise",
        }),
      });
      setAnswer(result);
    } catch (error) {
      const message = error instanceof Error ? error.message : "问答请求失败";
      setChatError(message);
      if (message.startsWith("无法连接 RAGForge API")) setConnection("offline");
    } finally {
      setAsking(false);
    }
  };

  const waitForJob = async (jobId: string) => {
    for (let attempt = 0; attempt < 900; attempt += 1) {
      const job = await request(`/jobs/${jobId}`);
      if (job.status === "done") return job.result;
      if (job.status === "error") throw new Error(job.message || "后台解析失败");
      await new Promise((resolve) => window.setTimeout(resolve, 800));
    }
    throw new Error("后台解析超时，请稍后在知识库中刷新查看");
  };

  const addFiles = (files: FileList | File[]) => {
    const additions = Array.from(files).map((file) => ({
      id: `${file.name}-${file.size}-${file.lastModified}`,
      file,
      status: "queued" as const,
    }));
    setRows((current) => {
      const ids = new Set(current.map((row) => row.id));
      return [...current, ...additions.filter((row) => !ids.has(row.id))];
    });
    setView("upload");
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    addFiles(event.dataTransfer.files);
  };

  const uploadAll = async () => {
    const queued = rows.filter((row) => row.status === "queued" || row.status === "error");
    if (!queued.length || uploading) return;
    setUploading(true);
    await Promise.all(queued.map(async (item) => {
      setRows((current) => current.map((row) => row.id === item.id ? { ...row, status: "uploading", message: undefined } : row));
      const data = new FormData();
      data.append("file", item.file);
      data.append("enable_ocr", String(ocr));
      data.append("pdf_parser", pdfParser);
      data.append("chunk_size", "500");
      data.append("chunk_overlap", "80");
      try {
        const acceptedJob = await request("/documents/upload", { method: "POST", body: data });
        setRows((current) => current.map((row) => row.id === item.id ? { ...row, status: "processing", message: "后台解析中" } : row));
        const result = await waitForJob(acceptedJob.job_id);
        setRows((current) => current.map((row) => row.id === item.id ? {
          ...row,
          status: "done",
          message: `${result.deduplicated ? "重复文件已跳过" : `v${result.version_no}`} · ${result.chunk_count} 个知识片段`,
          chunkCount: result.chunk_count,
        } : row));
      } catch (error) {
        setRows((current) => current.map((row) => row.id === item.id ? {
          ...row,
          status: "error",
          message: error instanceof Error ? error.message : "上传失败",
        } : row));
      }
    }));
    setUploading(false);
    await refresh();
  };

  const deleteDocument = async (document: DocumentItem) => {
    if (!window.confirm(`确认删除“${document.title}”及其所有版本和本地原件吗？`)) return;
    setLibraryMessage(`正在删除 ${document.title}…`);
    try {
      await request(`/documents/${document.id}`, { method: "DELETE" });
      setLibraryMessage(`已删除 ${document.title}`);
      await refresh();
    } catch (error) {
      setLibraryMessage(error instanceof Error ? error.message : "删除失败");
    }
  };

  const reprocessDocument = async (document: DocumentItem) => {
    setLibraryMessage(`正在重新解析 ${document.title}…`);
    try {
      const job = await request(`/documents/${document.id}/reprocess`, { method: "POST" });
      const result = await waitForJob(job.job_id);
      setLibraryMessage(`重新解析完成：v${result.version_no}，${result.chunk_count} 个知识片段`);
      await refresh();
    } catch (error) {
      setLibraryMessage(error instanceof Error ? error.message : "重新解析失败");
    }
  };

  const finished = rows.filter((row) => row.status === "done").length;
  const activeView = nav.find((item) => item.id === view)!;
  const metricEntries = useMemo(() => {
    if (!stats?.latest_evaluation) return [];
    return Object.entries(stats.latest_evaluation.metrics).filter(([, value]) => typeof value === "number");
  }, [stats]);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button className="logo" onClick={() => setView("chat")} aria-label="回到智能问答">
          <span className="logo-mark">R</span>
          <span><b>RAGForge</b><small>保险知识中枢</small></span>
        </button>
        <nav aria-label="主要导航">
          {nav.map((item) => (
            <button key={item.id} className={view === item.id ? "nav-item active" : "nav-item"} onClick={() => setView(item.id)}>
              <span className="nav-icon">{item.icon}</span>
              <span><b>{item.label}</b><small>{item.hint}</small></span>
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="mini-stat"><span>文档</span><b>{stats?.document_count ?? "—"}</b></div>
          <div className="mini-stat"><span>活跃片段</span><b>{stats?.active_chunk_count ?? "—"}</b></div>
          <p>所有数字直接读取当前 RAGForge 数据库，不使用展示用模拟值。</p>
        </div>
      </aside>

      <main className="workspace">
        <header className="workspace-head">
          <div>
            <span className="workspace-kicker">RAG WORKSPACE / {nav.findIndex((item) => item.id === view) + 1}</span>
            <h1>{activeView.label}</h1>
          </div>
          <div className="head-actions">
            <button className={`connection ${connection}`} onClick={() => setShowSettings((value) => !value)}>
              <i />{connection === "online" ? "API 已连接" : connection === "checking" ? "正在检测" : "API 未连接"}<span>⌄</span>
            </button>
            <button className="quick-upload" onClick={() => setView("upload")}><span>＋</span> 导入资料</button>
          </div>
          {showSettings && (
            <form className="settings-popover" onSubmit={saveApi}>
              <label htmlFor="api-address">RAGForge API 地址</label>
              <input id="api-address" value={draftApi} onChange={(event) => setDraftApi(event.target.value)} placeholder="https://api.example.com" />
              <p>公开站点请填写 HTTPS 后端；本地开发默认使用 127.0.0.1:8090。</p>
              <button type="submit">保存并重新连接</button>
            </form>
          )}
        </header>

        {view === "chat" && (
          <section className="view chat-view">
            <div className="chat-intro">
              <span className="status-chip"><i /> 证据约束已开启 · {capabilities?.llm_configured ? `LLM ${capabilities.llm_model || "已配置"}` : "抽取式模式"}</span>
              <h2>从你的知识库中<br />找到有出处的答案。</h2>
              <p>系统并行执行 BM25 与语义检索，融合后进入重排；回答会附带文档页码或视频时间戳。</p>
            </div>

            <form className="ask-box" onSubmit={ask}>
              <textarea value={query} onChange={(event) => setQuery(event.target.value)} placeholder="例如：发生事故后多久需要通知保险人？" aria-label="输入保险业务问题" />
              <div className="ask-tools">
                <div className="retrieval-tools"><span>BM25</span><span>向量</span><span>RRF</span><label><input type="checkbox" checked={answerMode === "precise"} onChange={(event) => setAnswerMode(event.target.checked ? "precise" : "fast")} />{answerMode === "precise" ? "精确模式 · 重排" : "快速模式"}</label></div>
                <button type="submit" disabled={asking || !query.trim()}>{asking ? "检索与生成中…" : "检索并回答"}<b>↗</b></button>
              </div>
            </form>

            {connection === "offline" && !answer && !chatError && (
              <div className="empty-notice"><b>先连接你的 RAGForge API</b><p>启动后端：<code>uvicorn ragforge.api:app --port 8090</code>，或点击右上角填写已部署的 HTTPS 地址。</p></div>
            )}
            {chatError && <div className="error-banner"><b>请求失败</b><span>{chatError}</span></div>}
            {asking && <div className="answer-skeleton"><span /><span /><span /></div>}
            {answer && (
              <div className="answer-grid">
                <article className="answer-card">
                  <header><span className={answer.grounded ? "grounded" : "ungrounded"}>{answer.grounded ? "✓ 已通过引用校验" : "! 证据不足"}</span><small>{answer.model} · {answer.latency_ms.toFixed(1)} ms</small></header>
                  <h3>回答</h3>
                  <div className="answer-text">{answer.answer.split("\n").map((line, index) => <p key={`${line}-${index}`}>{line}</p>)}</div>
                  {answer.verification_status !== "not_assessed" && (answer.covered_aspects.length > 0 || answer.missing_aspects.length > 0) && <div className="verification-summary">{answer.covered_aspects.length > 0 && <p><b>已覆盖：</b>{answer.covered_aspects.join("、")}</p>}{answer.missing_aspects.length > 0 && <p><b>证据不足：</b>{answer.missing_aspects.join("、")}</p>}</div>}
                </article>
                <aside className="evidence-panel">
                  <header><div><span>EVIDENCE</span><h3>证据链</h3></div><b>{answer.evidence.length}</b></header>
                  <div className="evidence-list">
                    {answer.evidence.map((item, index) => (
                      <details key={item.anchor.evidence_id} open={index === 0}>
                        <summary><span>{String(index + 1).padStart(2, "0")}</span><div><b>{item.anchor.document_title}</b><small>{sourceLabel(item.anchor)} · {item.verified ? "已复核" : "候选证据"}</small></div><i>＋</i></summary>
                        <div className="evidence-body">
                          <p>{item.text}</p>
                          {item.anchor.table_html?.map((table, tableIndex) => <iframe key={tableIndex} className="table-preview" sandbox="" title={`${item.anchor.document_title} 表格 ${tableIndex + 1}`} srcDoc={`<style>body{margin:0;font:12px sans-serif;color:#263b33}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd5cf;padding:6px;text-align:left}</style>${table}`} />)}
                          <a className="source-link" href={evidenceSourceHref(apiBase, item.anchor)} target="_blank" rel="noreferrer">打开原始文件{item.anchor.page ? ` · 第 ${item.anchor.page} 页` : ""}{item.anchor.start_time ? ` · ${item.anchor.start_time}` : ""}</a>
                          <dl><div><dt>复核</dt><dd>{item.verified ? "通过" : "未采用"}</dd></div><div><dt>evidence_id</dt><dd>{item.anchor.evidence_id}</dd></div><div><dt>融合分</dt><dd>{item.fused_score.toFixed(4)}</dd></div><div><dt>重排分</dt><dd>{item.rerank_score.toFixed(4)}</dd></div></dl>
                        </div>
                      </details>
                    ))}
                  </div>
                </aside>
              </div>
            )}
          </section>
        )}

        {view === "upload" && (
          <section className="view upload-view">
            <div className="section-title"><div><span>INGESTION PIPELINE</span><h2>导入文档与音视频</h2></div><p>文件会被真实解析、切分并写入当前知识库。视频音轨使用 Whisper 转写，并保留可检索时间戳。</p></div>
            <input ref={fileInput} className="hidden-input" type="file" multiple accept={accepted} onChange={(event: ChangeEvent<HTMLInputElement>) => event.target.files && addFiles(event.target.files)} />
            <div className={dragging ? "drop-zone dragging" : "drop-zone"} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop} onClick={() => fileInput.current?.click()} role="button" tabIndex={0} onKeyDown={(event) => event.key === "Enter" && fileInput.current?.click()}>
              <div className="upload-symbol">↑</div>
              <h3>拖放文件到这里</h3>
              <p>或点击选择文件 · 单文件默认上限 100 MB</p>
              <div className="format-row"><span>PDF</span><span>WORD</span><span>PPT</span><span>EXCEL</span><span>VIDEO</span><span>AUDIO</span><span>字幕</span></div>
            </div>

            <div className="ingest-settings">
              <div><span className="setting-label">PDF 解析器</span><select value={pdfParser} onChange={(event) => setPdfParser(event.target.value)}><option value="native">Native（可用）</option><option value="deepdoc" disabled={capabilities?.deepdoc_available === false}>DeepDoc{capabilities?.deepdoc_available === false ? "（未安装）" : ""}</option></select></div>
              <label className={capabilities?.ocr_available === false ? "toggle-row unavailable" : "toggle-row"}><span><b>扫描件 OCR</b><small>{capabilities?.ocr_available === false ? "PaddleOCR 运行时未安装，已关闭" : "PDF 页面与表格区域启用 PaddleOCR"}</small></span><input type="checkbox" checked={ocr} disabled={capabilities?.ocr_available === false} onChange={(event) => setOcr(event.target.checked)} /><i /></label>
              <div className="chunk-config"><span className="setting-label">切分策略</span><b>500 字符 / 80 重叠</b></div>
            </div>

            {rows.length > 0 && (
              <div className="upload-queue">
                <header><div><h3>导入队列</h3><span>{finished}/{rows.length} 已完成</span></div><button onClick={uploadAll} disabled={uploading || finished === rows.length}>{uploading ? "正在处理…" : "开始解析入库"}</button></header>
                {rows.map((row) => (
                  <div className="file-row" key={row.id}>
                    <span className={`file-type ${row.file.name.split(".").pop()?.toLowerCase()}`}>{row.file.name.split(".").pop()?.slice(0, 4).toUpperCase()}</span>
                    <div className="file-name"><b>{row.file.name}</b><small>{sizeLabel(row.file.size)}{row.message ? ` · ${row.message}` : ""}</small></div>
                    <span className={`file-status ${row.status}`}>{row.status === "queued" ? "待处理" : row.status === "uploading" ? "上传中" : row.status === "processing" ? "后台解析中" : row.status === "done" ? "已入库" : "失败"}</span>
                    <button className="remove-file" onClick={() => setRows((current) => current.filter((item) => item.id !== row.id))} aria-label={`移除 ${row.file.name}`}>×</button>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        {view === "library" && (
          <section className="view library-view">
            <div className="section-title"><div><span>KNOWLEDGE BASE</span><h2>已入库资料</h2></div><button className="refresh-button" onClick={refresh} disabled={loadingData}>↻ {loadingData ? "刷新中" : "刷新数据"}</button></div>
            {libraryMessage && <div className="library-message">{libraryMessage}</div>}
            <div className="library-summary">
              <div><span>文档总数</span><b>{stats?.document_count ?? "—"}</b></div>
              <div><span>文档版本</span><b>{stats?.version_count ?? "—"}</b></div>
              <div><span>活跃片段</span><b>{stats?.active_chunk_count ?? "—"}</b></div>
            </div>
            <div className="document-table">
              <div className="table-head"><span>资料名称</span><span>格式</span><span>当前版本</span><span>知识片段</span><span>入库时间</span><span>操作</span></div>
              {documents.length === 0 ? (
                <div className="table-empty"><b>知识库还没有资料</b><p>从“文档导入”上传 PDF、Office 文件、视频或字幕，解析完成后会出现在这里。</p><button onClick={() => setView("upload")}>去导入资料</button></div>
              ) : documents.map((document) => (
                <div className="document-row" key={document.id}>
                  <div className="document-identity"><span className="doc-icon">{(document.format || "FILE").slice(0, 4).toUpperCase()}</span><span className="document-copy"><b title={document.title}>{document.title}</b><small title={document.source_uri}>{document.source_uri}</small></span></div>
                  <span className="format-badge">{document.format || "unknown"}</span>
                  <span>v{document.active_version_no || 1}</span>
                  <span>{document.chunk_count ?? 0}</span>
                  <span>{dateLabel(document.created_at)}</span>
                  <span className="document-actions"><a href={`${cleanApi(apiBase)}/documents/${document.id}/download`} target="_blank" rel="noreferrer">原件</a><button onClick={() => reprocessDocument(document)}>重解析</button><button className="danger" onClick={() => deleteDocument(document)}>删除</button></span>
                </div>
              ))}
            </div>
          </section>
        )}

        {view === "metrics" && (
          <section className="view metrics-view">
            <div className="section-title"><div><span>LIVE MEASUREMENT</span><h2>真实运行与评测数据</h2></div><p>展示当前数据库实际计数与最近一次评测结果；未运行评测时明确留空，不用目标值冒充实测值。</p></div>
            <div className="metric-cards">
              <article><span>DOCUMENTS</span><b>{stats?.document_count ?? "—"}</b><small>当前数据库文档数</small></article>
              <article><span>ACTIVE CHUNKS</span><b>{stats?.active_chunk_count ?? "—"}</b><small>活跃版本知识片段</small></article>
              <article><span>EVALUATIONS</span><b>{stats?.evaluation_count ?? "—"}</b><small>已落库评测运行数</small></article>
              <article className="accent"><span>LAST LATENCY</span><b>{stats?.latest_evaluation ? `${stats.latest_evaluation.latency_ms.toFixed(1)}` : "—"}<i>{stats?.latest_evaluation ? "ms" : ""}</i></b><small>最近一次评测平均检索延迟</small></article>
            </div>
            <div className="evaluation-board">
              <header><div><span>LATEST EVALUATION</span><h3>{stats?.latest_evaluation?.dataset_name.replaceAll("_", "_\u200B") || "尚未运行评测"}</h3>{stats?.latest_evaluation?.config && <p className="evaluation-config">{stats.latest_evaluation.config.strategy?.toUpperCase()} · Top {stats.latest_evaluation.config.top_k} · 候选 {stats.latest_evaluation.config.candidate_k} · {stats.latest_evaluation.config.rerank ? "已重排" : "无重排"}</p>}</div>{stats?.latest_evaluation && <time>{dateLabel(stats.latest_evaluation.created_at)}</time>}</header>
              {metricEntries.length ? (
                <div className="metric-list">{metricEntries.map(([key, value]) => <div key={key} className={key.includes("latency") ? "latency-metric" : "quality-metric"}><span>{key.replaceAll("_", " ")}</span><b>{metricLabel(key, value)}</b>{!key.includes("latency") && <i style={{ width: `${Math.min(100, Math.max(2, value * 100))}%` }} />}</div>)}</div>
              ) : (
                <div className="evaluation-empty"><b>这里不会预填模拟指标</b><p>使用项目的 benchmark 命令或 <code>POST /benchmarks/evaluate</code> 提交人工标注集后，MRR、Precision@K、Recall@K、NDCG@K 和延迟会自动显示。</p></div>
              )}
            </div>
            <div className="truth-note"><b>当前数据边界</b><p>知识库已包含 500 份公开保险资料；员工使用量、日查询量、完整问答延迟和答案准确率仍需通过真实访问日志与人工答案标注持续验证。</p></div>
            {evaluations.length > 0 && <div className="evaluation-history"><h3>最近评测记录</h3><div className="evaluation-history-head"><span>数据集</span><span>策略</span><span>重排</span><span>样本</span><span>MRR</span><span>平均延迟</span><span>时间</span></div>{evaluations.map((run) => <div className="evaluation-history-row" key={run.id}><span>{run.dataset_name}</span><span>{run.config?.strategy?.toUpperCase() || "—"}</span><span>{run.config?.rerank ? "是" : "否"}</span><span>{Math.round(run.metrics.latency_count || 0)}</span><span>{(run.metrics.mrr || 0).toFixed(4)}</span><span>{(run.metrics.avg_latency_ms || run.latency_ms).toFixed(1)} ms</span><span>{dateLabel(run.created_at)}</span></div>)}</div>}
          </section>
        )}
      </main>
    </div>
  );
}
