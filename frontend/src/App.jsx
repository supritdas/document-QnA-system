import { useCallback, useEffect, useRef, useState } from "react";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

// Turn FastAPI error payloads (string or list of {filename, error}) into text
async function readError(res) {
  try {
    const { detail } = await res.json();
    if (Array.isArray(detail)) {
      return detail.map((d) => `${d.filename}: ${d.error}`).join("\n");
    }
    return typeof detail === "string" ? detail : JSON.stringify(detail);
  } catch {
    return `Request failed (${res.status})`;
  }
}

// Anonymous per-browser user id (replaced by JWT login in the auth step)
function getUserId() {
  let id = localStorage.getItem("docqa-user");
  if (!id) {
    id = crypto.randomUUID?.() || Math.random().toString(36).slice(2) + Date.now().toString(36);
    localStorage.setItem("docqa-user", id);
  }
  return id;
}

const USER_ID = getUserId();

function apiFetch(path, options = {}) {
  return fetch(`${API}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      "X-User-Id": USER_ID,
      ...(options.headers || {}),
    },
  });
}



export default function App() {
  const [documents, setDocuments] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [notice, setNotice] = useState(null); // {type: 'ok' | 'error', text}

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [asking, setAsking] = useState(false);

  const fileInputRef = useRef(null);
  const chatEndRef = useRef(null);

  const [collections, setCollections] = useState([]);
  const [activeCollection, setActiveCollection] = useState(""); // "" = no collection
  const [conversations, setConversations] = useState([]);
  const [activeConv, setActiveConv] = useState(null);

  const [settings, setSettings] = useState({
    mode: "hybrid",
    rerank: true,
    top_k: 4,
    neighbor_window: 1,
    verify: false,
  });
  const [showEval, setShowEval] = useState(false);
  const [evalState, setEvalState] = useState({ busy: false, report: null, msg: "" });
  const [showSettings, setShowSettings] = useState(false);
  const [selected, setSelected] = useState([]); // filenames to restrict search to

  const updateSetting = (key, value) => setSettings((s) => ({ ...s, [key]: value }));
  const toggleSelected = (filename) =>
    setSelected((s) =>
      s.includes(filename) ? s.filter((f) => f !== filename) : [...s, filename]
    );

  // ---- Collections & conversations ------------------------------------------
  const loadCollections = useCallback(async () => {
    try {
      const res = await apiFetch("/collections");
      if (res.ok) setCollections((await res.json()).collections);
    } catch {
      /* backend offline: loadDocuments already reports it */
    }
  }, []);

  const loadConversations = useCallback(async () => {
    try {
      const res = await apiFetch(`/conversations?collection_id=${activeCollection || "none"}`);
      if (res.ok) setConversations((await res.json()).conversations);
    } catch {
      /* ignore */
    }
  }, [activeCollection]);

  useEffect(() => {
    loadCollections();
  }, [loadCollections]);

  // Switching collection starts a fresh chat and loads that collection's history
  useEffect(() => {
    loadConversations();
    setActiveConv(null);
    setMessages([]);
  }, [loadConversations]);

  const newChat = () => {
    setActiveConv(null);
    setMessages([]);
  };

  const openConversation = async (id) => {
    try {
      const res = await apiFetch(`/conversations/${id}`);
      if (!res.ok) throw new Error(await readError(res));
      const conv = await res.json();
      setActiveConv(conv.id);
      setMessages(
        conv.messages.map((m) => ({
          role: m.role,
          text: m.content,
          sources: m.sources,
          confidence: m.confidence,
          context_sufficient: m.context_sufficient,
          verification: m.verification,
        }))
      );
    } catch (e) {
      setNotice({ type: "error", text: e.message });
    }
  };

  const deleteConversation = async (id) => {
    if (!window.confirm("Delete this conversation?")) return;
    await apiFetch(`/conversations/${id}`, { method: "DELETE" });
    if (id === activeConv) newChat();
    loadConversations();
  };

  const createCollection = async () => {
    if (!selected.length) {
      setNotice({ type: "error", text: "Tick the documents to include first." });
      return;
    }
    const name = window.prompt("Collection name?");
    if (!name?.trim()) return;
    try {
      const res = await apiFetch("/collections", {
        method: "POST",
        body: JSON.stringify({ name: name.trim(), filenames: selected }),
      });
      if (!res.ok) throw new Error(await readError(res));
      const col = await res.json();
      await loadCollections();
      setSelected([]);
      setActiveCollection(col.id);
    } catch (e) {
      setNotice({ type: "error", text: e.message });
    }
  };

  const updateCollectionDocs = async () => {
    if (!activeCollection || !selected.length) {
      setNotice({ type: "error", text: "Tick the documents the collection should contain." });
      return;
    }
    try {
      const res = await apiFetch(`/collections/${activeCollection}/documents`, {
        method: "PUT",
        body: JSON.stringify({ filenames: selected }),
      });
      if (!res.ok) throw new Error(await readError(res));
      setSelected([]);
      loadCollections();
    } catch (e) {
      setNotice({ type: "error", text: e.message });
    }
  };

  const deleteCollection = async () => {
    if (!activeCollection) return;
    if (!window.confirm("Delete this collection and its conversations?")) return;
    await apiFetch(`/collections/${activeCollection}`, { method: "DELETE" });
    await loadCollections();
    setActiveCollection("");
  };

  // ---- Documents -----------------------------------------------------------
  const loadDocuments = useCallback(async () => {
    try {
      const res = await fetch(`${API}/documents`);
      if (!res.ok) throw new Error(await readError(res));
      const data = await res.json();
      setDocuments(data.documents);
    } catch (e) {
      setNotice({ type: "error", text: `Cannot reach backend: ${e.message}` });
    }
  }, []);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, asking]);

  const uploadFiles = async (fileList) => {
    const files = Array.from(fileList || []);
    if (!files.length) return;

    const form = new FormData();
    files.forEach((f) => form.append("files", f));

    setUploading(true);
    setNotice(null);
    try {
      const res = await fetch(`${API}/upload`, { method: "POST", body: form });
      if (!res.ok) throw new Error(await readError(res));
      const { indexed, errors } = await res.json();

      const parts = [];
      if (indexed.length) parts.push(`Indexed ${indexed.length} file(s).`);
      if (errors.length) {
        parts.push(errors.map((e) => `${e.filename}: ${e.error}`).join("\n"));
      }
      setNotice({ type: errors.length ? "error" : "ok", text: parts.join("\n") });
      await loadDocuments();
    } catch (e) {
      setNotice({ type: "error", text: e.message });
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const deleteDocument = async (filename) => {
    if (!window.confirm(`Delete "${filename}"?`)) return;
    try {
      const res = await fetch(`${API}/documents/${encodeURIComponent(filename)}`, {
        method: "DELETE",
      });
      if (!res.ok) throw new Error(await readError(res));
      await loadDocuments();
      setSelected((s) => s.filter((f) => f !== filename));   
      loadCollections();         
    } catch (e) {
      setNotice({ type: "error", text: e.message });
    }
  };

  const runEval = async (kind) => {
    setEvalState((s) => ({ ...s, busy: true, msg: "" }));
    try {
      let res;
      if (kind === "generate") {
        if (selected.length !== 1) {
          throw new Error("Tick exactly one document to generate test cases.");
        }
        res = await fetch(`${API}/eval/dataset/generate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: selected[0], n: 5 }),
        });
      } else {
        res = await fetch(`${API}/eval/run`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            top_k: settings.top_k,
            mode: settings.mode,
            rerank: settings.rerank,
            neighbor_window: settings.neighbor_window,
          }),
        });
      }
      if (!res.ok) throw new Error(await readError(res));
      const data = await res.json();
      setEvalState(
        kind === "generate"
          ? { busy: false, report: null, msg: `Added ${data.added} test cases.` }
          : { busy: false, report: data, msg: "" }
      );
    } catch (e) {
      setEvalState({ busy: false, report: null, msg: e.message });
    }
  };

  // ---- Chat ----------------------------------------------------------------
  const ask = async () => {
    const question = input.trim();
    if (!question || asking) return;

    setMessages((m) => [...m, { role: "user", text: question }]);
    setInput("");
    setAsking(true);

    try {
      let convId = activeConv;
      if (!convId) {
        const created = await apiFetch("/conversations", {
          method: "POST",
          body: JSON.stringify({ collection_id: activeCollection || null }),
        });
        if (!created.ok) throw new Error(await readError(created));
        convId = (await created.json()).id;
        setActiveConv(convId);
      }

      const res = await apiFetch(`/conversations/${convId}/ask`, {
        method: "POST",
        body: JSON.stringify({
          question,
          ...settings,
          sources: selected.length ? selected : null,
        }),
      });
      if (!res.ok) throw new Error(await readError(res));
      const data = await res.json();
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          text: data.answer,
          sources: data.sources,
          confidence: data.confidence,
          context_sufficient: data.context_sufficient,
          verification: data.verification,
        },
      ]);
      loadConversations();
    } catch (e) {
      setMessages((m) => [...m, { role: "assistant", text: e.message, error: true }]);
    } finally {
      setAsking(false);
    }
  };

  const onKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      ask();
    }
  };

  // ---- UI ------------------------------------------------------------------
  return (
    <div className="app">
      <aside className="sidebar">
        <h1 className="logo">📄 Doc Q&A</h1>

        <div
          className={`dropzone ${dragOver ? "drag-over" : ""}`}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            uploadFiles(e.dataTransfer.files);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt"
            hidden
            onChange={(e) => uploadFiles(e.target.files)}
          />
          {uploading ? (
            <span>Indexing…</span>
          ) : (
            <>
              <strong>Click or drop files</strong>
              <small>.pdf, .docx, .txt</small>
            </>
          )}
        </div>

        {notice && <div className={`notice ${notice.type}`}>{notice.text}</div>}

        <h2 className="section-title">Collection</h2>
        <select
          className="select"
          value={activeCollection}
          onChange={(e) => setActiveCollection(e.target.value)}
        >
          <option value="">No collection (all documents)</option>
          {collections.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name} ({c.documents.length})
            </option>
          ))}
        </select>
        <div className="btn-row">
          <button className="mini-btn" onClick={createCollection}>
            + From ticked
          </button>
          {activeCollection && (
            <>
              <button className="mini-btn" onClick={updateCollectionDocs}>
                Set docs
              </button>
              <button className="mini-btn danger" onClick={deleteCollection}>
                Delete
              </button>
            </>
          )}
        </div>

        <div className="section-head">
          <h2 className="section-title">Conversations</h2>
          <button className="link-btn" onClick={newChat}>
            + New chat
          </button>
        </div>
        <ul className="doc-list conv-list">
          {conversations.length === 0 && <li className="empty">No conversations yet.</li>}
          {conversations.map((c) => (
            <li
              key={c.id}
              className={`doc-item conv-item ${c.id === activeConv ? "active" : ""}`}
              onClick={() => openConversation(c.id)}
            >
              <span className="doc-name" title={c.title}>
                {c.title}
              </span>
              <button
                className="icon-btn"
                title="Delete"
                onClick={(e) => {
                  e.stopPropagation();
                  deleteConversation(c.id);
                }}
              >
                ✕
              </button>
            </li>
          ))}
        </ul>

        <button className="link-btn" onClick={() => setShowSettings((s) => !s)}>
          ⚙ Retrieval settings
        </button>
        {showSettings && (
          <div className="settings">
            <label>
              Search mode
              <select
                value={settings.mode}
                onChange={(e) => updateSetting("mode", e.target.value)}
              >
                <option value="hybrid">Hybrid (BM25 + vector)</option>
                <option value="vector">Vector only</option>
                <option value="bm25">BM25 only</option>
              </select>
            </label>
            <label className="row">
              <input
                type="checkbox"
                checked={settings.rerank}
                onChange={(e) => updateSetting("rerank", e.target.checked)}
              />
              Cross-encoder rerank
            </label>
            <label>
              Top K
              <input
                type="number"
                min="1"
                max="20"
                value={settings.top_k}
                onChange={(e) =>
                  updateSetting("top_k", Math.min(20, Math.max(1, Number(e.target.value) || 1)))
                }
              />
            </label>
            <label>
              Neighbor chunks
              <input
                type="number"
                min="0"
                max="3"
                value={settings.neighbor_window}
                onChange={(e) =>
                  updateSetting(
                    "neighbor_window",
                    Math.min(3, Math.max(0, Number(e.target.value) || 0))
                  )
                }
              />
            </label>
            <label className="row">
              <input
                type="checkbox"
                checked={settings.verify}
                onChange={(e) => updateSetting("verify", e.target.checked)}
              />
              Verify answers (extra LLM call)
            </label>
          </div>
        )}
        <button className="link-btn" onClick={() => setShowEval((s) => !s)}>
          🧪 Evaluation
        </button>
        {showEval && (
          <div className="settings">
            <button disabled={evalState.busy} onClick={() => runEval("generate")}>
              Generate test cases (ticked doc)
            </button>
            <button disabled={evalState.busy} onClick={() => runEval("run")}>
              {evalState.busy ? "Working…" : "Run evaluation"}
            </button>
            {evalState.msg && <small className="hint">{evalState.msg}</small>}
            {evalState.report && (
              <table className="eval-table">
                <tbody>
                  {Object.entries(evalState.report.summary).map(([k, v]) => (
                    <tr key={k}>
                      <td>{k}</td>
                      <td>{v ?? "–"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}

        <h2 className="section-title">Indexed documents ({documents.length})</h2>
        <small className="hint">
          {selected.length ? `Searching ${selected.length} selected` : "Searching all documents"}
        </small>
        <ul className="doc-list">
          {documents.length === 0 && <li className="empty">No documents yet.</li>}
          {documents.map((d) => (
            <li key={d.filename} className="doc-item">
              <input
                type="checkbox"
                title="Restrict search to this document"
                checked={selected.includes(d.filename)}
                onChange={() => toggleSelected(d.filename)}
              />
              <div className="doc-info">
                <span className="doc-name" title={d.filename}>
                  {d.filename}
                </span>
                <small>{d.chunks} chunks</small>
              </div>
              <button
                className="icon-btn"
                title="Delete"
                onClick={() => deleteDocument(d.filename)}
              >
                ✕
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <main className="chat">
        <div className="messages">
          {messages.length === 0 && (
            <div className="placeholder">
              <h2>Ask your documents anything</h2>
              <p>Upload files on the left, then ask a question below.</p>
            </div>
          )}

          {messages.map((m, i) => (
            <div key={i} className={`msg ${m.role} ${m.error ? "error" : ""}`}>
              <div className="bubble">
                <p>{m.text}</p>
                {m.sources?.length > 0 && (
                  <div className="sources">
                    <small>Sources:</small>
                    {m.sources.map((s) => (
                      <span key={s} className="badge">
                        {s}
                      </span>
                    ))}
                  </div>
                )}
                {m.role === "assistant" && !m.error && m.context_sufficient === false && (
                  <div className="flag warn">
                    ⚠ Low-confidence retrieval: the context may not contain the answer.
                  </div>
                )}
                {m.verification && m.verification.faithfulness != null && (
                  <div className={`flag ${m.verification.hallucination_detected ? "bad" : "good"}`}>
                    Faithfulness {Math.round(m.verification.faithfulness * 100)}%
                    {m.verification.hallucination_detected && " · possible hallucination"}
                    {m.verification.unsupported_claims?.length > 0 && (
                      <ul>
                        {m.verification.unsupported_claims.map((c, i) => (
                          <li key={i}>{c}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))}

          {asking && (
            <div className="msg assistant">
              <div className="bubble typing">
                <span /> <span /> <span />
              </div>
            </div>
          )}
          <div ref={chatEndRef} />
        </div>

        <div className="composer">
          <textarea
            rows={1}
            value={input}
            placeholder="Ask a question about your documents…"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
          />
          <button onClick={ask} disabled={asking || !input.trim()}>
            Send
          </button>
        </div>
      </main>
    </div>
  );
}
