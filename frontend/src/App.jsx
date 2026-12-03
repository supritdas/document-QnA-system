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
    } catch (e) {
      setNotice({ type: "error", text: e.message });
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
      const res = await fetch(`${API}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      if (!res.ok) throw new Error(await readError(res));
      const data = await res.json();
      setMessages((m) => [
        ...m,
        { role: "assistant", text: data.answer, sources: data.sources },
      ]);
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

        <h2 className="section-title">Indexed documents ({documents.length})</h2>
        <ul className="doc-list">
          {documents.length === 0 && <li className="empty">No documents yet.</li>}
          {documents.map((d) => (
            <li key={d.filename} className="doc-item">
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
