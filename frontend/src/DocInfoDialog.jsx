import { useCallback, useEffect, useState } from "react";
import { apiFetch, readError } from "./api.js";

const ENTITY_LABELS = {
  emails: "Emails",
  phones: "Phones",
  urls: "Links",
  dates: "Dates",
  amounts: "Amounts",
};

const asList = (v) => (Array.isArray(v) ? v : []);
const asText = (v) => (typeof v === "string" ? v : JSON.stringify(v));

function Chips({ label, items }) {
  const list = asList(items);
  if (!list.length) return null;
  return (
    <div className="info-block">
      <small className="hint">{label}</small>
      <div className="chips">
        {list.map((x, i) => (
          <span key={i} className="chip">
            {asText(x)}
          </span>
        ))}
      </div>
    </div>
  );
}

export default function DocInfoDialog({ doc, onClose }) {
  const [info, setInfo] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    try {
      const res = await apiFetch(`/documents/${doc.id}/info`);
      if (!res.ok) throw new Error(await readError(res));
      setInfo(await res.json());
    } catch (e) {
      setError(e.message);
    }
  }, [doc.id]);

  useEffect(() => {
    load();
  }, [load]);

  const extract = async () => {
    setBusy(true);
    setError("");
    try {
      const res = await apiFetch(`/documents/${doc.id}/extract`, { method: "POST" });
      if (!res.ok) throw new Error(await readError(res));
      await load();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const meta = info?.metadata || {};
  const ex = meta.extracted;
  const rows = [
    ["Title", meta.title],
    ["Author", meta.author],
    ["Created", meta.created],
    ["Type", meta.file_type],
    ["Pages", meta.page_count],
    ["OCR pages", meta.ocr_pages],
    ["Tables", meta.table_count],
    ["Chunks", info?.chunks],
  ].filter(([, v]) => v !== undefined && v !== null && v !== "");

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h3 title={doc.filename}>{doc.filename}</h3>
          <button className="icon-btn" onClick={onClose}>
            ✕
          </button>
        </div>

        {error && <div className="notice error">{error}</div>}
        {asList(meta.warnings).map((w, i) => (
          <div key={i} className="notice error">
            {w}
          </div>
        ))}

        <dl className="info-grid">
          {rows.map(([k, v]) => (
            <div key={k} style={{ display: "contents" }}>
              <dt>{k}</dt>
              <dd>{String(v)}</dd>
            </div>
          ))}
        </dl>

        {Object.entries(ENTITY_LABELS).map(([key, label]) => (
          <Chips key={key} label={label} items={meta.entities?.[key]} />
        ))}

        <button className="mini-btn" disabled={busy} onClick={extract}>
          {busy ? "Extracting…" : ex ? "Re-run AI extraction" : "Extract key info (AI)"}
        </button>

        {ex && (
          <div className="info-block">
            <h4>AI extraction</h4>
            {ex.document_type && (
              <p>
                <strong>{asText(ex.document_type)}</strong>
                {ex.title ? ` · ${asText(ex.title)}` : ""}
              </p>
            )}
            {ex.summary && <p>{asText(ex.summary)}</p>}
            <Chips label="People" items={ex.people} />
            <Chips label="Organizations" items={ex.organizations} />
            <Chips label="Dates" items={ex.dates} />
            <Chips label="Amounts" items={ex.amounts} />
            {asList(ex.key_facts).length > 0 && (
              <ul>
                {asList(ex.key_facts).map((f, i) => (
                  <li key={i}>{asText(f)}</li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
    </div>
  );
}