import { useCallback, useEffect, useState } from "react";
import { apiFetch, readError } from "./api.js";

export default function ShareDialog({ doc, onClose }) {
  const [owner, setOwner] = useState("");
  const [grants, setGrants] = useState([]);
  const [username, setUsername] = useState("");
  const [permission, setPermission] = useState("read");
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    try {
      const res = await apiFetch(`/documents/${doc.id}/permissions`);
      if (!res.ok) throw new Error(await readError(res));
      const data = await res.json();
      setOwner(data.owner);
      setGrants(data.permissions);
    } catch (e) {
      setError(e.message);
    }
  }, [doc.id]);

  useEffect(() => {
    load();
  }, [load]);

  const share = async (e) => {
    e.preventDefault();
    if (!username.trim()) return;
    setError("");
    try {
      const res = await apiFetch(`/documents/${doc.id}/permissions`, {
        method: "PUT",
        body: JSON.stringify({ username: username.trim(), permission }),
      });
      if (!res.ok) throw new Error(await readError(res));
      setUsername("");
      await load();
    } catch (e) {
      setError(e.message);
    }
  };

  const revoke = async (name) => {
    setError("");
    try {
      const res = await apiFetch(
        `/documents/${doc.id}/permissions/${encodeURIComponent(name)}`,
        { method: "DELETE" }
      );
      if (!res.ok) throw new Error(await readError(res));
      await load();
    } catch (e) {
      setError(e.message);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h3>Share "{doc.filename}"</h3>
          <button className="icon-btn" onClick={onClose}>
            ✕
          </button>
        </div>
        <small className="hint">Owner: {owner}</small>

        <form className="share-form" onSubmit={share}>
          <input
            placeholder="Username"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
          />
          <select value={permission} onChange={(e) => setPermission(e.target.value)}>
            <option value="read">Read</option>
            <option value="write">Read + delete</option>
          </select>
          <button className="mini-btn">Share</button>
        </form>

        {error && <div className="notice error">{error}</div>}

        <ul className="doc-list">
          {grants.length === 0 && <li className="empty">Not shared with anyone.</li>}
          {grants.map((g) => (
            <li key={g.username} className="doc-item">
              <div className="doc-info">
                <span className="doc-name">{g.username}</span>
                <small>{g.permission === "write" ? "read + delete" : "read"}</small>
              </div>
              <button className="icon-btn" title="Revoke" onClick={() => revoke(g.username)}>
                ✕
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}