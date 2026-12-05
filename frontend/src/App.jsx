import { useCallback, useEffect, useState } from "react";
import { apiFetch, getToken, setToken, setUnauthorizedHandler } from "./api.js";
import AuthScreen from "./AuthScreen.jsx";
import Workspace from "./Workspace.jsx";

export default function App() {
  const [user, setUser] = useState(null);
  const [checking, setChecking] = useState(Boolean(getToken()));

  const logout = useCallback(() => {
    setToken(null);
    setUser(null);
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(logout);
    if (!getToken()) return;
    apiFetch("/auth/me")
      .then((r) => (r.ok ? r.json() : null))
      .then((u) => {
        if (u) setUser(u);
        else setToken(null);
      })
      .catch(() => {})
      .finally(() => setChecking(false));
  }, [logout]);

  if (checking) return <div className="center-screen">Loading…</div>;
  if (!user) return <AuthScreen onAuth={setUser} />;
  return <Workspace key={user.id} user={user} onLogout={logout} />;
}