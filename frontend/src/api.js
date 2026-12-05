export const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

const TOKEN_KEY = "docqa-token";

export const getToken = () => localStorage.getItem(TOKEN_KEY);
export const setToken = (t) =>
  t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY);

let onUnauthorized = () => {};
export const setUnauthorizedHandler = (fn) => {
  onUnauthorized = fn;
};

export async function apiFetch(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  if (options.body && !(options.body instanceof FormData)) {
    headers["Content-Type"] = "application/json";
  }
  const res = await fetch(`${API}${path}`, { ...options, headers });
  if (res.status === 401 && token) onUnauthorized();
  return res;
}

// FastAPI errors: string, [{filename, error}], or validation [{msg}]
export async function readError(res) {
  try {
    const { detail } = await res.json();
    if (Array.isArray(detail)) {
      return detail
        .map((d) => (d.error ? `${d.filename}: ${d.error}` : d.msg || JSON.stringify(d)))
        .join("\n");
    }
    return typeof detail === "string" ? detail : JSON.stringify(detail);
  } catch {
    return `Request failed (${res.status})`;
  }
}