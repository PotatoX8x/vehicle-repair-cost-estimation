// Thin fetch wrapper: JSON in, JSON out, readable Error messages

// Thrown on 401, so the app can show the sign-in view
export class SignInRequired extends Error {}

// Any other answer that is not OK, with its HTTP status
export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

function describe(detail) {
  if (Array.isArray(detail)) {
    // FastAPI / pydantic validation errors
    return detail.map((e) => `${(e.loc || []).join('.')}: ${e.msg}`).join('\n');
  }
  return detail || 'Request failed';
}

export async function apiFetch(path, opts = {}) {
  const isFormData = opts.body instanceof FormData;
  const headers = { ...opts.headers };
  if (opts.body && !isFormData) headers['Content-Type'] = 'application/json';

  const res = await fetch(path, { ...opts, headers });

  if (!res.ok) {
    if (res.status === 401 && !opts.signingIn) throw new SignInRequired('Sign in first.');
    if (res.status === 429) throw new ApiError('Rate limit reached. Try again shortly.', 429);
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new ApiError(describe(err.detail), res.status);
  }
  if (res.status === 204) return null;
  return res.json();
}

function credentials(path, email, password) {
  return apiFetch(path, { method: 'POST', body: JSON.stringify({ email, password }), signingIn: true });
}

export const api = {
  me: () => apiFetch('/api/v1/auth/me'),
  login: (email, password) => credentials('/api/v1/auth/login', email, password),
  register: (email, password) => credentials('/api/v1/auth/register', email, password),
  logout: () => apiFetch('/api/v1/auth/logout', { method: 'POST' }),
  reference: () => apiFetch('/api/v1/reference'),
  list: () => apiFetch('/api/v1/assessments?limit=50'),
  get: (id) => apiFetch(`/api/v1/assessments/${id}`),
  remove: (id) => apiFetch(`/api/v1/assessments/${id}`, { method: 'DELETE' }),
  rerun: (id) => apiFetch(`/api/v1/assessments/${id}/rerun`, { method: 'POST' }),
  create: (files, lot) => {
    const form = new FormData();
    for (const file of files) form.append('photos', file, file.name);
    form.append('lot', JSON.stringify(lot));
    return apiFetch('/api/v1/assessments', { method: 'POST', body: form });
  },
};
