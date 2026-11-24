// Thin fetch wrapper: JSON in, JSON out, readable Error messages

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
    if (res.status === 429) throw new Error('Rate limit reached. Try again shortly.');
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(describe(err.detail));
  }
  if (res.status === 204) return null;
  return res.json();
}

export const api = {
  reference: () => apiFetch('/api/v1/reference'),
  list: () => apiFetch('/api/v1/assessments?limit=50'),
  get: (id) => apiFetch(`/api/v1/assessments/${id}`),
  create: (files, lot) => {
    const form = new FormData();
    for (const file of files) form.append('photos', file, file.name);
    form.append('lot', JSON.stringify(lot));
    return apiFetch('/api/v1/assessments', { method: 'POST', body: form });
  },
};
