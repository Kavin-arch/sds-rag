const API_BASE = import.meta.env.VITE_API_URL ?? '/api'

export interface SdsDocument {
  filename: string
  sections: number
}

export interface Source {
  source_id: string
  document: string
  section: number
  title: string
  page_start: number
  page_end: number
  text: string
  similarity?: number | null
  lexical_score?: number
  fused_score?: number
}

export interface ChatResponse {
  answer: string
  sources: Source[]
  retrieval?: { mode: string; provider?: string; candidates: number; query_transform_ms?: number; retrieval_ms?: number; generation_ms?: number; latency_ms?: number; reranking: string }
}

export type ChatProvider = 'gemini' | 'qwen' | 'qwen3_235b' | 'deepseek_r1'

export interface User { id: number; email: string }

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, credentials: 'include' })
  } catch {
    throw new Error('Could not reach the SDS service. Start the backend and try again.')
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = body?.detail
    const message = typeof detail === 'string'
      ? detail
      : Array.isArray(detail)
        ? detail.map((item: { msg?: string }) => item.msg).filter(Boolean).join(' ')
        : `Request failed (${response.status})`
    throw new Error(message)
  }
  return response.json() as Promise<T>
}

export const api = {
  me: () => request<User>('/auth/me'),
  login: (email: string, password: string) => request<User>('/auth/login', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ email, password }),
  }),
  register: (email: string, password: string) => request<User>('/auth/register', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ email, password }),
  }),
  logout: () => request<{ ok: boolean }>('/auth/logout', { method: 'POST' }),
  health: () => request<{ status: string; chunks_stored: number }>('/'),
  documents: () => request<{ documents: SdsDocument[]; total_sections: number }>('/documents'),
  chat: (question: string, documents?: string[], mode = 'hybrid', deep = false, provider: ChatProvider = 'gemini') => {
    return request<ChatResponse>('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, documents, mode, deep, provider }),
    })
  },
  upload: (file: File) => {
    const body = new FormData()
    body.append('file', file)
    return request<{ filename: string; sections_found: number; message: string }>('/upload', {
      method: 'POST', body,
    })
  },
  removeDocument: (filename: string) => request<{ filename: string; deleted_passages: number }>(`/documents/${encodeURIComponent(filename)}`, { method: 'DELETE' }),
  reindexDocument: (filename: string) => request<{ filename: string; passages_indexed: number }>(`/documents/${encodeURIComponent(filename)}/reindex`, { method: 'POST' }),
  documentUrl: (filename: string) => `${API_BASE}/documents/${encodeURIComponent(filename)}/file`,
}
