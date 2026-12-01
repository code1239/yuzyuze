export type Quality = { height: number; fps: number | null; vcodec: string | null; tbr_kbps: number }

export type Info = {
  title: string
  duration: number
  fps: number | null
  width: number | null
  height: number | null
  qualities: Quality[]
}

export type Card = {
  id: string
  label: string
  note: string
  w: number
  h: number
  total_s: number
  risk: boolean
  disabled: boolean
  frames: number
  lengths: number[]
  parts: { load_s: number; preprocess_s: number; generation_s: number; segments: number }
}

export type ClipResult = {
  job: string
  clip_url: string
  first_frame_url: string
  fps: number
  src_w: number
  src_h: number
  frames: number
  shortfall: number
  duration: number
  plan: number[]
  cards: Card[]
}

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { detail?: string }
    throw new Error(body.detail ?? res.statusText)
  }
  return (await res.json()) as T
}

const postJson = <T>(url: string, body: unknown) =>
  fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).then((r) => parse<T>(r))

const postFile = <T>(url: string, file: File) => {
  const fd = new FormData()
  fd.append('file', file)
  return fetch(url, { method: 'POST', body: fd }).then((r) => parse<T>(r))
}

export const getInfo = (url: string) =>
  fetch(`/api/info?url=${encodeURIComponent(url)}`).then((r) => parse<Info>(r))

export const clipFromUrl = (url: string, start: number, end: number, download_height: number) =>
  postJson<ClipResult>('/api/clip', { url, start, end, download_height })

export const clipFromUpload = (source_id: string, start: number, end: number) =>
  postJson<ClipResult>('/api/clip', { source_id, start, end, download_height: 480 })

export const uploadVideo = (file: File) => postFile<{ source_id: string }>('/api/upload-video', file)

export const uploadPhoto = (file: File) => postFile<{ url: string }>('/api/upload-photo', file)

export const revealPath = (path: string) => postJson<{ ok: boolean }>('/api/reveal', { path })

export type RunState = {
  id: string
  job: string
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled'
  stage: string
  segment: number
  segments: number
  step: number
  steps: number
  percent: number
  elapsed_s: number
  remaining_s: number | null
  est_total_s: number
  quality: string
  error: string | null
  error_code: string | null
  result_url: string | null
  upscaled_url: string | null
}

export type RunBody = {
  job: string
  photo_url: string
  prompt: string
  pos: [number, number][]
  neg: [number, number][]
  quality: string
  model: string
  seed?: number | null
  upscale: string
}

export const maskPreview = (job: string, pos: [number, number][], neg: [number, number][]) =>
  postJson<{ url: string }>('/api/mask-preview', { job, pos, neg })

export const startRun = (body: RunBody) => postJson<{ run_id: string }>('/api/run', body)

export const cancelRun = (id: string) => postJson<{ ok: boolean }>(`/api/cancel/${id}`, {})
