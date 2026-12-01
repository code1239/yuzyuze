import { useEffect, useMemo, useState } from 'react'
import type { ReactElement } from 'react'
import {
  cancelRun,
  clipFromUpload,
  clipFromUrl,
  getInfo,
  maskPreview,
  revealPath,
  startRun,
  uploadPhoto,
  uploadVideo,
} from './api'
import type { Card, ClipResult, Info, Quality, RunState } from './api'
import PointEditor from './PointEditor'
import type { Pt } from './PointEditor'
import './index.css'

const DEFAULT_POS: Pt[] = [[0.5, 0.45]]
const DEFAULT_NEG: Pt[] = [[0.06, 0.08], [0.94, 0.08]]

const clock = (s: number | null | undefined) => {
  if (s === null || s === undefined) return '—'
  const t = Math.max(0, Math.round(s))
  const m = Math.floor(t / 60)
  return m >= 1 ? `${m} dk ${t % 60} sn` : `${t} sn`
}

const fmtTime = (s: number) => {
  const m = Math.floor(s / 60)
  const sec = (s % 60).toFixed(1).padStart(4, '0')
  return `${m}:${sec}`
}

const parseTime = (t: string): number | null => {
  const m = t.trim().match(/^(\d+):(\d{1,2}(?:\.\d+)?)$/)
  if (m) return Number(m[1]) * 60 + Number(m[2])
  const n = Number(t)
  return t.trim() !== '' && Number.isFinite(n) ? n : null
}

const videoIdOf = (url: string): string | null => {
  const m = url.match(/(?:v=|youtu\.be\/|shorts\/)([\w-]{11})/)
  return m ? m[1] : null
}

const minutes = (s: number) => {
  const m = Math.round(s / 60)
  return m < 1 ? '< 1 dk' : `~${m} dk`
}

// Minimal player facade: tracks the current time reported by the YouTube IFrame API via postMessage.
type Player = { getCurrentTime: () => number }

function makePlayer(frame: HTMLIFrameElement): Player {
  let t = 0
  window.addEventListener('message', (ev: MessageEvent) => {
    if (ev.source !== frame.contentWindow || typeof ev.data !== 'string') return
    try {
      const d = JSON.parse(ev.data)
      if (d.info && typeof d.info.currentTime === 'number') t = d.info.currentTime
    } catch {
      /* non-JSON messages are ignored */
    }
  })
  frame.contentWindow?.postMessage(JSON.stringify({ event: 'listening' }), '*')
  return { getCurrentTime: () => t }
}

function YouTubeFrame({ videoId, onReady }: { videoId: string; onReady: (p: Player) => void }) {
  return (
    <div style={{ aspectRatio: '16 / 9', marginTop: 10 }}>
      <iframe
        title="youtube"
        width="100%"
        height="100%"
        src={`https://www.youtube.com/embed/${videoId}?enablejsapi=1`}
        allow="accelerometer; autoplay; encrypted-media; gyroscope; picture-in-picture"
        onLoad={(e) => onReady(makePlayer(e.currentTarget))}
        style={{ border: 0, borderRadius: 8 }}
      />
    </div>
  )
}

export default function App(): ReactElement {
  // step 1: clip
  const [url, setUrl] = useState('')
  const [info, setInfo] = useState<Info | null>(null)
  const [dlHeight, setDlHeight] = useState<number>(480)
  const [startTxt, setStartTxt] = useState('0:00')
  const [endTxt, setEndTxt] = useState('0:10')
  const [player, setPlayer] = useState<Player | null>(null)
  const [uploadId, setUploadId] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [clip, setClip] = useState<ClipResult | null>(null)

  // step 2: character
  const [photoUrl, setPhotoUrl] = useState<string | null>(() => localStorage.getItem('photoUrl'))
  const [prompt, setPrompt] = useState<string>(() => localStorage.getItem('prompt') ?? 'a person')

  // step 3: output
  const [cardId, setCardId] = useState<string>('480p')
  const [upscale, setUpscale] = useState<'none' | '720p' | '1080p'>('none')
  const [model, setModel] = useState<string>(() => localStorage.getItem('model') ?? 'fp8')

  // step 4: person points + mask
  const [pos, setPos] = useState<Pt[]>(DEFAULT_POS)
  const [neg, setNeg] = useState<Pt[]>(DEFAULT_NEG)
  const [maskUrl, setMaskUrl] = useState<string | null>(null)
  const [maskBusy, setMaskBusy] = useState(false)

  // step 5: run
  const [runId, setRunId] = useState<string | null>(null)
  const [run, setRun] = useState<RunState | null>(null)
  const running = run?.status === 'queued' || run?.status === 'running'

  useEffect(() => {
    if (!runId) return
    const es = new EventSource(`/api/events/${runId}`)
    es.onmessage = (e) => {
      const s = JSON.parse(e.data) as RunState
      setRun(s)
      if (s.status === 'done' || s.status === 'error' || s.status === 'cancelled') es.close()
    }
    es.onerror = () => es.close()
    return () => es.close()
  }, [runId])

  const videoId = useMemo(() => videoIdOf(url), [url])
  const start = parseTime(startTxt)
  const end = parseTime(endTxt)
  const rangeOk = start !== null && end !== null && end > start
  const chosenCard: Card | undefined = clip?.cards.find((c) => c.id === cardId && !c.disabled)

  async function loadInfo() {
    setError(null)
    setInfo(null)
    setClip(null)
    setUploadId(null)
    setBusy('Video bilgisi alınıyor…')
    try {
      const i = await getInfo(url.trim())
      setInfo(i)
      const pick = i.qualities.find((q: Quality) => q.height <= 480) ?? i.qualities[i.qualities.length - 1]
      if (pick) setDlHeight(pick.height)
      setStartTxt('0:00')
      setEndTxt(fmtTime(Math.min(10, i.duration)))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  async function onUpload(file: File) {
    setError(null)
    setBusy('Video yükleniyor…')
    try {
      const r = await uploadVideo(file)
      setUploadId(r.source_id)
      setInfo(null)
      setStartTxt('0')
      setEndTxt('10')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  async function makeClip() {
    if (start === null || end === null || !rangeOk) {
      setError('Başlangıç ve bitiş geçerli olmalı (bitiş başlangıçtan sonra).')
      return
    }
    setError(null)
    setClip(null)
    setBusy('Kırpılıyor ve indiriliyor… (uzun aralıkta birkaç dakika sürebilir)')
    try {
      const r = uploadId
        ? await clipFromUpload(uploadId, start, end)
        : await clipFromUrl(url.trim(), start, end, dlHeight)
      setClip(r)
      setCardId(r.cards.find((c) => c.id === '480p' && !c.disabled)?.id ?? r.cards[0]?.id ?? '480p')
      setPos(DEFAULT_POS)
      setNeg(DEFAULT_NEG)
      setMaskUrl(null)
      setRun(null)
      setRunId(null)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  async function doMask() {
    if (!clip) return
    setError(null)
    setMaskBusy(true)
    try {
      const r = await maskPreview(clip.job, pos, neg)
      setMaskUrl(`${r.url}?t=${Date.now()}`)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setMaskBusy(false)
    }
  }

  async function doRun(newSeed = false) {
    if (!clip || !photoUrl || !chosenCard) return
    setError(null)
    try {
      const r = await startRun({
        job: clip.job,
        photo_url: photoUrl,
        prompt,
        pos,
        neg,
        quality: chosenCard.id,
        model,
        seed: newSeed ? null : undefined,
        upscale,
      })
      setRun(null)
      setRunId(r.run_id)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function onPhoto(file: File) {
    setError(null)
    try {
      const r = await uploadPhoto(file)
      setPhotoUrl(r.url)
      localStorage.setItem('photoUrl', r.url)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  return (
    <main>
      <h1>Yüz Yüze</h1>

      <section>
        <h2>1 · Video: kırp ve indir</h2>
        <div className="row">
          <input
            type="text"
            placeholder="YouTube linki"
            value={url}
            onChange={(e) => {
              setUrl(e.target.value)
              setUploadId(null)
            }}
          />
          <button onClick={loadInfo} disabled={!url.trim() || !!busy}>Bilgi al</button>
          <label className="muted">
            veya dosya:{' '}
            <input type="file" accept="video/*" onChange={(e) => e.target.files?.[0] && onUpload(e.target.files[0])} />
          </label>
        </div>
        {uploadId && <p className="muted">Yerel video yüklendi. Başlangıç ve bitişi saniye olarak gir.</p>}

        {info && (
          <>
            <p className="muted">
              {info.title} · {fmtTime(info.duration)} · {info.fps ?? '?'} fps
            </p>
            {videoId && <YouTubeFrame videoId={videoId} onReady={setPlayer} />}
            <div className="row" style={{ marginTop: 10 }}>
              <span className="muted">İndirme kalitesi:</span>
              {info.qualities.map((q) => (
                <button
                  key={q.height}
                  className={dlHeight === q.height ? 'selected' : ''}
                  onClick={() => setDlHeight(q.height)}
                >
                  {q.height}p{q.fps ? ` · ${Math.round(q.fps)} fps` : ''}
                </button>
              ))}
            </div>
          </>
        )}

        <div className="row" style={{ marginTop: 10 }}>
          <label>
            Başlangıç{' '}
            <input type="text" value={startTxt} onChange={(e) => setStartTxt(e.target.value)} style={{ width: 90 }} />
          </label>
          <button disabled={!player} onClick={() => player && setStartTxt(fmtTime(player.getCurrentTime()))}>
            Başlangıç = şu an
          </button>
          <label>
            Bitiş{' '}
            <input type="text" value={endTxt} onChange={(e) => setEndTxt(e.target.value)} style={{ width: 90 }} />
          </label>
          <button disabled={!player} onClick={() => player && setEndTxt(fmtTime(player.getCurrentTime()))}>
            Bitiş = şu an
          </button>
          <span className="muted">{rangeOk && end !== null && start !== null ? `Seçilen: ${(end - start).toFixed(1)} sn` : 'Aralık geçersiz'}</span>
        </div>

        <div className="row" style={{ marginTop: 10 }}>
          <button className="primary" disabled={!rangeOk || (!uploadId && !info) || !!busy} onClick={makeClip}>
            Bu aralığı indir ve kırp
          </button>
          {busy && <span className="muted">{busy}</span>}
        </div>
        {error && <p className="err">{error}</p>}
      </section>

      {clip && (
        <div className="split">
          <section>
            <h2>2 · Karakter</h2>
            <label className="muted">Karakter fotoğrafı (bu kişi videodaki adamın yerine gelir)</label>
            <input type="file" accept="image/*" onChange={(e) => e.target.files?.[0] && onPhoto(e.target.files[0])} />
            {photoUrl && <img className="preview" src={photoUrl} alt="karakter" style={{ marginTop: 8 }} />}
            <label className="muted" style={{ display: 'block', marginTop: 10 }}>
              Sahne açıklaması (kısa, İngilizce)
            </label>
            <textarea
              rows={2}
              value={prompt}
              onChange={(e) => {
                setPrompt(e.target.value)
                localStorage.setItem('prompt', e.target.value)
              }}
            />
          </section>

          <section>
            <h2>Kırpılmış klip</h2>
            <video src={clip.clip_url} controls />
            <p className="muted">
              {clip.frames} kare · {clip.fps} fps · {clip.duration} sn
              {clip.shortfall > 0 && ` · ${clip.shortfall} kare üretim için kesildi`}
            </p>
            <p className="muted">Bölümler: {clip.plan.join(' + ')} kare</p>
            <button onClick={() => revealPath(clip.clip_url)}>Klasörde göster</button>
          </section>
        </div>
      )}

      {clip && (
        <section>
          <h2>3 · Kişiyi işaretle</h2>
          <PointEditor
            src={clip.first_frame_url}
            overlay={maskUrl}
            pos={pos}
            neg={neg}
            onChange={(p, n) => {
              setPos(p)
              setNeg(n)
              setMaskUrl(null)
            }}
          />
          <div className="row" style={{ marginTop: 8 }}>
            <button onClick={doMask} disabled={maskBusy || pos.length === 0 || running}>
              {maskBusy ? 'Maske hesaplanıyor…' : 'Maskeyi önizle'}
            </button>
            <button
              onClick={() => {
                setPos([])
                setNeg([])
                setMaskUrl(null)
              }}
            >
              Temizle
            </button>
            {maskUrl && <span className="muted">Siyah bölge değiştirilecek kişi. Kişinin tamamı siyahsa doğru.</span>}
          </div>
        </section>
      )}

      {clip && (
        <section>
          <h2>4 · Çıktı kalitesi</h2>
          <div className="grid">
            {clip.cards.map((c) => (
              <button
                key={c.id}
                className={`card ${cardId === c.id ? 'selected' : ''}`}
                disabled={c.disabled}
                onClick={() => setCardId(c.id)}
              >
                <strong>{c.label}</strong>
                <span className="muted">
                  {c.w}×{c.h}
                </span>
                <span>
                  Tahmini süre: <strong>{minutes(c.total_s)}</strong>
                </span>
                <span className="muted">
                  {c.parts.segments} bölüm · {c.frames} kare
                </span>
                {c.risk && <span className="badge warn">VRAM sınırda</span>}
                {c.note && <span className="muted">{c.note}</span>}
              </button>
            ))}
          </div>

          <div className="row" style={{ marginTop: 12 }}>
            <label className="muted">Sonucu büyüt:</label>
            <select value={upscale} onChange={(e) => setUpscale(e.target.value as typeof upscale)}>
              <option value="none">yok</option>
              <option value="720p">720p</option>
              <option value="1080p">1080p</option>
            </select>
            <label className="muted">Model:</label>
            <select
              value={model}
              onChange={(e) => {
                setModel(e.target.value)
                localStorage.setItem('model', e.target.value)
              }}
            >
              <option value="fp8">fp8 (önerilen, en hızlı)</option>
              <option value="fp8_fast">fp8 fast (~%19 yavaş)</option>
              <option value="gguf">GGUF Q4 (az VRAM, ~%19 yavaş)</option>
              <option value="gguf_q3">GGUF Q3 (en az VRAM)</option>
            </select>
          </div>

          <div className="row" style={{ marginTop: 12 }}>
            <button
              className="primary"
              disabled={!photoUrl || pos.length === 0 || !chosenCard || running}
              onClick={() => doRun()}
            >
              Üret {chosenCard ? `(${chosenCard.label.split(' · ')[0]} · ${minutes(chosenCard.total_s)})` : ''}
            </button>
            {!photoUrl && <span className="muted">Önce karakter fotoğrafını seç.</span>}
            {photoUrl && pos.length === 0 && <span className="muted">Kişinin üstüne en az bir yeşil nokta koy.</span>}
          </div>
        </section>
      )}

      {run && (
        <section>
          <h2>5 · Üretim</h2>
          <p>
            <strong>{run.stage}</strong>
          </p>
          <div className="bar">
            <div style={{ width: `${Math.round(run.percent * 100)}%` }} />
          </div>
          <p className="muted" style={{ marginTop: 6 }}>
            %{Math.round(run.percent * 100)} · geçen {clock(run.elapsed_s)} · kalan ~{clock(run.remaining_s)} · tahmini toplam{' '}
            {clock(run.est_total_s)}
          </p>
          {running && <button onClick={() => cancelRun(run.id)}>Durdur</button>}

          {run.status === 'error' && (
            <div>
              <p className="err">{run.error}</p>
              {run.error_code === 'oom' && (
                <div className="row">
                  <span className="muted">VRAM yetmedi. Şunlardan birini dene:</span>
                  <button
                    onClick={() => {
                      const order = ['368p', '480p', '576p', '720p']
                      const i = order.indexOf(run.quality)
                      if (i > 0) setCardId(order[i - 1])
                    }}
                  >
                    Bir alt kalite
                  </button>
                  <button
                    onClick={() => {
                      setModel('gguf')
                      localStorage.setItem('model', 'gguf')
                    }}
                  >
                    GGUF Q4'e geç
                  </button>
                </div>
              )}
            </div>
          )}

          {run.status === 'done' && run.result_url && (
            <div style={{ marginTop: 10 }}>
              <video src={run.upscaled_url ?? run.result_url} controls autoPlay />
              <div className="row" style={{ marginTop: 8 }}>
                <button onClick={() => revealPath(run.upscaled_url ?? run.result_url!)}>Klasörde göster</button>
                <button onClick={() => doRun(true)}>Tekrar dene (yeni seed)</button>
                {run.upscaled_url && (
                  <a href={run.result_url} target="_blank" rel="noreferrer">
                    Büyütülmemiş hali
                  </a>
                )}
              </div>
            </div>
          )}
        </section>
      )}
    </main>
  )
}
