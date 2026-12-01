import type { MouseEvent, ReactElement } from 'react'

export type Pt = [number, number] // normalized 0..1 in the image

type Props = {
  src: string
  overlay?: string | null
  pos: Pt[]
  neg: Pt[]
  onChange: (pos: Pt[], neg: Pt[]) => void
}

const toPoint = (e: MouseEvent<HTMLDivElement>): Pt => {
  const r = e.currentTarget.getBoundingClientRect()
  const x = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width))
  const y = Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))
  return [Number(x.toFixed(4)), Number(y.toFixed(4))]
}

export default function PointEditor({ src, overlay, pos, neg, onChange }: Props): ReactElement {
  const add = (e: MouseEvent<HTMLDivElement>, positive: boolean) => {
    e.preventDefault()
    const p = toPoint(e)
    if (positive) onChange([...pos, p], neg)
    else onChange(pos, [...neg, p])
  }

  const remove = (e: MouseEvent, kind: 'pos' | 'neg', i: number) => {
    e.preventDefault()
    e.stopPropagation()
    if (kind === 'pos') onChange(pos.filter((_, j) => j !== i), neg)
    else onChange(pos, neg.filter((_, j) => j !== i))
  }

  const marker = (p: Pt, kind: 'pos' | 'neg', i: number) => (
    <span
      key={`${kind}${i}`}
      className={`pt ${kind}`}
      style={{ left: `${p[0] * 100}%`, top: `${p[1] * 100}%` }}
      title="Silmek için tıkla"
      onClick={(e) => remove(e, kind, i)}
      onContextMenu={(e) => remove(e, kind, i)}
    />
  )

  return (
    <div>
      <div
        className="pe"
        onClick={(e) => add(e, true)}
        onContextMenu={(e) => add(e, false)}
      >
        <img src={src} alt="ilk kare" draggable={false} />
        {overlay && <img className="pe-overlay" src={overlay} alt="maske" draggable={false} />}
        {pos.map((p, i) => marker(p, 'pos', i))}
        {neg.map((p, i) => marker(p, 'neg', i))}
      </div>
      <p className="muted" style={{ marginTop: 6 }}>
        <b className="ok">Sol tık</b>: değiştirilecek kişi (yeşil) · <b className="bad">Sağ tık</b>: arka plan (kırmızı) ·
        Noktaya tıklayınca silinir
      </p>
    </div>
  )
}
