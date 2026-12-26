import { Download, Maximize, Minus, Plus, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState, type PointerEvent } from "react";

import type { PersonalNoteAttachment } from "./api/types";
import "./styles/note-camera.css";

type Point = { x: number; y: number };
type View = Point & { scale: number };
const initial: View = { x: 0, y: 0, scale: 1 };
const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);
const middle = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(n, max));

export function NotePhotoMarker({ file, onSave, onClose, onDelete }: {
  file: PersonalNoteAttachment;
  onSave: (point: Point | null) => Promise<void>;
  onClose: () => void;
  onDelete: () => Promise<void>;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [point, setPoint] = useState<Point | null>(file.mark);
  const [view, setView] = useState(initial);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const fingers = useRef(new Map<number, Point>());
  const tap = useRef<Point | null>(null);
  const draggingMark = useRef(false);
  const changed = point?.x !== file.mark?.x || point?.y !== file.mark?.y;
  const preview = `/api/v1/personal-note/attachments/${encodeURIComponent(file.id)}/preview`;
  const fit = () => {
    const el = frame.current, img = image.current;
    if (!el || !img?.naturalWidth) return;
    const ratio = Math.min(el.clientWidth / img.naturalWidth, el.clientHeight / img.naturalHeight);
    setSize({ w: img.naturalWidth * ratio, h: img.naturalHeight * ratio });
    setView(initial);
  };
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    const observer = new ResizeObserver(fit);
    observer.observe(frame.current!);
    return () => { observer.disconnect(); el.close(); };
  }, []);

  const local = (event: { clientX: number; clientY: number }) => {
    const bounds = frame.current!.getBoundingClientRect();
    return { x: event.clientX - bounds.left - bounds.width / 2, y: event.clientY - bounds.top - bounds.height / 2 };
  };
  const markAt = ({ x, y }: Point) => {
    const u = (x - view.x) / (size.w * view.scale) + .5;
    const v = (y - view.y) / (size.h * view.scale) + .5;
    if (u >= 0 && u <= 1 && v >= 0 && v <= 1) setPoint({ x: u, y: v });
  };
  // Координаты метки относятся ко всему кадру и не меняются при увеличении и сдвиге.
  const marker = point && {
    x: view.x + (point.x - .5) * size.w * view.scale,
    y: view.y + (point.y - .5) * size.h * view.scale,
  };
  const zoom = (factor: number, from = marker ?? initial, to: Point = from) => {
    setView(current => {
      const scale = clamp(current.scale * factor, 1, 24);
      const move = (axis: "x" | "y", length: number) => {
        const limit = length * (scale - 1) / 2;
        return clamp(to[axis] + (current[axis] - from[axis]) * scale / current.scale, -limit, limit);
      };
      return { x: move("x", size.w), y: move("y", size.h), scale };
    });
  };
  const down = (event: PointerEvent<HTMLDivElement>) => {
    if (busy || !size.w || event.button !== 0) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const pos = local(event);
    fingers.current.set(event.pointerId, pos);
    tap.current = fingers.current.size === 1 ? pos : null;
    draggingMark.current = !!(tap.current && marker && distance(pos, marker) < 17);
  };
  const move = (event: PointerEvent<HTMLDivElement>) => {
    const old = fingers.current.get(event.pointerId);
    if (!old) return;
    const pos = local(event);
    fingers.current.set(event.pointerId, pos);
    if (tap.current && distance(pos, tap.current) < 4) return;
    tap.current = null;
    const other = [...fingers.current].find(([id]) => id !== event.pointerId)?.[1];
    if (other) zoom(distance(pos, other) / Math.max(1, distance(old, other)), middle(old, other), middle(pos, other));
    else if (draggingMark.current) markAt(pos);
    else zoom(1, old, pos);
  };
  const up = (event: PointerEvent<HTMLDivElement>) => {
    if (!fingers.current.delete(event.pointerId)) return;
    if (tap.current && event.type === "pointerup") markAt(local(event));
    tap.current = null;
    draggingMark.current = false;
  };
  const close = () => {
    if (!busy && (!changed || window.confirm("Выйти без сохранения метки?"))) onClose();
  };
  const save = async () => {
    if (busy) return;
    setBusy(true);
    try { await onSave(point); }
    catch { setError("Не удалось сохранить метку. Проверьте соединение и повторите."); }
    finally { setBusy(false); }
  };
  return <dialog className="note-capture note-marker ym-hide-content" aria-label="Метка на фото" ref={dialog}
    onCancel={event => { event.preventDefault(); close(); }}>
    <header>
      <h2>{/^\d+_\d+(?:\.[^.]+)?$/.test(file.original_name) ? file.original_name : "Метка на фото"}</h2>
      <a className="secondary icon-button" href={file.download_url} aria-label="Скачать оригинал" title="Скачать оригинал"
        download={file.original_name}><Download size={18} /></a>
      {file.mark && !changed && <a className="secondary" href={preview + "?presentation=true"}
        download={file.original_name.replace(/\.[^.]*$/, "") + ".png"}>С меткой</a>}
      <button className="danger icon-button" type="button" aria-label="Удалить фото" title="Удалить фото" disabled={busy}
        onClick={async () => {
          setBusy(true);
          try { await onDelete(); } finally { setBusy(false); }
        }}><Trash2 size={18} /></button>
      <button className="ghost icon-button" type="button" aria-label="Закрыть метку" onClick={close} disabled={busy}><X /></button>
    </header>
    <div className="note-marker-image" ref={frame} onPointerDown={down} onPointerMove={move}
      onPointerUp={up} onPointerCancel={up} onLostPointerCapture={up}
      onWheel={event => { zoom(event.deltaY < 0 ? 1.25 : .8, local(event)); }}>
      <img ref={image} alt="Фотография для установки метки" draggable={false} onLoad={fit}
        onError={() => setError("Не удалось открыть фото. Проверьте формат и соединение.")}
        src={preview}
        style={{ width: size.w, height: size.h, transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }} />
      {marker && <span className="note-marker-ring" style={{ transform: `translate(${marker.x}px, ${marker.y}px)` }} />}
      {!size.w && !error && <span>Загрузка фото…</span>}
    </div>
    <div className="note-marker-tools">
      <button type="button" aria-label="Отдалить" className="secondary icon-button" disabled={view.scale <= 1} onClick={() => zoom(.5)}><Minus /></button>
      <span>{Math.round(view.scale * 10) / 10}×</span>
      <button type="button" aria-label="Приблизить" className="secondary icon-button" disabled={view.scale >= 24} onClick={() => zoom(2)}><Plus /></button>
      <button type="button" aria-label="Вписать фото" className="secondary icon-button" onClick={() => setView(initial)}><Maximize size={18} /></button>
      <button type="button" className="secondary" disabled={!point || busy} onClick={() => setPoint(null)}>Убрать метку</button>
    </div>
    {error && <p role="alert">{error}</p>}
    <footer>
      <button type="button" className="primary" disabled={!changed || busy} onClick={() => void save()}>
        {busy ? "Сохранение…" : point ? "Сохранить метку" : "Сохранить без метки"}
      </button>
      <small>Разведите пальцы для увеличения. Коснитесь нужной точки или перетащите метку. Оригинал уже сохранён.</small>
    </footer>
  </dialog>;
}
