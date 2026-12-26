import { Download, Maximize, Minus, Plus, Trash2, X } from "lucide-react";
import { useEffect, useEffectEvent, useRef, useState, type PointerEvent } from "react";

import type { PersonalNoteAttachment } from "./api/types";
import { focusMark, insetFrame } from "./utils/noteInset";
import "./styles/note-camera.css";

type Point = { x: number; y: number };
type View = Point & { scale: number; adjusted?: boolean };
const initial: View = { x: 0, y: 0, scale: 1 };
const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);
const middle = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(n, max));

export function NotePhotoMarker({ file, onSave, onClose, onDelete }: {
  file: PersonalNoteAttachment;
  onSave: (point: PersonalNoteAttachment["mark"], preview: boolean) => Promise<void>;
  onClose: () => void;
  onDelete: () => Promise<void>;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const previousWidth = useRef(0);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [point, setPoint] = useState<Point | null>(file.mark);
  const [view, setView] = useState(initial);
  const [assembled, setAssembled] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const fingers = useRef(new Map<number, Point>());
  const tap = useRef<Point | null>(null);
  const draggingMark = useRef(false);
  const changed = point?.x !== file.mark?.x || point?.y !== file.mark?.y;
  const preview = `/api/v1/personal-note/attachments/${encodeURIComponent(file.id)}/preview`;
  const sheet = preview + "?presentation=true";
  const savedZoom = file.mark?.inset_zoom ?? 2;
  const insetZoom = view.adjusted ? Math.round(view.scale * 100) / 100 : savedZoom;
  const crop = !assembled && point && size.w ? insetFrame(size, view, point, insetZoom) : null;
  const fit = () => {
    const el = frame.current, img = image.current;
    if (!el || !img?.naturalWidth || !el.clientWidth || !el.clientHeight) return;
    const ratio = Math.min(el.clientWidth / img.naturalWidth, el.clientHeight / img.naturalHeight);
    const w = img.naturalWidth * ratio;
    const factor = previousWidth.current ? w / previousWidth.current : 1;
    previousWidth.current = w;
    const next = { w, h: img.naturalHeight * ratio };
    setSize(next);
    if (factor !== 1) setView(current => point && !assembled
      ? { ...current, ...focusMark(next, point, current.scale) }
      : { ...current, x: current.x * factor, y: current.y * factor });
  };
  const resize = useEffectEvent(fit);
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    const observer = new ResizeObserver(() => resize());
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
  const marker = !assembled && point && {
    x: view.x + (point.x - .5) * size.w * view.scale,
    y: view.y + (point.y - .5) * size.h * view.scale,
  };
  const zoom = (factor: number, from?: Point, to = from) => {
    if (busy || !size.w) return;
    setView(current => {
      const scale = clamp(current.scale * factor, 1, 24);
      if (!from && point && !assembled) return { ...focusMark(size, point, scale), adjusted: true };
      const start = from ?? initial, end = to ?? start;
      const move = (axis: "x" | "y", length: number) => {
        const limit = length * (scale - 1) / 2;
        return clamp(end[axis] + (current[axis] - start[axis]) * scale / current.scale, -limit, limit);
      };
      return { x: move("x", size.w), y: move("y", size.h), scale, adjusted: current.adjusted || factor !== 1 };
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
    if (!assembled && tap.current && event.type === "pointerup") markAt(local(event));
    tap.current = null;
    draggingMark.current = false;
  };
  const close = () => {
    if (!busy && (!changed || window.confirm("Выйти без сохранения метки?"))) onClose();
  };
  const showSheet = (show: boolean) => {
    fingers.current.clear();
    tap.current = null;
    previousWidth.current = 0;
    setError("");
    setView(initial);
    setSize({ w: 0, h: 0 });
    setAssembled(show);
  };
  const save = async (assemble: boolean) => {
    if (busy) return;
    setBusy(true);
    try {
      if (changed || (assemble && savedZoom !== insetZoom)) {
        await onSave(point && { ...point, inset_zoom: assemble ? insetZoom : savedZoom }, assemble);
      }
      if (assemble) showSheet(true);
    }
    catch { setError("Не удалось сохранить метку. Проверьте соединение и повторите."); }
    finally { setBusy(false); }
  };
  return <dialog className="note-capture note-marker ym-hide-content" aria-label="Метка на фото" ref={dialog}
    onCancel={event => { event.preventDefault(); close(); }}>
    <header>
      <h2>{/^\d+_\d+(?:\.[^.]+)?$/.test(file.original_name) ? file.original_name : "Метка на фото"}</h2>
      <a className="secondary icon-button" href={file.download_url} aria-label="Скачать оригинал" title="Скачать оригинал"
        download={file.original_name}><Download size={18} /></a>
      {file.mark && !changed && (assembled || savedZoom === insetZoom) && <a className="secondary" href={sheet} title="Скачать сохранённую сноску"
        download={file.original_name.replace(/\.[^.]*$/, "") + ".png"}>Сноска ↓</a>}
      <button className="danger icon-button" type="button" aria-label="Удалить фото" title="Удалить фото" disabled={busy}
        onClick={async () => {
          setBusy(true);
          try { await onDelete(); } finally { setBusy(false); }
        }}><Trash2 size={18} /></button>
      <button className="ghost icon-button" type="button" aria-label="Закрыть метку" onClick={close} disabled={busy}><X /></button>
    </header>
    <div className={`note-marker-image${assembled ? " assembled" : ""}`} ref={frame} onPointerDown={down} onPointerMove={move}
      onPointerUp={up} onPointerCancel={up} onLostPointerCapture={up}
      onWheel={event => { zoom(event.deltaY < 0 ? 1.25 : .8, local(event)); }}>
      <img key={assembled ? "sheet" : "photo"} ref={image} alt={assembled ? "Готовое фото со сноской" : "Фотография для установки метки"}
        draggable={false} onLoad={fit}
        onError={() => setError("Не удалось открыть фото. Проверьте формат и соединение.")}
        src={assembled ? sheet : preview}
        style={{ width: size.w, height: size.h, transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }} />
      {crop && <span className="note-inset-frame" style={{
        width: crop.side, height: crop.side, transform: `translate(${crop.x}px, ${crop.y}px)`,
      }} />}
      {marker && <span className="note-marker-ring" style={{ transform: `translate(${marker.x}px, ${marker.y}px)` }} />}
      {crop && point && <button type="button" className="note-inset-zoom" disabled={busy}
        style={crop.x + crop.side / 2 > 0 ? { left: 8, right: "auto" } : undefined}
        aria-label="Приблизить область сноски" title="Показать выбранный фрагмент"
        onPointerDown={event => event.stopPropagation()}
        onClick={() => setView({ ...focusMark(size, point, insetZoom), adjusted: true })}>
        Сноска {insetZoom.toLocaleString("ru-RU")}×
      </button>}
      {!size.w && !error && <span>Загрузка фото…</span>}
    </div>
    <div className="note-marker-tools">
      <button type="button" aria-label="Отдалить" className="secondary icon-button" disabled={view.scale <= 1} onClick={() => zoom(.5)}><Minus /></button>
      <span>{view.scale.toLocaleString("ru-RU", { maximumFractionDigits: 2 })}×</span>
      <button type="button" aria-label="Приблизить" className="secondary icon-button" disabled={view.scale >= 24} onClick={() => zoom(2)}><Plus /></button>
      <button type="button" aria-label="Вписать фото" className="secondary icon-button" onClick={() => setView(initial)}><Maximize size={18} /></button>
      {!assembled && <button type="button" className="secondary" disabled={!point || busy} onClick={() => setPoint(null)}>Убрать метку</button>}
    </div>
    {error && <p role="alert">{error}</p>}
    <footer>
      {assembled ? <>
        <div className="note-shot-actions">
          <button type="button" className="secondary" onClick={() => showSheet(false)}>Изменить</button>
          <button type="button" className="primary" onClick={close}>Готово</button>
        </div>
        <small role="status">Сноска {savedZoom.toLocaleString("ru-RU")}× сохранена. Оригинал остался без изменений.</small>
      </> : <>
        <div className="note-shot-actions">
          <button type="button" className={point ? "secondary" : "primary"} disabled={busy || (!changed && Boolean(point))}
            onClick={() => changed ? void save(false) : close()}>
            {busy ? "Сохранение…" : point ? "Сохранить метку" : "Сохранить без метки"}
          </button>
          {point && <button type="button" className="primary" disabled={busy || !size.w} onClick={() => void save(true)}>
            Собрать как сноску
          </button>}
        </div>
        <small>{point ? "Приблизьте фото. В сноску попадёт фрагмент в рамке. Сборка сохранит выбранный масштаб."
          : "Коснитесь нужной точки. Чтобы приблизить фото, разведите пальцы."}</small>
      </>}
    </footer>
  </dialog>;
}
