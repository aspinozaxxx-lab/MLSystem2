import { Camera, Crosshair, Download, FolderDown, Images, LoaderCircle, MapPin, MapPinPlus, Paperclip, Save, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { ApiError, apiDownload, apiDownloadGet, apiForm, apiJson, downloadBlob } from "./api/client";
import { NotePhotoMarker } from "./NotePhotoMarker";
import type { PersonalNoteAttachment, PersonalNoteInfo, PersonalNoteLocation, PersonalNoteLocationUpdate } from "./api/types";
import { formatFileSize } from "./utils/format";

const ENDPOINT = "/personal-note";
const locationQuery = (place?: PersonalNoteLocation) => place ? `?location_id=${encodeURIComponent(place.id)}` : "";
const archiveUrl = (place?: PersonalNoteLocation) => `/api/v1${ENDPOINT}/attachments/download${locationQuery(place)}`;
type Dialog = {
  Component: typeof import("./NoteCamera").NoteCamera;
  mode: "camera" | "location";
  place?: PersonalNoteLocation;
};
type Runner = <T>(operation: () => Promise<T>) => Promise<T | undefined>;

export function PersonalNotePage({ run, registerRouteGuard }: {
  run: Runner;
  registerRouteGuard: (guard: (() => boolean) | null) => void;
}) {
  const [note, setNote] = useState<PersonalNoteInfo | null>(null);
  const [draft, setDraft] = useState("");
  const [loadFailed, setLoadFailed] = useState(false);
  const [busy, setBusy] = useState("");
  const [fileProgress, setFileProgress] = useState("");
  const [dialog, setDialog] = useState<Dialog | null>(null);
  const [markFile, setMarkFile] = useState<PersonalNoteAttachment | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const gallery = useRef<HTMLInputElement>(null);
  const galleryPlace = useRef<PersonalNoteLocation | undefined>(undefined);
  const pending = useRef(false);
  const dirty = note !== null && draft !== note.content;

  useEffect(() => {
    let cancelled = false;
    void run(() => apiJson<PersonalNoteInfo>(ENDPOINT)).then(payload => {
      if (cancelled) return;
      if (!payload) { setLoadFailed(true); return; }
      setNote(payload);
      setDraft(payload.content);
    });
    return () => { cancelled = true; };
  }, [run]);

  useEffect(() => {
    registerRouteGuard(() => {
      if (pending.current) return false;
      if (dialog || markFile) {
        document.querySelector<HTMLDialogElement>(markFile ? ".note-marker" : ".note-capture")
          ?.dispatchEvent(new Event("cancel", { cancelable: true }));
        return false;
      }
      return !dirty || window.confirm("В заметке есть несохранённые изменения. Покинуть страницу?");
    });
    const beforeUnload = (event: BeforeUnloadEvent) => {
      if (!dirty && !pending.current && !dialog && !markFile) return;
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", beforeUnload);
    return () => {
      registerRouteGuard(null);
      window.removeEventListener("beforeunload", beforeUnload);
    };
  }, [dirty, dialog, markFile, registerRouteGuard]);

  const save = async () => {
    if (!note || !dirty || pending.current) return;
    pending.current = true;
    setBusy("save");
    try {
      const saved = await run(() => apiJson<PersonalNoteInfo>(ENDPOINT, {
        method: "PUT", body: { content: draft, expected_revision: note.revision },
      }));
      if (saved) setNote(saved);
    } finally { pending.current = false; setBusy(""); }
  };

  const open = async (mode: Dialog["mode"], place?: PersonalNoteLocation) => {
    if (pending.current) return;
    pending.current = true;
    setBusy(mode);
    try {
      const loaded = await run(async () => {
        try { return await import("./NoteCamera"); }
        catch { throw new Error("Не удалось загрузить карту. Проверьте соединение и повторите."); }
      });
      if (loaded) setDialog({ Component: loaded.NoteCamera, mode, place });
    } finally { pending.current = false; setBusy(""); }
  };

  const saveLocation = async (body: PersonalNoteLocationUpdate) => {
    const place = dialog?.place;
    pending.current = true;
    try {
      const saved = await apiJson<PersonalNoteLocation>(
        `${ENDPOINT}/locations${place ? "/" + encodeURIComponent(place.id) : ""}`,
        { method: place ? "PUT" : "POST", body },
      );
      setNote(current => current && { ...current, locations: place
        ? current.locations.map(item => item.id === saved.id ? saved : item)
        : [saved, ...current.locations] });
      setDialog(null);
    } finally { pending.current = false; }
  };

  const exportPlaces = async (place?: PersonalNoteLocation) => {
    if (pending.current || !note) return;
    pending.current = true;
    setBusy(place ? "export-" + place.id : "export");
    try {
      await run(async () => {
        const path = `${ENDPOINT}/attachments/download${locationQuery(place)}`;
        const zip = await apiDownloadGet(path + (place ? "&" : "?") + "presentation=true").catch(async error => {
          if (!(error instanceof ApiError) || error.status !== 503) throw error;
          const { noteMaps } = await import("./utils/noteMap");
          return apiDownload(path, await noteMaps(place ? [place] : note.locations));
        });
        downloadBlob(zip.blob, zip.filename);
      });
    } finally { pending.current = false; setBusy(""); }
  };

  const saveMark = async (mark: PersonalNoteAttachment["mark"]) => {
    if (!markFile || pending.current) return;
    pending.current = true;
    try {
      const saved = await apiJson<PersonalNoteAttachment>(
        `${ENDPOINT}/attachments/${encodeURIComponent(markFile.id)}/mark`, { method: "PUT", body: { mark } },
      );
      const update = (item: PersonalNoteAttachment) => item.id === saved.id ? saved : item;
      setNote(current => current && { ...current, attachments: current.attachments.map(update),
        locations: current.locations.map(location => ({ ...location, attachments: location.attachments.map(update) })) });
      setMarkFile(null);
    } finally { pending.current = false; }
  };

  const upload = async (files: File[], place?: PersonalNoteLocation, photo = false, mark = false) => {
    if (!files.length || pending.current) return;
    pending.current = true;
    setBusy("upload");
    try {
      for (const [index, file] of files.entries()) {
        const label = photo ? "Фото" : `Файл ${index + 1} из ${files.length}`;
        setFileProgress(`${label}: загрузка…`);
        const form = new FormData();
        form.append("file", file);
        const send = () => apiForm<PersonalNoteAttachment>(`${ENDPOINT}/attachments${locationQuery(place)}`, form, {
          onUploadProgress: progress => setFileProgress(progress.complete
            ? `${label}: сохранение…`
            : `${label}: ${progress.total ? Math.round(100 * progress.loaded / progress.total) : 0}%`),
        });
        // Камера показывает ошибку и хранит кадр для повтора в своём диалоге.
        const saved = photo ? await send() : await run(send);
        if (!saved) break;
        setNote(current => current && (place ? {
          ...current, locations: current.locations.map(item => item.id === place.id
            ? { ...item, attachments: [...item.attachments, saved] } : item),
        } : { ...current, attachments: [...current.attachments, saved] }));
        if (mark) setMarkFile(saved);
      }
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) await run(async () => { throw error; });
      else throw error;
    } finally { pending.current = false; setBusy(""); setFileProgress(""); }
  };

  const remove = async (file?: PersonalNoteAttachment, place?: PersonalNoteLocation) => {
    if (!note || pending.current) return;
    const files = file ? [file] : place ? place.attachments
      : [...note.attachments, ...note.locations.flatMap(item => item.attachments)];
    const message = file ? `Удалить файл «${file.original_name}» из заметки?`
      : place ? `Безвозвратно удалить местоположение, комментарий и все его фото (${files.length})?`
      : `Безвозвратно удалить все файлы, включая фото местоположений (${files.length})? Координаты и комментарии останутся.`;
    if (!window.confirm(message)) return;
    pending.current = true;
    setBusy(file?.id ?? place?.id ?? "remove-all");
    try {
      await run(async () => {
        for (const [index, item] of files.entries()) {
          if (!file) setFileProgress(`Удаление файла ${index + 1} из ${files.length}…`);
          try {
            await apiJson(`${ENDPOINT}/attachments/${encodeURIComponent(item.id)}`, { method: "DELETE" });
          } catch (error) {
            if (!(error instanceof ApiError && error.status === 404)) throw error;
          }
          setNote(current => current ? {
            ...current, attachments: current.attachments.filter(attachment => attachment.id !== item.id),
            locations: current.locations.map(location => ({
              ...location, attachments: location.attachments.filter(attachment => attachment.id !== item.id),
            })),
          } : current);
        }
        if (place) {
          await apiJson(`${ENDPOINT}/locations/${encodeURIComponent(place.id)}?expected_revision=${place.revision}`, { method: "DELETE" });
          setNote(current => current && { ...current, locations: current.locations.filter(item => item.id !== place.id) });
        }
        if (!file) {
          const { attachments, locations } = await apiJson<PersonalNoteInfo>(ENDPOINT);
          setNote(current => current && { ...current, attachments, locations });
        }
      });
    } finally { pending.current = false; setBusy(""); setFileProgress(""); }
  };

  if (!note) return <p role="status">{loadFailed ? "Не удалось загрузить заметку. Обновите страницу, чтобы повторить." : "Загрузка заметки…"}</p>;
  return <section className="personal-note ym-hide-content">
    <h1>Заметки</h1>
    <PersonalNoteEditor
      content={draft} dirty={dirty} busy={busy} attachments={note.attachments} fileProgress={fileProgress}
      onChange={setDraft} onSave={() => void save()} onAttach={() => fileInput.current?.click()}
      locations={note.locations} onCamera={place => void open("camera", place)}
      onLocation={place => void open("location", place)} onRemove={(file, place) => void remove(file, place)}
      onGallery={place => { galleryPlace.current = place; gallery.current?.click(); }}
      onMark={setMarkFile} onExport={place => void exportPlaces(place)}
    />
    <input ref={fileInput} type="file" multiple hidden aria-label="Выбрать файлы для заметки" onChange={event => {
      const files = Array.from(event.target.files ?? []);
      event.target.value = "";
      void upload(files);
    }} />
    <input ref={gallery} type="file" accept="image/*,.heic,.heif" multiple hidden aria-label="Фото места из галереи" onChange={event => {
      const files = Array.from(event.target.files ?? []);
      event.target.value = "";
      if (galleryPlace.current) void upload(files, galleryPlace.current);
    }} />
    {dialog && <dialog.Component mode={dialog.mode} place={dialog.place} onClose={() => setDialog(null)}
      onPhoto={(file, mark) => upload([file], dialog.place, true, mark)} onLocation={saveLocation}
      suspended={Boolean(markFile)} progress={fileProgress} />}
    {markFile && <NotePhotoMarker file={markFile} onClose={() => setMarkFile(null)} onSave={saveMark} />}
  </section>;
}

export function PersonalNoteEditor({ content, dirty, busy, attachments, locations, fileProgress, onChange,
  onSave, onAttach, onCamera, onLocation, onGallery, onRemove, onMark, onExport }: {
  content: string;
  dirty: boolean;
  busy: string;
  attachments: PersonalNoteAttachment[];
  locations: PersonalNoteLocation[];
  fileProgress: string;
  onChange: (content: string) => void;
  onSave: () => void;
  onAttach: () => void;
  onCamera: (place?: PersonalNoteLocation) => void;
  onLocation: (place?: PersonalNoteLocation) => void;
  onGallery: (place: PersonalNoteLocation) => void;
  onMark: (file: PersonalNoteAttachment) => void;
  onExport: (place?: PersonalNoteLocation) => void;
  onRemove: (file?: PersonalNoteAttachment, place?: PersonalNoteLocation) => void;
}) {
  const hasFiles = attachments.length > 0 || locations.some(place => place.attachments.length);
  const canDownload = (hasFiles || locations.length > 0) && !busy;
  return <>
    <div className="personal-note-toolbar">
      <button type="button" className="primary" disabled={!dirty || Boolean(busy)} onClick={onSave}>
        {busy === "save" ? <LoaderCircle size={16} className="status-spinner" /> : <Save size={16} />}Сохранить
      </button>
      <span className={dirty ? "personal-note-status changed" : "personal-note-status muted"} role="status" aria-live="polite">
        {busy === "save" ? "Сохранение…" : dirty ? "Есть несохранённые изменения" : "Все изменения сохранены"}
      </span>
    </div>
    <textarea className="personal-note-text" aria-label="Текст заметки" value={content}
      onChange={event => onChange(event.target.value)} spellCheck={false} />
    <div className="personal-note-toolbar">
      <button type="button" className="secondary" disabled={Boolean(busy)} onClick={onAttach}><Paperclip size={16} />Прикрепить файлы</button>
      <button type="button" className="secondary" disabled={Boolean(busy)} onClick={() => onCamera()}>
        {busy === "camera" ? <LoaderCircle size={16} className="status-spinner" /> : <Camera size={16} />}Снять фото с геопривязкой
      </button>
      <button type="button" className="primary" disabled={Boolean(busy)} onClick={() => onLocation()}>
        <MapPinPlus size={16} />Добавить местоположение
      </button>
      {locations.length > 0 && <button className="primary" type="button" disabled={Boolean(busy)} onClick={() => onExport()}>
        <FolderDown size={16} />{busy === "export" ? "Сборка комплекта…" : "Экспорт мест"}
      </button>}
      <a className="secondary" href={canDownload ? archiveUrl() : undefined}
        aria-disabled={!canDownload} download target="_blank" rel="noopener" title="Скачать файлы и папки местоположений одним архивом">
        <Download size={16} />Скачать все файлы
      </a>
      <button type="button" className="danger" disabled={!hasFiles || Boolean(busy)} onClick={() => onRemove()}>
        {busy === "remove-all" ? <LoaderCircle size={16} className="status-spinner" /> : <Trash2 size={16} />}Удалить все файлы
      </button>
      <small className="muted" role="status">{fileProgress || "Вложения сохраняются сразу"}</small>
    </div>
    {locations.length > 0 && <small className="muted">Экспорт мест собирает схемы, фото и общий файл описаний. Скачивание сохраняет оригиналы с геопривязкой.</small>}
    {locations.map((place, index) => <article className="note-place" key={place.id}>
      <div className="personal-note-toolbar">
        <strong>Место {locations.length - index}</strong>
        <button type="button" className="secondary" disabled={Boolean(busy)} onClick={() => onLocation(place)}>
          <MapPin size={16} />{place.latitude.toFixed(7)}, {place.longitude.toFixed(7)}
        </button>
        <small className="muted">{new Date(place.created_at).toLocaleString("ru-RU")} · {place.accuracy_m === null
          ? "Вручную" : `±${Math.ceil(place.accuracy_m)} м`} · Фото {place.attachments.length}</small>
      </div>
      {place.comment && <p>{place.comment}</p>}
      <div className="personal-note-toolbar">
        <button type="button" className="primary" disabled={Boolean(busy)} onClick={() => onCamera(place)}>
          <Camera size={16} />Снять фото
        </button>
        <button type="button" className="secondary" disabled={Boolean(busy)} onClick={() => onGallery(place)}>
          <Images size={16} />Из галереи
        </button>
        <button type="button" className="secondary" disabled={Boolean(busy)} onClick={() => onLocation(place)}>Карта и комментарий</button>
        <button type="button" className="secondary" disabled={Boolean(busy)} onClick={() => onExport(place)}>
          <FolderDown size={16} />{busy === "export-" + place.id ? "Сборка комплекта…" : "Экспорт места"}
        </button>
        <a className="secondary" href={busy ? undefined : archiveUrl(place)} aria-disabled={Boolean(busy)} download target="_blank" rel="noopener">
          <Download size={16} />Скачать место
        </a>
        <button type="button" className="icon-button danger" disabled={Boolean(busy)}
          aria-label="Удалить местоположение" title="Удалить местоположение" onClick={() => onRemove(undefined, place)}>
          <Trash2 size={16} />
        </button>
      </div>
      <NoteFiles attachments={place.attachments} busy={busy} onRemove={onRemove} onMark={onMark} />
    </article>)}
    <NoteFiles attachments={attachments} busy={busy} onRemove={onRemove} onMark={onMark} />
  </>;
}

function NoteFiles({ attachments, busy, onRemove, onMark }: {
  attachments: PersonalNoteAttachment[]; busy: string; onRemove: (file: PersonalNoteAttachment) => void;
  onMark: (file: PersonalNoteAttachment) => void;
}) {
  return attachments.length ? <ul className="personal-note-files" aria-label="Файлы заметки">
      {attachments.map(file => <li key={file.id}>
        <a href={file.download_url} download><Download size={16} /><span>{file.original_name}</span></a>
        <small className="muted">{formatFileSize(file.size_bytes)}</small>
        {/\.(jpe?g|png|heic|heif|avif|webp|tiff?|gif|bmp)$/i.test(file.original_name) &&
          <button type="button" className={file.mark ? "primary" : "secondary"} disabled={Boolean(busy)}
            aria-label={`Метка на фото ${file.original_name}`} onClick={() => onMark(file)}>
            <Crosshair size={16} />{file.mark ? "С меткой" : "Метка"}
          </button>}
        <button type="button" className="icon-button danger" disabled={Boolean(busy)}
          aria-label={`Удалить файл ${file.original_name}`} title="Удалить файл" onClick={() => onRemove(file)}>
          {busy === file.id ? <LoaderCircle size={16} className="status-spinner" /> : <Trash2 size={16} />}
        </button>
      </li>)}
    </ul> : null;
}
