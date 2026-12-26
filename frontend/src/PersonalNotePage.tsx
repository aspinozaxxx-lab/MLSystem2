import { Camera, ChevronDown, Crosshair, Download, FolderDown, ImageOff, LoaderCircle, MapPin, NotebookPen, Paperclip, Plus, Save, Trash2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, apiDownload, apiDownloadGet, apiForm, apiJson, downloadBlob } from "./api/client";
import { NotePhotoMarker } from "./NotePhotoMarker";
import type {
  PersonalNoteAttachment, PersonalNoteClearRequest, PersonalNoteInfo, PersonalNoteLocation, PersonalNoteLocationUpdate,
} from "./api/types";
import { formatFileSize } from "./utils/format";

const ENDPOINT = "/personal-note";
const locationQuery = (place?: PersonalNoteLocation) => place ? `?location_id=${encodeURIComponent(place.id)}` : "";
const archiveUrl = `/api/v1${ENDPOINT}/attachments/download`;
type Dialog = {
  Component: typeof import("./NoteCamera").NoteCamera;
  mode: "camera" | "location";
  placeId?: string;
};
type Runner = <T>(operation: () => Promise<T>) => Promise<T | undefined>;

function numberedPhoto(file: PersonalNoteAttachment, place: number, index: number) {
  const suffix = file.original_name.match(/\.[^.]+$/)?.[0] ?? "";
  return { ...file, original_name: `${place}_${index + 1}${suffix}` };
}

function useDescriptions(setNote: React.Dispatch<React.SetStateAction<PersonalNoteInfo | null>>) {
  const edits = useRef(new Map<string, PersonalNoteLocation>());
  const sending = useRef<Promise<Map<string, number> | null> | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const [error, setError] = useState("");

  const flush = useCallback(() => {
    window.clearTimeout(timer.current);
    if (sending.current) return sending.current;
    const revisions = new Map<string, number>();
    if (!edits.current.size) return Promise.resolve(revisions);
    setError("");
    const send = async () => {
      while (edits.current.size) {
        const [id, place] = edits.current.entries().next().value!;
        const { latitude, longitude, accuracy_m, comment, revision } = place;
        const saved = await apiJson<PersonalNoteLocation>(`${ENDPOINT}/locations/${id}`, {
          method: "PUT", body: { latitude, longitude, accuracy_m, comment, expected_revision: revision },
        });
        revisions.set(id, saved.revision);
        // Пока шёл запрос, пользователь мог продолжить печатать или перейти к следующему месту.
        const latest = edits.current.get(id)!;
        if (latest.comment === comment) edits.current.delete(id);
        else edits.current.set(id, { ...latest, revision: saved.revision });
        setNote(current => current && { ...current, locations: current.locations.map(item =>
          item.id === id ? { ...item, revision: saved.revision } : item) });
      }
      return revisions;
    };
    sending.current = send().catch(reason => {
      setError(reason instanceof ApiError ? reason.message : "Описание не сохранено. Проверьте соединение.");
      return null;
    }).finally(() => { sending.current = null; });
    return sending.current;
  }, [setNote]);

  const edit = (place: PersonalNoteLocation, comment: string) => {
    edits.current.set(place.id, { ...(edits.current.get(place.id) ?? place), comment });
    setNote(current => current && { ...current, locations: current.locations.map(item =>
      item.id === place.id ? { ...item, comment } : item) });
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(flush, 550);
  };
  useEffect(() => {
    const hide = () => { if (document.hidden) void flush(); };
    document.addEventListener("visibilitychange", hide);
    return () => { window.clearTimeout(timer.current); document.removeEventListener("visibilitychange", hide); };
  }, [flush]);
  return { edits, edit, flush, error };
}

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
  const { edits, edit, flush, error } = useDescriptions(setNote);
  const activePlace = note?.locations.find(item => item.id === dialog?.placeId);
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
      return (!dirty && !edits.current.size) || window.confirm("Есть несохранённые изменения. Покинуть страницу?");
    });
    const beforeUnload = (event: BeforeUnloadEvent) => {
      if (!dirty && !edits.current.size && !pending.current && !dialog && !markFile) return;
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", beforeUnload);
    return () => {
      registerRouteGuard(null);
      window.removeEventListener("beforeunload", beforeUnload);
    };
  }, [dirty, dialog, markFile, registerRouteGuard, edits]);

  const save = async () => {
    if (!note || !dirty || pending.current) return;
    pending.current = true;
    setBusy("save");
    try {
      if (!await flush()) return;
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
      if (!await flush()) return;
      const loaded = await run(async () => {
        try { return await import("./NoteCamera"); }
        catch { throw new Error("Не удалось загрузить карту. Проверьте соединение и повторите."); }
      });
      if (loaded) setDialog({ Component: loaded.NoteCamera, mode, placeId: place?.id });
    } finally { pending.current = false; setBusy(""); }
  };

  const saveLocation = async (body: PersonalNoteLocationUpdate) => {
    const place = activePlace;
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

  const exportPlaces = async () => {
    if (pending.current || !note) return;
    pending.current = true;
    setBusy("export");
    try {
      if (!await flush()) return;
      await run(async () => {
        const path = `${ENDPOINT}/attachments/download`;
        const zip = await apiDownloadGet(path + "?presentation=true").catch(async error => {
          if (!(error instanceof ApiError) || error.status !== 503) throw error;
          const { noteMaps } = await import("./utils/noteMap");
          return apiDownload(path, await noteMaps(note.locations));
        });
        downloadBlob(zip.blob, zip.filename);
      });
    } finally { pending.current = false; setBusy(""); }
  };

  const saveMark = async (mark: PersonalNoteAttachment["mark"], preview: boolean) => {
    if (!markFile || pending.current) return;
    pending.current = true;
    try {
      const saved = await apiJson<PersonalNoteAttachment>(
        `${ENDPOINT}/attachments/${encodeURIComponent(markFile.id)}/mark`, { method: "PUT", body: { mark } },
      );
      const update = (item: PersonalNoteAttachment) => item.id === saved.id ? saved : item;
      setNote(current => current && { ...current, attachments: current.attachments.map(update),
        locations: current.locations.map(location => ({ ...location, attachments: location.attachments.map(update) })) });
      setMarkFile(preview ? { ...markFile, mark: saved.mark } : null);
    } finally { pending.current = false; }
  };

  const upload = async (files: File[], place?: PersonalNoteLocation, source: "attachment" | "gallery" | "camera" = "attachment") => {
    if (!files.length || pending.current) return;
    const photo = source !== "attachment";
    pending.current = true;
    setBusy("upload");
    try {
      for (const [index, file] of files.entries()) {
        const label = photo ? "Фото" : `Файл ${index + 1} из ${files.length}`;
        setFileProgress(`${label}: загрузка…`);
        const form = new FormData();
        form.append("file", file);
        const send = async () => {
          if (file.size > 1024 ** 3) throw new Error(`Файл «${file.name}» превышает 1 ГБ. Выберите файл меньшего размера.`);
          return apiForm<PersonalNoteAttachment>(`${ENDPOINT}/attachments${locationQuery(place)}`, form, {
            onUploadProgress: progress => setFileProgress(progress.complete
              ? `${label}: сохранение…`
              : `${label}: ${progress.total ? Math.round(100 * progress.loaded / progress.total) : 0}%`),
          });
        };
        // Камера показывает ошибку и хранит кадр для повтора в своём диалоге.
        const saved = photo ? await send() : await run(send);
        if (!saved) break;
        setNote(current => current && (place ? {
          ...current, locations: current.locations.map(item => item.id === place.id
            ? { ...item, attachments: [...item.attachments, saved] } : item),
        } : { ...current, attachments: [...current.attachments, saved] }));
        if (source === "camera" && place && note) {
          const number = note.locations.length - note.locations.findIndex(item => item.id === place.id);
          setMarkFile(numberedPhoto(saved, number, place.attachments.length));
        }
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
    const message = file ? `Удалить файл «${file.original_name}»?`
      : place ? `Безвозвратно удалить местоположение, комментарий и все его фото (${files.length})?`
      : `Безвозвратно удалить все файлы (${files.length}) и места (${note.locations.length}) вместе с фотографиями, адресами и комментариями? Текст блокнота останется.`;
    if (!window.confirm(message)) return;
    pending.current = true;
    setBusy(file?.id ?? place?.id ?? "remove-all");
    try {
      const revisions = await flush();
      if (!revisions) return;
      await run(async () => {
        if (!file && !place) {
          setFileProgress("Удаление файлов и мест…");
          const body: PersonalNoteClearRequest = {
            file_ids: files.map(item => item.id),
            location_revisions: Object.fromEntries(note.locations.map(item => [item.id, revisions.get(item.id) ?? item.revision])),
          };
          try {
            await apiJson(`${ENDPOINT}/clear-files-and-locations`, { method: "POST", body });
          } finally {
            const { attachments, locations } = await apiJson<PersonalNoteInfo>(ENDPOINT);
            setNote(current => current && { ...current, attachments, locations });
          }
          return;
        }
        for (const [index, item] of files.entries()) {
          if (!file) setFileProgress(`Удаление файла ${index + 1} из ${files.length}…`);
          try {
            await apiJson(`${ENDPOINT}/attachments/${encodeURIComponent(item.id)}`, { method: "DELETE" });
          } catch (error) {
            if (!(error instanceof ApiError && error.status === 404)) throw error;
          }
          if (file) setMarkFile(null);
          setNote(current => current ? {
            ...current, attachments: current.attachments.filter(attachment => attachment.id !== item.id),
            locations: current.locations.map(location => ({
              ...location, attachments: location.attachments.filter(attachment => attachment.id !== item.id),
            })),
          } : current);
        }
        if (place) {
          const revision = revisions.get(place.id) ?? place.revision;
          await apiJson(`${ENDPOINT}/locations/${encodeURIComponent(place.id)}?expected_revision=${revision}`, { method: "DELETE" });
          setNote(current => current && { ...current, locations: current.locations.filter(item => item.id !== place.id) });
          setDialog(null);
        }
        if (!file) {
          const { attachments, locations } = await apiJson<PersonalNoteInfo>(ENDPOINT);
          setNote(current => current && { ...current, attachments, locations });
        }
      });
    } finally { pending.current = false; setBusy(""); setFileProgress(""); }
  };

  if (!note) return <p role="status">{loadFailed ? "Не удалось загрузить данные. Обновите страницу, чтобы повторить." : "Загрузка данных…"}</p>;
  return <section className="personal-note ym-hide-content">
    <PersonalNoteEditor
      content={draft} dirty={dirty} busy={busy} attachments={note.attachments} fileProgress={fileProgress}
      onChange={setDraft} onSave={() => void save()} onAttach={() => fileInput.current?.click()}
      locations={note.locations} onCamera={place => void open("camera", place)}
      onLocation={place => void open("location", place)} onRemove={(file, place) => void remove(file, place)}
      onMark={setMarkFile} onExport={() => void exportPlaces()}
      onDescription={edit} onFlush={() => void flush()} descriptionError={error}
      hasChanges={edits.current.size > 0}
    />
    <input ref={fileInput} type="file" multiple hidden aria-label="Выбрать файлы для блокнота" onChange={event => {
      const files = Array.from(event.target.files ?? []);
      event.target.value = "";
      void upload(files);
    }} />
    {dialog && <dialog.Component mode={dialog.mode} place={activePlace} onClose={() => setDialog(null)}
      onPhoto={file => upload([file], activePlace, "camera")} onLocation={saveLocation}
      onGallery={files => upload(files, activePlace, "gallery")}
      onDelete={activePlace ? () => remove(undefined, activePlace) : undefined}
      suspended={Boolean(markFile)} progress={fileProgress} />}
    {markFile && <NotePhotoMarker file={markFile} onClose={() => setMarkFile(null)} onSave={saveMark}
      onDelete={() => remove(markFile)} />}
  </section>;
}

export function PersonalNoteEditor({ content, dirty, busy, attachments, locations, fileProgress, onChange,
  onSave, onAttach, onCamera, onLocation, onRemove, onMark, onExport,
  onDescription, onFlush, descriptionError, hasChanges }: {
  content: string;
  dirty: boolean;
  busy: string;
  attachments: PersonalNoteAttachment[];
  locations: PersonalNoteLocation[];
  fileProgress: string;
  onChange: (content: string) => void;
  onSave: () => void;
  onAttach: () => void;
  onCamera: (place: PersonalNoteLocation) => void;
  onLocation: (place?: PersonalNoteLocation) => void;
  onMark: (file: PersonalNoteAttachment) => void;
  onExport: () => void;
  onRemove: (file?: PersonalNoteAttachment, place?: PersonalNoteLocation) => void;
  onDescription: (place: PersonalNoteLocation, comment: string) => void;
  onFlush: () => void;
  descriptionError: string;
  hasChanges: boolean;
}) {
  const hasItems = attachments.length > 0 || locations.length > 0;
  const canDownload = hasItems && !busy && !hasChanges;
  return <>
    <div className="note-heading">
      <h1>Выгрузки</h1>
      <button type="button" className="secondary" disabled={Boolean(busy)} onClick={() => onLocation()}
        aria-label="Добавить местоположение"><Plus size={18} />Место</button>
      <button className="primary" type="button" disabled={!locations.length || Boolean(busy)} onClick={onExport}
        aria-label="Экспорт мест" title="Скачать карты, фотографии и описания всех мест">
        {busy === "export" ? <LoaderCircle size={17} className="status-spinner" /> : <FolderDown size={17} />}Экспорт
      </button>
    </div>
    <details className="note-book" open={!locations.length}>
      <summary><NotebookPen size={16} />Блокнот и файлы
        {dirty && <span className="personal-note-status changed">Есть изменения</span>}
        <ChevronDown size={16} />
      </summary>
      <div className="personal-note-toolbar">
        <button type="button" className="primary" disabled={!dirty || Boolean(busy)} onClick={onSave}>
          {busy === "save" ? <LoaderCircle size={16} className="status-spinner" /> : <Save size={16} />}Сохранить
        </button>
        <span className={dirty ? "personal-note-status changed" : "personal-note-status muted"} role="status" aria-live="polite">
          {busy === "save" ? "Сохранение…" : dirty ? "Есть несохранённые изменения" : "Все изменения сохранены"}
        </span>
      </div>
      <textarea className="personal-note-text" aria-label="Текст блокнота" value={content}
        onChange={event => onChange(event.target.value)} spellCheck={false} />
      <div className="personal-note-toolbar">
        <button type="button" className="secondary" disabled={Boolean(busy)} onClick={onAttach}><Paperclip size={16} />Прикрепить файлы</button>
        <a className="secondary" href={canDownload ? archiveUrl : undefined}
          aria-disabled={!canDownload} download target="_blank" rel="noopener" title="Скачать оригиналы с геопривязкой">
          <Download size={16} />Скачать все файлы
        </a>
        <button type="button" className="danger" disabled={!hasItems || Boolean(busy)} onClick={() => onRemove()}>
          {busy === "remove-all" ? <LoaderCircle size={16} className="status-spinner" /> : <Trash2 size={16} />}Удалить все файлы и места
        </button>
        <small className="muted" role="status">{fileProgress || "До 1 ГБ на файл. Вложения сохраняются сразу."}</small>
      </div>
      <NoteFiles attachments={attachments} busy={busy} onRemove={onRemove} onMark={onMark} />
    </details>
    {descriptionError && <div className="note-description-error" role="alert">
      {descriptionError} <button type="button" className="secondary" onClick={onFlush}>Повторить</button>
    </div>}
    {locations.map((place, index) => {
      const number = locations.length - index;
      return <article className="note-place" key={place.id} aria-label={`Место ${number}`}>
        <div className="note-place-row">
          <strong>Место {number}</strong>
          <button type="button" className="note-pin" disabled={Boolean(busy)} onClick={() => onLocation(place)}
            aria-label={`Место ${number} на карте`} title="Открыть карту"><MapPin size={20} /></button>
          <div className="note-images">
            {place.attachments.map((file, i) => {
              const photo = numberedPhoto(file, number, i);
              const name = `${number}_${i + 1}`;
              return <button type="button" className="note-thumb" key={file.id} disabled={Boolean(busy)}
                title={photo.original_name} aria-label={`Фото ${name}${file.mark ? " с меткой" : ""}`} onClick={() => onMark(photo)}>
                <ImageOff size={16} />
                <img src={`/api/v1${ENDPOINT}/attachments/${file.id}/preview?thumbnail=true`}
                  alt="" loading="lazy" decoding="async" onError={event => { event.currentTarget.hidden = true; }} />
                <span>{name}</span>
                {file.mark && <i />}
              </button>;
            })}
          </div>
          <button type="button" className="note-camera-button" disabled={Boolean(busy)} onClick={() => onCamera(place)}
            aria-label={`Снять фото для места ${number}`} title="Снять фото или выбрать из галереи"><Camera size={19} /></button>
        </div>
        <div className="note-caption">
          <span aria-hidden="true" className={place.comment ? "" : "muted"}>{place.comment || "Описание…"}</span>
          <textarea className="note-description" rows={1} aria-label={`Описание места ${number}`} value={place.comment}
            placeholder="Описание…" readOnly={Boolean(busy)}
            onChange={event => onDescription(place, event.target.value)}
            onFocus={event => fitDescription(event.currentTarget)}
            onInput={event => fitDescription(event.currentTarget)}
            onBlur={event => { event.currentTarget.style.height = ""; event.currentTarget.scrollTop = 0; onFlush(); }} />
        </div>
      </article>;
    })}
  </>;
}

function fitDescription(area: HTMLTextAreaElement) {
  area.style.height = "auto";
  area.style.height = `${area.scrollHeight + 2}px`;
}

function NoteFiles({ attachments, busy, onRemove, onMark }: {
  attachments: PersonalNoteAttachment[]; busy: string; onRemove: (file: PersonalNoteAttachment) => void;
  onMark: (file: PersonalNoteAttachment) => void;
}) {
  return attachments.length ? <ul className="personal-note-files" aria-label="Файлы блокнота">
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
