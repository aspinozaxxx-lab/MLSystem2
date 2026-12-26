import { Camera, Check, Crosshair, Images, LoaderCircle, LocateFixed, MapPin, Moon, Trash2, X } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";

import { apiJson } from "./api/client";
import type { PersonalNoteLocation, PersonalNoteLocationUpdate } from "./api/types";
import { NotePositionMap } from "./NotePositionMap";
import {
  formatPoint, MAX_FIX_AGE, parsePoint, takePhoto, usablePosition,
  type PhotoPoint, type PhotoPosition,
} from "./utils/notePhoto";
import "./styles/note-camera.css";

function usePosition(enabled: boolean, attempt: number) {
  const [fix, setFix] = useState<PhotoPosition | null>(null);
  const [warning, setWarning] = useState("");
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    setFix(null);
    setWarning("");
    if (!enabled) return;
    if (!navigator.geolocation) { setWarning("Геолокация недоступна. Выберите точку вручную."); return; }
    let active = true;
    let expiry: number | undefined;
    const watch = navigator.geolocation.watchPosition(({ coords, timestamp: measuredAt }) => {
      if (!active) return;
      const { latitude, longitude, accuracy } = coords;
      // В некоторых сборках WebKit время геопозиции приходит в микросекундах.
      const timestamp = measuredAt >= 1e14 ? measuredAt / 1000 : measuredAt;
      const value = { source: "device", latitude, longitude, accuracy, timestamp } as const;
      const now = Date.now();
      if (!usablePosition(value, now)) {
        setWarning("Нет свежих координат. Выберите точку или повторите поиск.");
        return;
      }
      setFix(value);
      setWarning("");
      window.clearTimeout(expiry);
      // На неподвижном телефоне наблюдение может долго не выдавать новых измерений.
      expiry = window.setTimeout(() => {
        if (active) setRefresh(n => n + 1);
      }, MAX_FIX_AGE - (now - timestamp));
    }, error => {
      if (!active) return;
      setFix(null);
      setWarning(error.code === 1 ? "Доступ к геопозиции закрыт. Выберите точку вручную."
        : "Нет геопозиции. Выберите точку или повторите поиск.");
    }, { enableHighAccuracy: true, maximumAge: 0, timeout: 15_000 });
    return () => {
      active = false;
      window.clearTimeout(expiry);
      navigator.geolocation.clearWatch(watch);
    };
  }, [enabled, attempt, refresh]);
  return { fix, warning };
}

function useCamera(enabled: boolean) {
  const video = useRef<HTMLVideoElement>(null);
  const still = useRef<ImageCapture | null>(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  useLayoutEffect(() => {
    const element = video.current;
    setReady(false);
    setError("");
    if (!enabled || !element) return;
    let active = true;
    let stream: MediaStream | undefined;
    const stop = () => stream?.getTracks().forEach(track => track.stop());
    const interrupted = () => {
      if (!active) return;
      setReady(false);
      if (attempt === 0 && !document.hidden) { setAttempt(1); return; }
      setError("Камера остановлена. Включите её снова.");
    };
    const start = async () => {
      if (!active) return;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" }, width: { ideal: attempt ? 1920 : 3840 },
            height: { ideal: attempt ? 1080 : 2160 }, frameRate: { ideal: 15 },
            advanced: [{ torch: false } as MediaTrackConstraintSet] },
          audio: false,
        });
        if (!active) { stop(); return; }
        const track = stream.getVideoTracks()[0];
        track.addEventListener("ended", interrupted);
        element.muted = true;
        element.srcObject = stream;
        await element.play();
        // Используем отдельный снимок только при явной поддержке отключения вспышки.
        // Остальные браузеры сохраняют текущий кадр без импульса подсветки.
        if (active && typeof ImageCapture !== "undefined") {
          try {
            const capture = new ImageCapture(track);
            const capabilities = await capture.getPhotoCapabilities();
            if (active && capabilities.fillLightMode?.includes("off") && capabilities.redEyeReduction !== "always") {
              still.current = capture;
            }
          } catch { /* Доступен только видеопоток. */ }
        }
      } catch (reason) {
        stop();
        if (active && !attempt && reason instanceof DOMException &&
          ["OverconstrainedError", "NotReadableError", "AbortError"].includes(reason.name)) {
          setAttempt(1);
        } else if (active) setError("Не удалось включить камеру. Проверьте доступ к ней в настройках браузера.");
      }
    };
    void Promise.resolve().then(start);
    return () => {
      active = false;
      still.current = null;
      stop();
      element.srcObject = null;
    };
  }, [enabled, attempt]);
  return { video, still, ready, error, setReady, restart: () => setAttempt(n => n + 1) };
}

type Props = {
  mode: "camera" | "location";
  place?: PersonalNoteLocation;
  onClose: () => void;
  onPhoto: (file: File, mark: boolean) => Promise<void>;
  onGallery: (files: File[]) => Promise<void>;
  onDelete?: () => Promise<void>;
  suspended: boolean;
  onLocation: (body: PersonalNoteLocationUpdate) => Promise<void>;
  progress: string;
};

function savedPosition(place?: PersonalNoteLocation): PhotoPosition | null {
  if (!place) return null;
  const { latitude, longitude, accuracy_m } = place;
  return accuracy_m === null ? { latitude, longitude, source: "manual" }
    : { latitude, longitude, source: "device", accuracy: accuracy_m, timestamp: Date.parse(place.created_at) };
}

function usePlaceAddress(point: PhotoPoint | null, place: PersonalNoteLocation | undefined, visible: boolean) {
  const key = point ? formatPoint(point) : "";
  const [result, setResult] = useState(() => place?.address
    ? { key: formatPoint(place), value: place.address, manual: false } : null);
  const current = result?.key === key ? result : null;
  const loading = Boolean(key && !current);

  useEffect(() => {
    if (!loading || !visible) return;
    const controller = new AbortController();
    let active = true;
    // Во время перетаскивания центр карты меняется на каждом кадре.
    const delay = window.setTimeout(async () => {
      const timeout = window.setTimeout(() => controller.abort(), 8000);
      try {
        const value = await apiJson<string>("/personal-note/address", {
          method: "POST", body: parsePoint(key), signal: controller.signal,
        }).catch(() => "");
        if (active) setResult(previous => previous?.key === key && previous.manual
          ? previous : { key, value, manual: false });
      } finally { window.clearTimeout(timeout); }
    }, 500);
    return () => {
      active = false;
      window.clearTimeout(delay);
      controller.abort();
    };
  }, [key, loading, visible]);

  return {
    loading, value: current?.value ?? "", edited: current?.manual ?? false,
    edit: (value: string) => setResult({ key, value, manual: true }),
  };
}

export function NoteCamera({ mode, place, onClose, onPhoto, onGallery, onDelete, onLocation, progress, suspended }: Props) {
  const photo = mode === "camera";
  const dialog = useRef<HTMLDialogElement>(null);
  const gallery = useRef<HTMLInputElement>(null);
  const systemInput = useRef<HTMLInputElement>(null);
  const [systemOpen, setSystemOpen] = useState(false);
  const [visible, setVisible] = useState(!document.hidden);
  const [expanded, setExpanded] = useState(!photo);
  const [comment, setComment] = useState(place?.comment ?? "");
  const [input, setInput] = useState<string | null>(null);
  // Точка места никогда не подставляется в кадр, даже при съёмке из его карточки.
  const [chosen, setChosen] = useState(() => photo ? null : savedPosition(place));
  const [attempt, setAttempt] = useState(0);
  const { fix, warning } = usePosition(visible && !chosen && !suspended, attempt);
  const camera = useCamera(visible && photo && !suspended && !systemOpen);
  const [night, setNight] = useState(false);
  const [capture, setCapture] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [retry, setRetry] = useState<{ file: File; mark: boolean } | null>(null);
  const [error, setError] = useState("");
  const [count, setCount] = useState(0);
  const position = chosen ?? fix;
  const invalid = input !== null && !parsePoint(input);
  const address = usePlaceAddress(photo || invalid ? null : position, place, visible);
  const disabled = busy || systemOpen || address.loading ||
    (!retry && (!position || invalid || (photo && (!camera.ready || Boolean(camera.error)))));
  const accuracy = position?.source === "device" ? Math.ceil(position.accuracy) : null;
  const level = accuracy === null ? "manual" : accuracy <= 10 ? "good" : accuracy <= 50 ? "fair" : "poor";
  const status = position ? (accuracy === null ? "Точка выбрана вручную" :
    `±${accuracy} м${level === "poor" ? " · Низкая точность" : ""}`) : warning || "Ищем геопозицию…";
  const pick = useCallback((point: PhotoPoint) => {
    setInput(null);
    setChosen({ ...point, source: "manual" });
    setError("");
  }, []);

  // Фиксируем точку места до следующего ручного выбора или нажатия «Моя позиция».
  // Для камеры по-прежнему получаем свежие координаты каждого кадра.
  useEffect(() => {
    if (!photo && fix && !chosen) setChosen(fix);
  }, [photo, fix, chosen]);

  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    const visibility = () => setVisible(!document.hidden);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      element.close();
      document.removeEventListener("visibilitychange", visibility);
    };
  }, []);

  useEffect(() => {
    const input = systemInput.current;
    if (!input || !systemOpen) return;
    const resume = () => setSystemOpen(false);
    // Некоторые браузеры при отмене только возвращают фокус странице.
    const returned = () => { if (!document.hidden) resume(); };
    input.addEventListener("cancel", resume);
    window.addEventListener("focus", returned);
    document.addEventListener("visibilitychange", returned);
    return () => {
      input.removeEventListener("cancel", resume);
      window.removeEventListener("focus", returned);
      document.removeEventListener("visibilitychange", returned);
    };
  }, [systemOpen]);

  const openSystemCamera = () => {
    const input = systemInput.current;
    if (!input || busy || retry || systemOpen) return;
    setError("");
    // Остановить видеопоток до вызова камеры, сохранив прямую связь с нажатием.
    flushSync(() => setSystemOpen(true));
    try { input.click(); }
    catch {
      setSystemOpen(false);
      setError("Не удалось открыть камеру телефона. Можно добавить фото из галереи.");
    }
  };

  const close = () => {
    if (busy) return;
    if (retry && !window.confirm("Фото не загружено. Закрыть камеру и потерять кадр?")) return;
    if (!photo && (comment !== (place?.comment ?? "") || (address.edited && address.value !== (place?.address ?? ""))
      || (place && position && formatPoint(place) !== formatPoint(position)))
      && !window.confirm("Закрыть без сохранения изменений?")) return;
    onClose();
  };
  const addGallery = async (files: File[]) => {
    if (busy || !files.length) return;
    setBusy(true);
    setError("");
    try {
      await onGallery(files);
      setCount(n => n + files.length);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Не удалось загрузить фото.");
    } finally { setBusy(false); }
  };
  const save = async (mark = false, original?: File) => {
    if (busy) return;
    setBusy(true);
    setError("");
    let file = original ?? retry?.file;
    try {
      if (!file) {
        if (!position || invalid || (!chosen && !usablePosition(position, Date.now()))) {
          setError("Дождитесь геопозиции или укажите точку на карте.");
          return;
        }
        if (!photo) {
          await onLocation({
            latitude: position.latitude, longitude: position.longitude, address: address.value, comment,
            accuracy_m: position.source === "device" ? position.accuracy : null,
            expected_revision: place?.revision ?? 0,
          });
          return;
        }
        try {
          if (night) setCapture(0);
          file = await takePhoto(camera.video.current!, position, camera.still.current, night ? setCapture : undefined);
        } catch {
          camera.still.current = null;
          setError("Не удалось получить фото. Проверьте точку и повторите съёмку.");
          return;
        } finally { setCapture(null); }
      }
      await onPhoto(file, retry?.mark ?? mark);
      setCount(n => n + 1);
      setRetry(null);
    } catch (reason) {
      if (file) setRetry({ file, mark: retry?.mark ?? mark });
      setError(reason instanceof Error ? reason.message : "Не удалось сохранить. Повторите попытку.");
    } finally { setBusy(false); }
  };

  return <dialog ref={dialog} className={`note-capture ym-hide-content ${photo ? "shoot" : "place"}${expanded ? " expanded" : ""}`}
    aria-labelledby="note-capture-title" onCancel={event => {
      if (event.target === event.currentTarget) { event.preventDefault(); close(); }
    }}>
    <header>
      <h2 id="note-capture-title">{photo ? (place ? "Фото для места" : "Фото с геопривязкой")
        : place ? "Местоположение" : "Новое местоположение"}</h2>
      {photo && count > 0 && <span className="note-shot-count" role="status"><Check size={16} />Сохранено {count}</span>}
      {photo && place && <>
        <input ref={systemInput} type="file" accept="image/*" capture="environment" hidden
          aria-label="Снимок с камеры телефона" onChange={event => {
            const file = event.currentTarget.files?.[0];
            event.currentTarget.value = "";
            setSystemOpen(false);
            if (file) void save(false, file);
          }} />
        <input ref={gallery} type="file" accept="image/*,.heic,.heif" multiple hidden aria-label="Фото места из галереи"
          onChange={event => {
            const files = Array.from(event.target.files ?? []);
            event.target.value = "";
            void addGallery(files);
          }} />
        <button type="button" className="secondary icon-button" aria-label="Из галереи" title="Из галереи"
          disabled={busy || systemOpen || Boolean(retry)} onClick={() => gallery.current?.click()}><Images size={19} /></button>
      </>}
      {!photo && onDelete && <button type="button" className="danger icon-button" aria-label="Удалить местоположение"
        title="Удалить местоположение" disabled={busy} onClick={async () => {
          setBusy(true);
          try { await onDelete(); } finally { setBusy(false); }
        }}><Trash2 size={18} /></button>}
      <button type="button" className="ghost icon-button" aria-label="Закрыть" onClick={close} disabled={busy}><X size={21} /></button>
    </header>
    {photo && <div className="note-finder">
      <video ref={camera.video} muted autoPlay playsInline onPlaying={() => camera.setReady(true)}
        onPause={() => camera.setReady(false)} aria-label="Изображение с камеры" />
      {systemOpen ? <div>
        <button type="button" className="secondary" onClick={() => setSystemOpen(false)}>Вернуться к камере сайта</button>
      </div> : (!camera.ready || camera.error) && <div>
        {camera.error || "Включаем камеру…"}
        {camera.error && <button type="button" className="secondary" onClick={camera.restart}>Включить камеру</button>}
      </div>}
      {!expanded && position && <span className={`note-accuracy ${level}`}>{status}</span>}
      {!expanded && !systemOpen && <>
        <span className="note-camera-tools">
          <button type="button" aria-pressed={night} disabled={!camera.ready || Boolean(camera.error) || busy || Boolean(retry)}
            onClick={() => setNight(!night)} aria-label="Ночная съёмка" title="Серия кадров без вспышки">
            <Moon size={20} fill={night ? "currentColor" : "none"} />
          </button>
          {place && <button type="button" disabled={busy || Boolean(retry)} onClick={openSystemCamera}
            aria-label="Снять камерой телефона" title="Снять камерой телефона">
            <Camera size={21} />
          </button>}
        </span>
        {night && camera.ready && !camera.error && <span className="note-night-status" role="status">
          {capture === null ? "Без вспышки · 1 секунда" : capture === 1 ? "Обрабатываем…" : "Держите телефон неподвижно"}
          {capture !== null && <progress max={1} value={capture} aria-label="Съёмка серии" />}
        </span>}
      </>}
    </div>}
    <div className="note-position">
      <div>
        {expanded || !position ? <strong className={`note-accuracy ${level}`} role="status">{status}</strong>
          : <span>{formatPoint(position)}</span>}
        {expanded && <small>Нажмите на карту или сдвиньте её под меткой</small>}
      </div>
      <button className="secondary" type="button" disabled={busy} onClick={() => {
        setChosen(null); setInput(null); setError(""); setAttempt(n => n + 1);
      }}><LocateFixed size={16} />Моя позиция</button>
    </div>
    <NotePositionMap point={position} expanded={expanded} onPick={pick} onExpand={() => setExpanded(true)} />
    {expanded && <label className="field">
      <span>Широта, долгота</span>
      <input type="text" value={input ?? (position ? formatPoint(position) : "")} autoComplete="off" spellCheck={false}
        aria-invalid={invalid} placeholder="55.7558, 37.6173" disabled={busy}
        onChange={event => {
          const value = event.target.value;
          setInput(value);
          const point = parsePoint(value);
          if (point) setChosen({ ...point, source: "manual" });
        }} />
      {invalid && <small role="alert">Укажите широту от −90 до 90 и долготу от −180 до 180 через запятую.</small>}
    </label>}
    {!photo && <label className="field">
      <span>Адрес</span>
      <textarea rows={2} autoComplete="off" aria-busy={address.loading} value={address.value}
        placeholder={!position || invalid ? "Выберите точку на карте" : address.loading ? "Определяем адрес…"
          : address.edited ? "Введите адрес или оставьте для поиска при экспорте" : "Адрес не найден. Введите вручную"}
        disabled={busy || !position || invalid} onChange={event => address.edit(event.target.value)} />
    </label>}
    {!photo && <label className="field">
      <span>Комментарий</span>
      <textarea rows={2} placeholder="Что важно отметить об этом месте" value={comment} disabled={busy}
        onChange={event => setComment(event.target.value)} />
    </label>}
    {error && <p role="alert">{error}</p>}
    <footer>
      {photo && expanded ? <button className="primary" type="button" disabled={invalid}
        onClick={() => setExpanded(false)}><Camera size={19} />К съёмке</button>
        : <div className="note-shot-actions"><button className="primary" type="button" disabled={disabled} onClick={() => void save()}>
          {busy ? <LoaderCircle size={19} className="status-spinner" /> : photo ? <Camera size={20} /> : <MapPin size={19} />}
          {busy ? capture !== null ? "Ночная съёмка…" : progress || "Сохранение…" : retry ? "Повторить отправку" : photo ? "Снять и сохранить"
            : place ? "Сохранить изменения" : "Создать место"}
        </button>
        {photo && !retry && !busy && <button className="secondary" type="button" disabled={disabled} onClick={() => void save(true)}>
          <Crosshair size={19} />Снять с меткой
        </button>}</div>}
      <small>{photo ? night ? "Для неподвижных объектов. Держите телефон ровно до конца съёмки."
        : "На сайте вспышка выключена. В камере телефона проверьте её перед съёмкой."
        : place ? "Правка места не изменит координаты фотографий." : "После создания сюда можно добавить фотографии."}</small>
    </footer>
  </dialog>;
}
