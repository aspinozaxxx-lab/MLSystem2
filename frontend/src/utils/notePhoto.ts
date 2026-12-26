import piexif from "piexifjs";

import { collectNightFrames } from "./noteNight";

export type PhotoPoint = { latitude: number; longitude: number };
export type PhotoPosition = PhotoPoint & (
  | { source: "manual" }
  | { source: "device"; accuracy: number; timestamp: number }
);

export const MAX_FIX_AGE = 30_000;

function validPoint({ latitude, longitude }: PhotoPoint) {
  return Math.abs(latitude) <= 90 && Math.abs(longitude) <= 180;
}

export function usablePosition(point: PhotoPosition | null, now: number): point is PhotoPosition {
  return point !== null && validPoint(point) && (point.source === "manual" ||
    (Number.isFinite(point.accuracy) && point.accuracy >= 0 &&
      point.timestamp <= now && now - point.timestamp < MAX_FIX_AGE));
}

export function formatPoint(point: PhotoPoint) {
  return `${point.latitude.toFixed(7)}, ${point.longitude.toFixed(7)}`;
}

export function parsePoint(text: string): PhotoPoint | null {
  const pair = text.trim().match(/^([+-]?\d+(?:\.\d+)?)\s*[,;\s]\s*([+-]?\d+(?:\.\d+)?)$/);
  if (!pair) return null;
  const point = { latitude: Number(pair[1]), longitude: Number(pair[2]) };
  return validPoint(point) ? point : null;
}

function degrees(value: number) {
  // Округляем сразу до десятитысячных долей секунды, с переносом в минуты и градусы.
  const units = Math.round(Math.abs(value) * 36_000_000);
  return [[Math.floor(units / 36_000_000), 1], [Math.floor(units / 600_000) % 60, 1], [units % 600_000, 10_000]];
}

const pad = (n: number) => String(n).padStart(2, "0");

export function photoWithPosition(jpeg: string, point: PhotoPosition, taken: Date): File {
  if (!usablePosition(point, taken.getTime())) throw new Error("Нужна актуальная геопозиция.");
  const date = [taken.getFullYear(), pad(taken.getMonth() + 1), pad(taken.getDate())].join(":");
  const time = [taken.getHours(), taken.getMinutes(), taken.getSeconds()].map(pad).join(":");
  const stamp = `${date} ${time}`;
  const gps = piexif.GPSIFD;
  const tags: Record<number, unknown> = {
    [gps.GPSVersionID]: [2, 3, 0, 0],
    [gps.GPSLatitudeRef]: point.latitude < 0 ? "S" : "N",
    [gps.GPSLatitude]: degrees(point.latitude),
    [gps.GPSLongitudeRef]: point.longitude < 0 ? "W" : "E",
    [gps.GPSLongitude]: degrees(point.longitude),
    [gps.GPSMapDatum]: "WGS-84",
  };
  if (point.source === "device") {
    const fix = new Date(point.timestamp);
    tags[gps.GPSDateStamp] = fix.toISOString().slice(0, 10).replaceAll("-", ":");
    tags[gps.GPSTimeStamp] = [[fix.getUTCHours(), 1], [fix.getUTCMinutes(), 1], [fix.getUTCSeconds(), 1]];
    tags[gps.GPSHPositioningError] = [Math.round(point.accuracy * 100), 100];
  } else {
    // У выбранной на карте точки нет измеренной телефоном погрешности.
    tags[gps.GPSProcessingMethod] = "ASCII\0\0\0MANUAL";
  }
  // Камера может хранить портретный кадр повёрнутым, а ориентацию задавать в заголовке.
  const orientation = piexif.load(jpeg)["0th"]?.[piexif.ImageIFD.Orientation] ?? 1;
  const exif = piexif.dump({
    "0th": { [piexif.ImageIFD.DateTime]: stamp, [piexif.ImageIFD.Orientation]: orientation },
    Exif: { [piexif.ExifIFD.DateTimeOriginal]: stamp },
    GPS: tags,
  });
  const binary = piexif.insert(exif, jpeg);
  const data = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) data[i] = binary.charCodeAt(i);
  const name = `Фото_${stamp.replaceAll(":", "-").replace(" ", "_")}_${String(taken.getMilliseconds()).padStart(3, "0")}.jpg`;
  return new File([data], name, { type: "image/jpeg", lastModified: taken.getTime() });
}

async function encodeFrame(frame: HTMLVideoElement | ImageBitmap, night?: (fraction: number) => void) {
  const canvas = document.createElement("canvas");
  try {
    if (night && frame instanceof HTMLVideoElement) {
      await collectNightFrames(frame, canvas, night);
    } else {
      canvas.width = frame instanceof HTMLVideoElement ? frame.videoWidth : frame.width;
      canvas.height = frame instanceof HTMLVideoElement ? frame.videoHeight : frame.height;
      const context = canvas.getContext("2d");
      if (!context) throw new Error("Не удалось получить кадр.");
      context.drawImage(frame, 0, 0);
    }
    return await new Promise<Blob>((resolve, reject) => canvas.toBlob(
      blob => blob ? resolve(blob) : reject(new Error("Не удалось обработать фото.")), "image/jpeg", 0.94,
    ));
  } finally {
    canvas.width = canvas.height = 0;
    if (!(frame instanceof HTMLVideoElement)) frame.close();
  }
}

export async function takePhoto(video: HTMLVideoElement, point: PhotoPosition, still: ImageCapture | null,
  night?: (fraction: number) => void) {
  if (!video.videoWidth || !video.videoHeight || video.readyState < 2 || video.paused) {
    throw new Error("Камера ещё не готова. Повторите съёмку.");
  }
  // Сохраняем координаты и момент спуска до любых асинхронных операций.
  const taken = new Date();
  const raw = still && !night ? await still.takePhoto({ fillLightMode: "off" }) : await encodeFrame(video, night);
  const jpeg = raw.type === "image/jpeg" ? raw : await encodeFrame(await createImageBitmap(raw));
  const bytes = new Uint8Array(await jpeg.arrayBuffer());
  let binary = "";
  for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return photoWithPosition(binary, point, taken);
}
