import piexif from "piexifjs";
import { describe, expect, it, vi } from "vitest";

import { formatPoint, MAX_FIX_AGE, parsePoint, photoWithPosition, takePhoto, usablePosition } from "./notePhoto";

const taken = new Date("2026-12-25T00:00:02Z");
const point = { latitude: -33.858766, longitude: 151.214415, source: "device" as const,
  timestamp: taken.getTime() - 3_000, accuracy: 199.77 };
// Заголовок и начало блока изображения. Содержимое блока должно сохраниться без перекодирования.
const jpeg = "\xff\xd8\xff\xda\x00\x02\x20\xff\xd9";

async function readTags(file: File) {
  const binary = String.fromCharCode(...new Uint8Array(await file.arrayBuffer()));
  expect(binary.endsWith(jpeg.slice(2))).toBe(true);
  const tags = piexif.load(binary);
  expect(tags.Exif?.[piexif.ExifIFD.DateTimeOriginal]).toMatch(/^\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}$/);
  return tags.GPS!;
}

describe("геопривязка снимка заметки", () => {
  it("различает координаты, нулевые значения и недопустимые точки", () => {
    expect(parsePoint("0, 0")).toEqual({ latitude: 0, longitude: 0 });
    expect(parsePoint(formatPoint(point))).toEqual({ latitude: point.latitude, longitude: point.longitude });
    for (const bad of ["", "12", "NaN, 0", "44, -181", "90.1, 0", "0, 0, 0"]) expect(parsePoint(bad)).toBeNull();
  });

  it("не допускает отсутствующие, устаревшие и некорректные данные телефона", () => {
    expect(usablePosition(null, taken.getTime())).toBe(false);
    expect(usablePosition(point, point.timestamp + MAX_FIX_AGE - 1)).toBe(true);
    expect(usablePosition({ ...point, accuracy: -1 }, taken.getTime())).toBe(false);
    expect(usablePosition(point, point.timestamp - 1)).toBe(false);
    expect(() => photoWithPosition(jpeg, point, new Date(point.timestamp + MAX_FIX_AGE))).toThrow("геопозиция");
  });

  it("записывает полушария, точность и время измерения в мировом времени", async () => {
    const file = photoWithPosition(jpeg, point, taken);
    expect(file.type).toBe("image/jpeg");
    const gps = await readTags(file);
    expect(gps[1]).toBe("S");
    expect(gps[3]).toBe("E");
    expect(gps[7]).toEqual([[23, 1], [59, 1], [59, 1]]);
    expect(gps[29]).toBe("2026:12:24");
    expect(gps[31]).toEqual([19977, 100]);
    expect(gps[18]).toBe("WGS-84");
    for (const [key, value] of [[2, point.latitude], [4, point.longitude]]) {
      const [d, m, s] = gps[key].map(([n, den]: number[]) => n / den);
      expect(d + m / 60 + s / 3600).toBeCloseTo(Math.abs(value), 7);
    }
  });

  it("у ручной точки отсутствуют погрешность и время измерения телефона", async () => {
    const gps = await readTags(photoWithPosition(jpeg, { source: "manual", latitude: 0, longitude: -179.999999999 }, taken));
    expect(gps[1]).toBe("N");
    expect(gps[3]).toBe("W");
    expect(gps[4][0]).toEqual([180, 1]);
    expect(gps[27]).toContain("MANUAL");
    for (const key of [7, 29, 31]) expect(gps[key]).toBeUndefined();
  });

  it("ночная серия берёт только кадры видео и сохраняет один снимок с геопозицией на момент спуска", async () => {
    class Video {
      videoWidth = 1280;
      videoHeight = 720;
      readyState = 4;
      currentTime = 0;
      requestVideoFrameCallback = (callback: () => void) => setTimeout(callback, 120);
    }
    const raw = new Blob([Uint8Array.from(jpeg, c => c.charCodeAt(0))], { type: "image/jpeg" });
    const encode = vi.fn((done: (image: Blob) => void) => done(raw));
    const read = vi.fn(() => ({ width: 1, height: 1, data: Uint8ClampedArray.of(18, 18, 18, 255) }));
    const ctx = { getImageData: read, drawImage: vi.fn(), putImageData: vi.fn() };
    const canvas = { width: 0, height: 0, getContext: () => ctx, toBlob: encode };
    vi.useFakeTimers({ now: taken });
    vi.stubGlobal("HTMLVideoElement", Video);
    vi.stubGlobal("window", globalThis);
    vi.stubGlobal("document", { hidden: false, createElement: () => canvas });
    try {
      const still = { takePhoto: vi.fn() };
      const progress = vi.fn();
      const shot = takePhoto(new Video() as unknown as HTMLVideoElement, point, still as unknown as ImageCapture, progress);
      await vi.advanceTimersByTimeAsync(1100);
      const file = await shot;
      expect(still.takePhoto).not.toHaveBeenCalled();
      expect(read).toHaveBeenCalledTimes(9);
      expect(encode).toHaveBeenCalledOnce();
      expect(progress).toHaveBeenLastCalledWith(1);
      expect(file.lastModified).toBe(taken.getTime());
      expect((await readTags(file))[31]).toEqual([19977, 100]);
      expect(canvas.width + canvas.height).toBe(0);
    } finally {
      vi.unstubAllGlobals();
      vi.useRealTimers();
    }
  });
});
