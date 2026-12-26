import piexif from "piexifjs";
import { describe, expect, it } from "vitest";

import { formatPoint, MAX_FIX_AGE, parsePoint, photoWithPosition, usablePosition } from "./notePhoto";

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
});
