import { describe, expect, it } from "vitest";

import { nightStack } from "./noteNight";

function frame(w: number, h: number, pixel: (x: number, y: number) => number) {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4;
    data[i] = data[i + 1] = data[i + 2] = pixel(x, y);
    data[i + 3] = 255;
  }
  return { width: w, height: h, data } as ImageData;
}

describe("Ночная съёмка", () => {
  it("поднимает тени без потери белой и чёрной точек даже при единственном кадре", () => {
    const image = nightStack(frame(256, 1, x => x)).finish();
    expect(image.data[0]).toBe(0);
    expect(image.data[4 * 24]).toBeGreaterThan(50);
    expect(image.data[4 * 240]).toBe(240);
    expect(image.data[4 * 255]).toBe(255);
    for (let x = 1; x < 256; x++) expect(image.data[x * 4]).toBeGreaterThanOrEqual(image.data[x * 4 - 4]);
  });

  it("совмещает сдвинутые кадры с точностью до пикселя, края остаются заполнены", () => {
    const w = 847, h = 467;
    const scene = (x: number, y: number) => 14 + ((x * x + 7 * y + x * y) & 15)
      + (x > 210 && x < 490 && y > 55 && y < 388 ? 18 : 0) + ((y >> 4) % 4) * 12;
    const stack = nightStack(frame(w, h, scene));
    const clean = nightStack(frame(w, h, scene)).finish();
    for (const [dx, dy] of [[13, -9], [-15, 5], [0, 0]]) {
      expect(stack.add(frame(w, h, (x, y) => scene(x - dx, y - dy)))).toBe(true);
    }
    const result = stack.finish();
    expect(result.data.every((v, i) => v === clean.data[i])).toBe(true);
  });

  it("подавляет шум в тенях и не переносит движущийся свет на исходную сцену", () => {
    let seed = 7;
    const noise = () => {
      seed = Math.imul(1664525, seed) + 1013904223 | 0;
      return 25 + ((seed >>> 27) >> 1);
    };
    const stack = nightStack(frame(232, 150, noise));
    for (let n = 0; n < 7; n++) {
      expect(stack.add(frame(232, 150, (x, y) => x > 100 && x < 108 && y < 20 ? 255 : noise()))).toBe(true);
    }
    const output = stack.finish();
    function deviation(image: ImageData) {
      const pixels = image.data.filter((_, i) => !(i % 4));
      const mean = pixels.reduce((s, v) => s + v, 0) / pixels.length;
      return Math.sqrt(pixels.reduce((s, v) => s + (v - mean) ** 2, 0) / pixels.length);
    }
    const single = nightStack(frame(232, 150, noise)).finish();
    expect(deviation(output)).toBeLessThan(deviation(single) * .55);
    expect(output.data[4 * 104]).toBeLessThan(110);
  });

  it("отбрасывает резкую смену сцены и поворот телефона", () => {
    const stack = nightStack(frame(280, 190, () => 10));
    expect(stack.add(frame(190, 280, () => 10))).toBe(false);
    expect(stack.add(frame(280, 190, () => 190))).toBe(false);
    expect(stack.finish().data[0]).toBeLessThan(40);
  });
});
