import { describe, expect, it } from "vitest";

import { focusMark, insetFrame } from "./noteInset";

describe("Крупный план фотографии", () => {
  const size = { w: 1000, h: 800 };
  const full = { x: 0, y: 0, scale: 1 };
  const center = { x: .5, y: .5 };

  it("при увеличении вдвое берёт в два раза меньшую область", () => {
    expect(insetFrame(size, full, center, 2)).toEqual({ x: -110, y: -110, side: 220 });
    expect(insetFrame(size, full, center, 4)).toEqual({ x: -55, y: -55, side: 110 });
    expect(insetFrame(size, { ...full, scale: 4 }, center, 4)).toEqual({ x: -220, y: -220, side: 440 });
  });

  it("сдвигает рамку внутрь снимка по углам и учитывает сдвиг фотографии", () => {
    expect(insetFrame(size, full, { x: 1, y: 0 }, 2)).toEqual({ x: 280, y: -400, side: 220 });
    expect(insetFrame(size, { x: 100, y: -50, scale: 2 }, { x: 0, y: 1 }, 4))
      .toEqual({ x: -900, y: 530, side: 220 });
    expect(insetFrame({ w: 1000, h: 200 }, full, center, 4).side).toBe(50);
  });

  it("возвращает метку в центр по возможности и не уводит снимок за край", () => {
    expect(focusMark(size, { x: .75, y: .25 }, 4)).toEqual({ x: -1000, y: 800, scale: 4 });
    expect(focusMark(size, { x: 0, y: 1 }, 4)).toEqual({ x: 1500, y: -1200, scale: 4 });
  });
});
