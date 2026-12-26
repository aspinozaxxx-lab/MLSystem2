import { describe, expect, it } from "vitest";

import { mapWindow } from "./noteMap";

describe("Подложка комплекта мест", () => {
  it("совпадает с окном серверного экспорта и закрывает все углы", () => {
    const { filename, tiles } = mapWindow({ latitude: 0, longitude: 0 });
    expect(filename).toBe("16-8387968-8388263.png");
    for (const x of [0, 1279]) for (const y of [0, 689]) {
      expect(tiles.some(tile => tile.x <= x && tile.x + 256 > x && tile.y <= y && tile.y + 256 > y)).toBe(true);
    }
  });

  it("переносит столбцы на противоположную сторону карты у линии перемены дат", () => {
    const { tiles } = mapWindow({ latitude: 0, longitude: 180 });
    expect(tiles.some(tile => tile.url.includes("/65535/"))).toBe(true);
    expect(tiles.some(tile => tile.url.includes("/0/"))).toBe(true);
    expect(tiles.every(tile => tile.url.startsWith("https://tile.openstreetmap.org/16/"))).toBe(true);
    expect(() => mapWindow({ latitude: 90, longitude: 0 })).toThrow(/вне покрытия/);
  });
});
