import { describe, expect, it } from "vitest";

import { mapWindow } from "./noteMap";

describe("Подложка комплекта мест", () => {
  it("совпадает с окном серверного экспорта и закрывает все углы", () => {
    const { filename, tiles } = mapWindow({ latitude: 0, longitude: 0 });
    expect(filename).toBe("18-33553792-33554087.png");
    for (const x of [0, 1279]) for (const y of [0, 689]) {
      expect(tiles.some(tile => tile.x <= x && tile.x + 256 > x && tile.y <= y && tile.y + 256 > y)).toBe(true);
    }
  });

  it("переносит столбцы на противоположную сторону карты у линии перемены дат", () => {
    const { tiles } = mapWindow({ latitude: 0, longitude: 180 });
    expect(tiles.some(tile => tile.url.includes("/262143/"))).toBe(true);
    expect(tiles.some(tile => tile.url.includes("/0/"))).toBe(true);
    expect(tiles.every(tile => tile.url.startsWith("https://tile.openstreetmap.org/18/"))).toBe(true);
    expect(() => mapWindow({ latitude: 90, longitude: 0 })).toThrow(/вне покрытия/);
  });
});
