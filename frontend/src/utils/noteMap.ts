import type { PersonalNoteLocation } from "../api/types";

// То же окно карты, что при сборке на сервере. Точку, масштаб и подпись добавит сервер.
const zoom = 18, side = 2 ** zoom, size = 256, width = 1280, height = 690;
type Point = Pick<PersonalNoteLocation, "latitude" | "longitude">;

export function mapWindow({ latitude, longitude }: Point) {
  if (Math.abs(latitude) > 85.0511287) throw new Error("Место вне покрытия карты. Скачайте оригиналы с координатами.");
  const lat = latitude * Math.PI / 180;
  const left = Math.round((longitude + 180) / 360 * side * size - width / 2);
  const top = Math.round((1 - Math.asinh(Math.tan(lat)) / Math.PI) * side * size / 2 - height / 2);
  const tiles = [];
  for (let y = Math.max(0, Math.floor(top / size)); y < Math.min(side, Math.ceil((top + height) / size)); y++) {
    for (let x = Math.floor(left / size); x < Math.ceil((left + width) / size); x++) {
      const column = (x + side) % side;
      tiles.push({ url: `https://tile.openstreetmap.org/${zoom}/${column}/${y}.png`, x: x * size - left, y: y * size - top });
    }
  }
  return { filename: `${zoom}-${left}-${top}.png`, tiles };
}

async function background(tiles: ReturnType<typeof mapWindow>["tiles"]) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { alpha: false });
  if (!ctx) throw new Error("Не удалось создать карту.");
  ctx.fillStyle = "#e1e7df";
  ctx.fillRect(0, 0, width, height);
  try {
    for (let index = 0; index < tiles.length; index += 3) {
      await Promise.all(tiles.slice(index, index + 3).map(async ({ url, x, y }) => {
        const image = new Image();
        image.crossOrigin = "anonymous";
        image.src = url;
        await image.decode();
        if (image.naturalWidth !== size || image.naturalHeight !== size) throw new Error();
        ctx.drawImage(image, x, y);
      }));
    }
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(blob => blob ? resolve(blob) : reject(), "image/png");
    });
  } catch {
    throw new Error("Не удалось загрузить карту целиком. Проверьте соединение и повторите экспорт.");
  } finally {
    canvas.width = canvas.height = 0;
  }
}

export async function noteMaps(points: Point[]) {
  const form = new FormData();
  const included = new Set<string>();
  for (const point of points) {
    const { filename, tiles } = mapWindow(point);
    if (included.has(filename)) continue;
    form.append("maps", await background(tiles), filename);
    included.add(filename);
  }
  return form;
}
