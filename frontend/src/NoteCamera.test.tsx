import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

import { NoteCamera } from "./NoteCamera";

function render(mode: "camera" | "location") {
  vi.stubGlobal("document", { hidden: false });
  return renderToStaticMarkup(<NoteCamera mode={mode} place={{
    id: "1", created_at: "2026-12-27T00:00:00Z", latitude: 0, longitude: 0, accuracy_m: null,
    revision: 1, comment: "", address: "", attachments: [],
  }} suspended={false} progress="" onClose={vi.fn()} onPhoto={vi.fn()} onGallery={vi.fn()} onLocation={vi.fn()} />);
}

describe("Системная камера места", () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it("доступна до запуска видеопотока, отдельно от галереи и ночного режима", () => {
    const html = render("camera");
    const fields = html.match(/<input[^>]*type="file"[^>]*>/g) ?? [];
    expect(fields).toHaveLength(2);
    const camera = fields.find(tag => tag.includes('capture="environment"'));
    expect(camera).toContain('accept="image/*"');
    expect(camera).not.toContain("multiple");
    expect(fields.find(tag => tag.includes("multiple"))).not.toContain("capture=");
    expect(html).toMatch(/aria-label="Ночная съёмка"[^]*?<button type="button" aria-label="Снять камерой телефона"/);
    expect(html).not.toContain(">Ночь<");
  });

  it("не выводит кнопку при редактировании точки на карте", () => {
    const html = render("location");
    expect(html).not.toContain('capture="environment"');
    expect(html).not.toContain("Снять камерой телефона");
  });
});
