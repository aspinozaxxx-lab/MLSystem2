import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import { NewsPage } from "./News";
import { PersonalNoteEditor } from "./PersonalNotePage";

const props = {
  content: "", dirty: false, busy: "", attachments: [], locations: [], fileProgress: "",
  onCamera: vi.fn(), onLocation: vi.fn(), onMark: vi.fn(), onExport: vi.fn(),
  onDescription: vi.fn(), onFlush: vi.fn(), descriptionError: "", hasChanges: false,
  onChange: vi.fn(), onSave: vi.fn(), onAttach: vi.fn(), onRemove: vi.fn(),
};

describe("личная заметка", () => {
  it("принимает пустой текст без названия и показывает состояние рядом с сохранением", () => {
    const html = renderToStaticMarkup(<PersonalNoteEditor {...props} />);
    expect(html).toContain("<h1>Выгрузки</h1>");
    expect(html).toContain("До 1 ГБ на файл");
    expect(html).toContain('aria-label="Текст блокнота"');
    expect(html).toContain("Все изменения сохранены");
    expect(html).not.toContain("Снять фото с геопривязкой");
    expect(html).toContain("Добавить местоположение");
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>.*?Сохранить/);
    expect(html).not.toContain("required=");
    expect(html).not.toContain('type="text"');
    expect(html).not.toContain("/attachments/download");
    expect(html).toMatch(/<button[^>]*class="danger"[^>]*disabled=""[^>]*>[^]*?Удалить все файлы и места/);
  });

  it("оставляет в строке места карту, фото и камеру, а под ними редактируемое описание", () => {
    const photo = { id: "фото", original_name: "Кадр.jpg", size_bytes: 123, mark: null, download_url: "/фото" };
    const place = { id: "123", revision: 1, latitude: 0, longitude: 1, accuracy_m: null,
      created_at: "2026-12-01T10:20:00Z", address: "Набережная, 5", comment: "Наблюдение <тест>", attachments: [photo] };
    const html = renderToStaticMarkup(<PersonalNoteEditor {...props} locations={[
      { ...place, id: "124", attachments: [photo, { ...photo, id: "второе" }] }, place,
    ]} />);
    expect(html).toContain("Наблюдение &lt;тест&gt;");
    expect(html).not.toContain("0.0000000, 1.0000000");
    expect(html).not.toContain("Набережная, 5");
    expect(html).toContain('aria-label="Место 1 на карте"');
    expect(html).toContain('aria-label="Снять фото для места 2"');
    expect(html).toContain('aria-label="Описание места 1"');
    expect(html).toContain('title="1_1.jpg"');
    expect(html).toContain('title="2_2.jpg"');
    expect(html).toContain("/preview?thumbnail=true");
    expect(html).not.toContain("Кадр.jpg");
    expect(html).not.toContain("Удалить местоположение");
    expect(html).not.toContain("Экспорт места");
    expect(html.match(/aria-label="Экспорт мест"/g)).toHaveLength(1);
    expect(html).not.toContain('location_id=');
    expect(html).not.toContain('<details class="note-book" open');
  });

  it("разрешает скачать архив и удалить все вложения, когда есть файлы", () => {
    const file = { id: "1", original_name: "карта.tif", size_bytes: 123, download_url: "/отдельный-файл", mark: null };
    const html = renderToStaticMarkup(<PersonalNoteEditor {...props} attachments={[file]} />);
    expect(html).toContain('href="/api/v1/personal-note/attachments/download"');
    expect(html).toContain('href="/отдельный-файл"');
    expect(html).toContain("Скачать все файлы");
    expect(html).toMatch(/<button type="button" class="danger">[^]*?Удалить все файлы и места/);
    const removing = renderToStaticMarkup(<PersonalNoteEditor {...props} attachments={[file]} busy="remove-all"
      fileProgress="Удаление файлов и мест…" />);
    expect(removing).not.toContain("/attachments/download");
    expect(removing).toContain("Удаление файлов и мест…");
  });

  it("разрешает удалить места без вложений", () => {
    const html = renderToStaticMarkup(<PersonalNoteEditor {...props} locations={[{
      id: "1", revision: 1, latitude: 0, longitude: 0, accuracy_m: null, address: "", comment: "",
      created_at: "2026-12-27T00:00:00Z", attachments: [],
    }]} />);
    expect(html).toMatch(/<button type="button" class="danger">[^]*?Удалить все файлы и места/);
  });

  it("открывает инструкцию по отправке мест только владельцу", () => {
    const slug = "mas-places";
    expect(renderToStaticMarkup(<NewsPage slug={slug} />)).toContain("Новость не найдена");
    const page = renderToStaticMarkup(<NewsPage slug={slug} showNoteUpdate />);
    expect(page).toContain("Экспорт → Выгрузки");
    expect(page).toContain("/news/private/mas-places.svg");
    expect(page).toContain('href="#/notes"');
  });

  it("показывает короткое обновление о вложениях только владельцу заметки", () => {
    const slug = "note-attachment-actions";
    expect(renderToStaticMarkup(<NewsPage slug={slug} />)).toContain("Новость не найдена");
    expect(renderToStaticMarkup(<NewsPage slug={slug} showNoteUpdate />)).toContain("Экспорт → Выгрузки");
  });

  it("разрешает сохранить очищенную заметку и явно помечает несохранённые изменения", () => {
    const html = renderToStaticMarkup(<PersonalNoteEditor {...props} dirty />);
    expect(html).toContain("Есть несохранённые изменения");
    expect(html).toMatch(/<button type="button" class="primary">/);
  });

  it("показывает сохранение и защищённые ссылки файлов; текст выводит без HTML", () => {
    const html = renderToStaticMarkup(<PersonalNoteEditor {...props} content="<script>текст</script>" busy="save" attachments={[{
      id: "файл", original_name: "<b>план.txt</b>", size_bytes: 123, mark: null,
      download_url: "/api/v1/personal-note/attachments/файл/download",
    }]} />);
    expect(html).toContain("Сохранение…");
    expect(html).toContain("&lt;script&gt;текст&lt;/script&gt;");
    expect(html).toContain("&lt;b&gt;план.txt&lt;/b&gt;");
    expect(html).toContain('download=""');
    expect(html).toContain('aria-label="Удалить файл &lt;b&gt;план.txt&lt;/b&gt;"');
    expect(html).toContain("Вложения сохраняются сразу");
  });
});
