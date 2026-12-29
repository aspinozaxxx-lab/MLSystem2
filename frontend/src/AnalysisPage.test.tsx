import type { Circle, Style } from "ol/style";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import AnalysisPage from "./AnalysisPage";
import { NewsPage, NewsSection } from "./News";
import type { AnalysisResult } from "./api/types";
import { createAnalysisLayers } from "./utils/analysisLayers";
import { enabledRadii, initialLayers, searchCoordinates } from "./utils/areaAnalysis";
import { usagePageForRoute } from "./utils/usage";

describe("Анализ местности", () => {
  it("открывает карту на весь экран, оставляя поиск и настройки свёрнутыми", () => {
    const html = renderToStaticMarkup(<AnalysisPage />);
    expect(html).toContain("analysis-fullscreen");
    expect(html).toContain('aria-label="Показать меню Гровики"');
    expect(html).toMatch(/<button[^>]*aria-label="Поиск на карте"[^>]*aria-expanded="false"/);
    expect(html).toMatch(/<button[^>]*aria-label="Фильтры и настройки"[^>]*aria-expanded="false"/);
    expect(html).toMatch(/<button[^>]*aria-pressed="false"[^>]*aria-label="Негатив"/);
    expect(html).toMatch(/<aside[^>]*id="analysis-panel"[^>]*hidden/);
    expect(html).not.toContain('role="search"');
  });

  it("предлагает пять независимых слоёв и размеры в метрах", () => {
    const html = renderToStaticMarkup(<AnalysisPage />);
    expect(html.match(/role="switch"/g)).toHaveLength(5);
    expect(html.match(/type="number"/g)).toHaveLength(5);
    expect(html).toMatch(/type="range"[^>]*min="0"[^>]*max="100"[^>]*aria-label="Прозрачность зон"/);
    for (const name of ["Школы", "Детские сады", "Детские площадки", "Полицейские участки", "Храмы и церкви"]) {
      expect(html).toContain(name);
    }
    expect(usagePageForRoute(["analysis"])).toBe("analysis");
  });

  it("пропускает выключенные слои и проверяет радиусы до обращения к серверу", () => {
    const settings = initialLayers();
    settings.school.radius = "1";
    settings.police.radius = "5000";
    settings.temple = { enabled: false, radius: "" };
    settings.playground.radius = "75";
    expect(enabledRadii(settings)).toEqual({ school: 1, police: 5000, kindergarten: 100, playground: 75 });
    for (const bad of ["", "0", "12.5", "5001"]) {
      settings.school.radius = bad;
      expect(enabledRadii(settings)).toBeNull();
    }
  });

  it("принимает координаты в привычном порядке широта, долгота", () => {
    expect(searchCoordinates("55.7603, 37.6181")).toEqual([37.6181, 55.7603]);
    expect(searchCoordinates("55.76 37.61")).toEqual([37.61, 55.76]);
    expect(searchCoordinates("Королёв")).toBeNull();
  });

  it("не публикует новость о карте даже для владельца", () => {
    const slug = "area-analysis";
    expect(renderToStaticMarkup(<NewsSection />)).not.toContain(slug);
    expect(renderToStaticMarkup(<NewsSection showNoteUpdate />)).not.toContain(slug);
    expect(renderToStaticMarkup(<NewsPage slug={slug} />)).toContain("Новость не найдена");
    expect(renderToStaticMarkup(<NewsPage slug={slug} showNoteUpdate />)).toContain("Новость не найдена");
  });
});

describe("Отображение зон", () => {
  const bounds = { west: 37.59, east: 37.61, south: 55.74, north: 55.76 };
  const area = { type: "Polygon", coordinates: [[[37.6, 55.75], [37.6, 55.751], [37.601, 55.75], [37.6, 55.75]]] };
  const data: AnalysisResult = {
    data_date: "2026-12-29", zoom_in: false, zones: { temple: area },
    objects: [{ id: "1", name: "Храм", category: "temple", geometry: area, enclosure: area, position: [37.6, 55.75] }],
  };

  it("уменьшает точки и скрывает обводки, здания и ограды при отдалении", () => {
    const layers = createAnalysisLayers();
    layers.appearance(false, 85);
    layers.show(data, bounds);
    const features = layers.objects.getSource()!.getFeatures();
    const point = features.find(f => f.getGeometry()?.getType() === "Point")!;
    const icon = (resolution: number) => (point.getStyleFunction()!(point, resolution) as Style).getImage() as Circle;
    expect(icon(10).getRadius()).toBeLessThan(icon(4).getRadius());
    expect(icon(4).getRadius()).toBeLessThan(icon(2).getRadius());
    expect(icon(4).getStroke()).toBeNull();
    for (const feature of features.filter(f => f !== point)) {
      expect(feature.getStyleFunction()!(feature, 4)).toBeUndefined();
      expect(feature.getStyleFunction()!(feature, 2)).toBeTruthy();
    }
    const zone = layers.zones.getSource()!.getFeatures()[0];
    const style = (resolution: number) => layers.zones.getStyleFunction()!(zone, resolution) as Style;
    expect(style(4).getStroke()).toBeNull();
    expect(style(2).getStroke()?.getWidth()).toBeLessThan(1);
    layers.appearance(false, 100);
    expect(style(2).getFill()?.getColor()).toMatch(/00$/);
    expect(style(2).getStroke()?.getColor()).toMatch(/00$/);
  });

  it("для негатива скрывает объекты и использует только рассчитанное окно", () => {
    const layers = createAnalysisLayers();
    layers.appearance(true, 85);
    expect(layers.zones.getVisible()).toBe(false);
    layers.show(data, bounds);
    const source = layers.zones.getSource()!;
    expect(layers.zones.getExtent()).toHaveLength(4);
    expect(layers.objects.getVisible()).toBe(false);
    expect(source.getFeatures()).toHaveLength(1);
    layers.appearance(false, 50);
    expect(layers.objects.getVisible()).toBe(true);
    expect(source.getFeatures()).toHaveLength(1);
    layers.clear();
    layers.appearance(true, 50);
    layers.show({ ...data, zoom_in: true }, bounds);
    expect(layers.zones.getVisible()).toBe(false);
    expect(source.getFeatures()).toHaveLength(0);
  });
});
