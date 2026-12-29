import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import AnalysisPage from "./AnalysisPage";
import { NewsPage, NewsSection } from "./News";
import { enabledRadii, initialLayers, searchCoordinates } from "./utils/areaAnalysis";
import { usagePageForRoute } from "./utils/usage";

describe("Анализ местности", () => {
  it("предлагает четыре независимых слоя и размеры в метрах", () => {
    const html = renderToStaticMarkup(<AnalysisPage />);
    expect(html.match(/role="switch"/g)).toHaveLength(4);
    expect(html.match(/type="number"/g)).toHaveLength(4);
    for (const name of ["Школы", "Детские сады", "Полицейские участки", "Храмы и церкви"]) {
      expect(html).toContain(name);
    }
    expect(usagePageForRoute(["analysis"])).toBe("analysis");
  });

  it("пропускает выключенные слои и проверяет радиусы до обращения к серверу", () => {
    const settings = initialLayers();
    settings.school.radius = "1";
    settings.police.radius = "5000";
    settings.temple = { enabled: false, radius: "" };
    expect(enabledRadii(settings)).toEqual({ school: 1, police: 5000, kindergarten: 100 });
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

  it("показывает статью и переход к карте только владельцу", () => {
    const slug = "area-analysis";
    expect(renderToStaticMarkup(<NewsSection />)).not.toContain(slug);
    expect(renderToStaticMarkup(<NewsSection showPrivateNews />)).toContain("#/news/" + slug);
    expect(renderToStaticMarkup(<NewsPage slug={slug} />)).toContain("Новость не найдена");
    expect(renderToStaticMarkup(<NewsPage slug={slug} showPrivateNews />)).toContain('href="#/analysis"');
  });
});
