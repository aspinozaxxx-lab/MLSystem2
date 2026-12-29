import Feature from "ol/Feature";
import GeoJSON from "ol/format/GeoJSON";
import Point from "ol/geom/Point";
import { fromExtent } from "ol/geom/Polygon";
import VectorLayer from "ol/layer/Vector";
import { fromLonLat, transformExtent } from "ol/proj";
import { getVectorContext } from "ol/render";
import VectorSource from "ol/source/Vector";
import { Circle, Fill, Stroke, Style } from "ol/style";

import type { AnalysisObject, AnalysisRequest, AnalysisResult } from "../api/types";
import { categories } from "./areaAnalysis";

const format = new GeoJSON({ featureProjection: "EPSG:3857" });
// В обзорном масштабе оставляем только мелкие точки без обводки.
const detailResolution = 3;
const mask = new Style({ fill: new Fill({ color: "#000" }) });

function dot(color: string, radius: number, outline = false) {
  return new Style({ zIndex: 3, image: new Circle({
    radius, fill: new Fill({ color }),
    stroke: outline ? new Stroke({ color: "#fff", width: 1.25 }) : undefined,
  }) });
}

const symbols = Object.fromEntries(categories.map(({ id, color }) => [id, {
  far: dot(color, 1.5),
  medium: dot(color, 2.5),
  near: dot(color, 4.5, true),
  area: new Style({ zIndex: 1, fill: new Fill({ color: color + "48" }), stroke: new Stroke({ color, width: 1.2 }) }),
  fence: [
    new Style({ zIndex: 2, stroke: new Stroke({ color: "#fff", width: 2.75 }) }),
    new Style({ zIndex: 2, stroke: new Stroke({ color, width: 1.75, lineDash: [6, 4], lineCap: "butt" }) }),
  ],
}]));

function objectFeatures(item: AnalysisObject) {
  const style = symbols[item.category];
  const point = new Feature({ geometry: new Point(fromLonLat(item.position)), item });
  point.setStyle((_, resolution) => resolution >= 8 ? style.far : resolution >= detailResolution ? style.medium : style.near);
  const features: Feature[] = [point];
  if (item.geometry.type !== "Point") {
    const area = new Feature({ geometry: format.readGeometry(item.geometry), item });
    area.setStyle((_, resolution) => resolution < detailResolution ? style.area : undefined);
    features.push(area);
  }
  if (item.enclosure) {
    const fence = new Feature({ geometry: format.readGeometry(item.enclosure), item });
    fence.setStyle((_, resolution) => resolution < detailResolution ? style.fence : undefined);
    features.push(fence);
  }
  return features;
}

function alpha(opacity: number) {
  return Math.round(255 * Math.min(1, opacity)).toString(16).padStart(2, "0");
}

export function createAnalysisLayers() {
  const zoneSource = new VectorSource({ wrapX: false });
  const objectSource = new VectorSource({ wrapX: false });
  // Отдельный холст нужен, чтобы вырезать зоны, не затрагивая подложку и подписи.
  const zones = new VectorLayer({ source: zoneSource, className: "analysis-zones", visible: false });
  const objects = new VectorLayer({ source: objectSource, className: "analysis-objects" });
  let inverse: Style | undefined;

  zones.on("postrender", event => {
    const context = event.context;
    const extent = zones.getExtent();
    if (!inverse || !extent || !(context instanceof CanvasRenderingContext2D)) return;
    // Все включённые зоны уже образуют непрозрачную маску, включая их пересечения.
    // Окрашиваем только остаток проверенного окна, даже при перемещении карты.
    const renderer = getVectorContext(event);
    context.save();
    context.globalCompositeOperation = "source-out";
    renderer.setStyle(inverse);
    renderer.drawGeometry(fromExtent(extent));
    context.restore();
  });

  function appearance(negative: boolean, transparency: number) {
    const opacity = 1 - transparency / 100;
    objects.setVisible(!negative);
    inverse = negative ? new Style({ fill: new Fill({ color: "#008972" + alpha(opacity) }) }) : undefined;
    if (negative) {
      zones.setStyle(mask);
      return;
    }
    const colors = Object.fromEntries(categories.map(({ id, color }) => {
      const fill = new Fill({ color: color + alpha(opacity) });
      const stroke = new Stroke({ color: color + alpha(opacity * 1.3), width: 0.75 });
      return [id, { overview: new Style({ fill }), detail: new Style({ fill, stroke }) }];
    }));
    zones.setStyle((feature, resolution) => {
      const style = colors[feature.get("category")];
      return resolution < detailResolution ? style.detail : style.overview;
    });
  }

  function clear() {
    zones.setVisible(false);
    zoneSource.clear(true);
    objectSource.clear(true);
  }

  function show(data: AnalysisResult, bounds: Omit<AnalysisRequest, "radii">) {
    if (data.zoom_in) return;
    const { west, south, east, north } = bounds;
    zones.setExtent(transformExtent([west, south, east, north], "EPSG:4326", "EPSG:3857"));
    zoneSource.addFeatures(Object.entries(data.zones ?? {}).map(([category, geometry]) =>
      new Feature({ category, geometry: format.readGeometry(geometry) })));
    objectSource.addFeatures(data.objects.flatMap(objectFeatures));
    zones.setVisible(true);
  }

  return { zones, objects, appearance, clear, show };
}
