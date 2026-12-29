import { Baby, Check, ChevronDown, Church, Crosshair, GraduationCap, LoaderCircle, Search, Shield, ToyBrick, X } from "lucide-react";
import Feature from "ol/Feature";
import Map from "ol/Map";
import View from "ol/View";
import ScaleLine from "ol/control/ScaleLine";
import Zoom from "ol/control/Zoom";
import GeoJSON from "ol/format/GeoJSON";
import Point from "ol/geom/Point";
import TileLayer from "ol/layer/Tile";
import VectorLayer from "ol/layer/Vector";
import { fromLonLat, transformExtent } from "ol/proj";
import OSM from "ol/source/OSM";
import VectorSource from "ol/source/Vector";
import { Circle, Fill, Stroke, Style } from "ol/style";
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from "react";

import { apiJson } from "./api/client";
import type { AnalysisCategory, AnalysisObject, AnalysisPlace, AnalysisRequest, AnalysisResult } from "./api/types";
import { categories, enabledRadii, initialLayers, region, searchCoordinates, type LayerSetting } from "./utils/areaAnalysis";
import "ol/ol.css";
import "./styles/analysis.css";

type Bounds = Omit<AnalysisRequest, "radii">;
const icons = { school: GraduationCap, kindergarten: Baby, playground: ToyBrick, police: Shield, temple: Church };
const home = { center: fromLonLat([37.613, 55.759]), zoom: 15.3 };
const format = new GeoJSON({ featureProjection: "EPSG:3857" });
const styles = Object.fromEntries(categories.map(({ id, color }) => [id, {
  zone: new Style({ zIndex: 1, fill: new Fill({ color: color + "22" }), stroke: new Stroke({ color: color + "cf", width: 1.6 }) }),
  area: new Style({ zIndex: 2, fill: new Fill({ color: color + "55" }), stroke: new Stroke({ color, width: 2 }) }),
  fence: [
    new Style({ zIndex: 3, stroke: new Stroke({ color: "#fff", width: 3.5 }) }),
    new Style({ zIndex: 3, stroke: new Stroke({ color, width: 2.5, lineDash: [6, 4], lineCap: "butt" }) }),
  ],
  dot: new Style({ zIndex: 4, image: new Circle({ radius: 5.5, fill: new Fill({ color }), stroke: new Stroke({ color: "#fff", width: 2 }) }) }),
}]));

function objectFeatures(item: AnalysisObject) {
  const style = styles[item.category];
  const point = new Feature({ geometry: new Point(fromLonLat(item.position)), item });
  point.setStyle(style.dot);
  const features: Feature[] = [point];
  if (item.geometry.type !== "Point") {
    const area = new Feature({ geometry: format.readGeometry(item.geometry), item });
    area.setStyle(style.area);
    features.push(area);
  }
  if (item.enclosure) {
    const fence = new Feature({ geometry: format.readGeometry(item.enclosure), item });
    fence.setStyle(style.fence);
    features.push(fence);
  }
  return features;
}

function PlaceSearch({ onSelect }: { onSelect: (position: number[]) => void }) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [results, setResults] = useState<AnalysisPlace[]>([]);
  const [status, setStatus] = useState("");
  const text = query.trim();

  useEffect(() => {
    setResults([]);
    setStatus("");
    if (!open || text.length < 2) return;
    const coordinates = searchCoordinates(text);
    if (coordinates) {
      const [x, y] = coordinates;
      if (x < region[0] || x > region[2] || y < region[1] || y > region[3]) {
        setStatus("Укажите широту и долготу в Москве или области.");
      } else setResults([{ name: text, district: "Перейти к точке", position: coordinates }]);
      return;
    }
    const controller = new AbortController();
    setStatus("Поиск…");
    const timer = window.setTimeout(async () => {
      try {
        const places = await apiJson<AnalysisPlace[]>("/analysis/places?q=" + encodeURIComponent(text), { signal: controller.signal });
        if (controller.signal.aborted) return;
        setResults(places);
        setStatus(places.length ? "" : "Место не найдено. Попробуйте координаты.");
      } catch {
        if (!controller.signal.aborted) setStatus("Поиск временно недоступен.");
      }
    }, 250);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [text, open]);

  const choose = (place: AnalysisPlace) => {
    setQuery(place.name);
    setOpen(false);
    onSelect(place.position);
  };
  return <form className="analysis-search" role="search" onSubmit={event => {
    event.preventDefault();
    if (results.length) choose(results[0]);
    else setOpen(true);
  }} onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false); }}
    onKeyDown={event => { if (event.key === "Escape") setOpen(false); }}>
    <Search size={18} />
    <input aria-label="Населённый пункт или координаты" placeholder="Город или широта, долгота" autoComplete="off"
      value={query} maxLength={100} onChange={event => { setOpen(true); setQuery(event.target.value); }}
      onFocus={event => { setOpen(true); event.target.select(); }} />
    {query && <button type="button" aria-label="Очистить поиск" onClick={() => { setQuery(""); setOpen(false); }}><X size={17} /></button>}
    {open && text.length >= 2 && <div className="analysis-options">
      {status && <p role="status">{status}</p>}
      {results.map((place, i) => <button key={i} type="button" onMouseDown={event => event.preventDefault()} onClick={() => choose(place)}>
        {place.name}<small>{place.district && place.district !== place.name ? place.district : place.position.slice().reverse().map(v => v.toFixed(4)).join(", ")}</small>
      </button>)}
    </div>}
  </form>;
}

export default function AnalysisPage() {
  const target = useRef<HTMLDivElement>(null);
  const view = useRef<View | null>(null);
  const [source] = useState(() => new VectorSource({ wrapX: false }));
  const [bounds, setBounds] = useState<Bounds>();
  const [settings, setSettings] = useState(initialLayers);
  const [result, setResult] = useState<AnalysisResult>();
  const [selected, setSelected] = useState<AnalysisObject>();
  const [error, setError] = useState(false);
  const [retry, setRetry] = useState(0);
  const [offline, setOffline] = useState(false);
  const [expanded, setExpanded] = useState(true);
  const radii = useMemo(() => enabledRadii(settings), [settings]);
  const active = categories.filter(({ id }) => settings[id].enabled).length;

  useLayoutEffect(() => {
    const base = new OSM();
    const camera = new View({
      ...home, maxZoom: 20, enableRotation: false,
      extent: transformExtent(region, "EPSG:4326", "EPSG:3857"), showFullExtent: true,
    });
    view.current = camera;
    const map = new Map({
      target: target.current!, view: camera,
      controls: [new ScaleLine({ units: "metric" }), new Zoom({ zoomInTipLabel: "Приблизить", zoomOutTipLabel: "Отдалить" })],
      layers: [new TileLayer({ source: base, className: "analysis-tiles" }), new VectorLayer({ source })],
    });
    base.on("tileloaderror", () => setOffline(true));
    base.on("tileloadend", () => setOffline(false));
    map.on("movestart", () => setSelected(undefined));
    map.on("moveend", () => {
      const [west, south, east, north] = transformExtent(camera.calculateExtent(map.getSize()), "EPSG:3857", "EPSG:4326");
      setBounds({ west, south, east, north });
    });
    map.on("singleclick", event => {
      setSelected(map.forEachFeatureAtPixel(event.pixel, f => f.get("item") as AnalysisObject, { hitTolerance: 4 }));
    });
    return () => { view.current = null; map.dispose(); base.dispose(); };
  }, [source]);

  useEffect(() => {
    source.clear(true);
    setSelected(undefined);
    setError(false);
    setResult(undefined);
    if (!bounds || !radii || !active) return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const data = await apiJson<AnalysisResult>("/analysis/zones", {
          method: "POST", body: { ...bounds, radii }, signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        const zones = Object.entries(data.zones ?? {}).map(([id, geometry]) => {
          const feature = new Feature(format.readGeometry(geometry));
          feature.setStyle(styles[id].zone);
          return feature;
        });
        source.addFeatures([...zones, ...data.objects.flatMap(objectFeatures)]);
        setResult(data);
      } catch {
        if (!controller.signal.aborted) setError(true);
      }
    }, 200);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [bounds, radii, active, source, retry]);

  const update = (id: AnalysisCategory, patch: Partial<LayerSetting>) =>
    setSettings(previous => ({ ...previous, [id]: { ...previous[id], ...patch } }));
  const changeAll = (patch: Partial<LayerSetting>) => setSettings(previous => {
    const next = { ...previous };
    for (const { id } of categories) next[id] = { ...previous[id], ...patch };
    return next;
  });
  const status = !active ? "Включите слой, чтобы увидеть зоны" : !radii ? "Укажите целое число от 1 до 5000 м"
    : error ? "Не удалось загрузить зоны" : !result ? "Загрузка зон…"
    : result.zoom_in ? "Приблизьте карту, чтобы увидеть зоны"
    : result.objects.length ? "" : "В этом окне объекты не найдены";
  const current = categories.find(c => c.id === selected?.category);

  return <section className="analysis-page ym-hide-content" aria-label="Анализ местности">
    <aside className={"analysis-panel" + (expanded ? "" : " collapsed")}>
      <header><div><h1>Анализ</h1><p>Москва и Московская область</p></div>
        <button type="button" className="analysis-collapse" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          Зоны · {active}<ChevronDown size={16} />
        </button>
      </header>
      <div className="analysis-settings">
        <div className="analysis-caption"><h2>Зоны вокруг объектов</h2>
          <button type="button" onClick={() => changeAll({ enabled: active !== categories.length })}>
            {active === categories.length ? "Скрыть все" : "Показать все"}
          </button>
        </div>
        {categories.map(({ id, color, name }) => {
          const Icon = icons[id];
          const { enabled, radius } = settings[id];
          const count = enabled && result && !result.zoom_in ? result.objects.filter(item => item.category === id).length : null;
          return <div key={id} className="analysis-row" style={{ "--layer-color": color } as CSSProperties}>
            <button type="button" className="analysis-toggle" role="switch" aria-checked={enabled} aria-label={name}
              onClick={() => update(id, { enabled: !enabled })}>
              <span className="analysis-check">{enabled && <Check size={14} strokeWidth={3} />}</span>
              <Icon size={19} /><span>{name}{count !== null && <small>{count}</small>}</span>
            </button>
            <label><input type="number" min={1} max={5000} inputMode="numeric" aria-label={"Радиус в метрах. " + name}
              disabled={!enabled} value={radius} onChange={event => update(id, { radius: event.target.value })} />м</label>
          </div>;
        })}
        <div className="analysis-presets">
          <span>Радиус для всех</span>
          {[50, 100, 200, 500].map(r => <button type="button" key={r} aria-pressed={categories.every(c => settings[c.id].radius === String(r))}
            onClick={() => changeAll({ radius: String(r) })}>{r} м</button>)}
        </div>
        <p className="analysis-hint">У храмов и полицейских участков пунктиром показана ограда, от которой отсчитан радиус. Без неё зона строится от контура объекта или точки.</p>
        <p className="analysis-date">Данные OpenStreetMap{result && " от " + result.data_date.split("-").reverse().join(".")}</p>
      </div>
    </aside>
    <div className="analysis-map">
      <div className="analysis-canvas" ref={target} tabIndex={0} aria-label="Карта зон" />
      <PlaceSearch onSelect={position => {
        target.current?.focus({ preventScroll: true });
        view.current?.animate({ center: fromLonLat(position), zoom: 15, duration: 400 });
      }} />
      <button className="analysis-home" type="button" title="К центру Москвы" aria-label="К центру Москвы"
        onClick={() => view.current?.animate({ ...home, duration: 400 })}>
        <Crosshair size={19} />
      </button>
      {(status || offline) && <div className="analysis-status" role="status">
        {!result && !error && radii && active > 0 && <LoaderCircle className="status-spinner" size={16} />}
        {status || "Подложка временно недоступна"}
        {error && <button type="button" onClick={() => setRetry(n => n + 1)}>Повторить</button>}
      </div>}
      {selected && current && <div className="analysis-selection" style={{ borderLeftColor: current.color }}>
        <div><strong>{selected.name || current.name}</strong>
          <small>{selected.name && current.name + " · "}{settings[selected.category].radius} м от {selected.enclosure ? "ограды" : selected.geometry.type === "Point" ? "точки" : "границы"}</small></div>
        <button type="button" aria-label="Закрыть сведения" onClick={() => setSelected(undefined)}><X size={18} /></button>
      </div>}
      <a className="analysis-credit" href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">© Участники OpenStreetMap</a>
    </div>
  </section>;
}
