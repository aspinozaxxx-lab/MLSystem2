import { Baby, Check, Church, Contrast, Crosshair, GraduationCap, LoaderCircle, Maximize2, Menu, Search, Shield, SlidersHorizontal, ToyBrick, X } from "lucide-react";
import Map from "ol/Map";
import View from "ol/View";
import ScaleLine from "ol/control/ScaleLine";
import Zoom from "ol/control/Zoom";
import TileLayer from "ol/layer/Tile";
import { fromLonLat, transformExtent } from "ol/proj";
import OSM from "ol/source/OSM";
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from "react";

import { apiJson } from "./api/client";
import type { AnalysisCategory, AnalysisObject, AnalysisPlace, AnalysisRequest, AnalysisResult } from "./api/types";
import { categories, enabledRadii, initialLayers, region, searchCoordinates, type LayerSetting } from "./utils/areaAnalysis";
import { createAnalysisLayers } from "./utils/analysisLayers";
import "ol/ol.css";
import "./styles/analysis.css";

type Bounds = Omit<AnalysisRequest, "radii">;
const icons = { school: GraduationCap, kindergarten: Baby, playground: ToyBrick, police: Shield, temple: Church };
const home = { center: fromLonLat([37.613, 55.759]), zoom: 15.3 };

function PlaceSearch({ open, onClose, onSelect }: {
  open: boolean; onClose: () => void; onSelect: (position: number[]) => void;
}) {
  const [query, setQuery] = useState("");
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
    onSelect(place.position);
  };
  if (!open) return null;
  return <form id="analysis-search" className="analysis-search" role="search" onSubmit={event => {
    event.preventDefault();
    if (results.length) choose(results[0]);
  }}>
    <input type="text" aria-label="Населённый пункт или координаты" placeholder="Город или координаты" autoComplete="off"
      autoFocus enterKeyHint="search" value={query} maxLength={100} onChange={event => setQuery(event.target.value)}
      onFocus={event => event.target.select()} />
    <button type="button" aria-label="Закрыть поиск" onClick={() => { setQuery(""); onClose(); }}><X size={18} /></button>
    {text.length >= 2 && <div className="analysis-options">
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
  const controls = useRef<HTMLDivElement>(null);
  const [layers] = useState(createAnalysisLayers);
  const [negative, setNegative] = useState(false);
  const [transparency, setTransparency] = useState(85);
  const [bounds, setBounds] = useState<Bounds>();
  const [settings, setSettings] = useState(initialLayers);
  const [result, setResult] = useState<AnalysisResult>();
  const [selected, setSelected] = useState<AnalysisObject>();
  const [error, setError] = useState(false);
  const [retry, setRetry] = useState(0);
  const [offline, setOffline] = useState(false);
  const [menuVisible, setMenuVisible] = useState(false);
  const [tool, setTool] = useState<"search" | "filters" | null>(null);
  const radii = useMemo(() => enabledRadii(settings), [settings]);
  const active = categories.filter(({ id }) => settings[id].enabled).length;

  const closeTool = () => {
    controls.current?.querySelector<HTMLButtonElement>('button[aria-expanded="true"]')?.focus({ preventScroll: true });
    setTool(null);
  };

  // На телефоне клавиатура может перекрывать карту, не меняя высоту страницы.
  // Подстраиваем только панель, чтобы не сдвигать карту и не запрашивать зоны заново.
  useLayoutEffect(() => {
    const viewport = window.visualViewport;
    const tools = controls.current;
    const canvas = target.current;
    if (!tool || !viewport || !tools || !canvas) return;
    const fit = () => {
      const bounds = canvas.getBoundingClientRect();
      const top = Math.max(bounds.top, viewport.offsetTop);
      const bottom = Math.min(bounds.bottom, viewport.offsetTop + viewport.height);
      tools.style.top = (top - bounds.top) + "px";
      tools.style.setProperty("--tool-room", Math.max(0, bottom - top) + "px");
      const input = document.activeElement;
      if (input instanceof HTMLInputElement && input.type === "number" && tools.contains(input)) {
        input.scrollIntoView({ block: "nearest" });
      }
    };
    fit();
    viewport.addEventListener("resize", fit);
    viewport.addEventListener("scroll", fit);
    return () => {
      tools.style.removeProperty("top");
      tools.style.removeProperty("--tool-room");
      viewport.removeEventListener("resize", fit);
      viewport.removeEventListener("scroll", fit);
    };
  }, [tool]);

  useEffect(() => {
    if (!tool) return;
    const outside = (event: Event) => {
      if (!controls.current?.contains(event.target as Node)) setTool(null);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") closeTool();
    };
    document.addEventListener("pointerdown", outside, true);
    document.addEventListener("focusin", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside, true);
      document.removeEventListener("focusin", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [tool]);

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
      layers: [new TileLayer({ source: base, className: "analysis-tiles" }), layers.zones, layers.objects],
    });
    base.on("tileloaderror", () => setOffline(true));
    base.on("tileloadend", () => setOffline(false));
    map.on("movestart", () => setSelected(undefined));
    map.on("moveend", () => {
      const [west, south, east, north] = transformExtent(camera.calculateExtent(map.getSize()), "EPSG:3857", "EPSG:4326");
      setBounds({ west, south, east, north });
    });
    map.on("singleclick", event => {
      setSelected(map.forEachFeatureAtPixel(event.pixel, f => f.get("item") as AnalysisObject, {
        hitTolerance: 6, layerFilter: layer => layer === layers.objects,
      }));
    });
    return () => { view.current = null; map.dispose(); base.dispose(); };
  }, [layers]);

  useLayoutEffect(() => {
    layers.appearance(negative, transparency);
  }, [layers, negative, transparency]);

  useEffect(() => {
    layers.clear();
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
        layers.show(data, bounds);
        setResult(data);
      } catch {
        if (!controller.signal.aborted) setError(true);
      }
    }, 200);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [bounds, radii, active, layers, retry]);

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

  const menuLabel = menuVisible ? "Развернуть карту на весь экран" : "Показать меню Гровики";
  return <section className={"analysis-page ym-hide-content" + (menuVisible ? "" : " analysis-fullscreen")} aria-label="Анализ местности">
    <div className="analysis-canvas" ref={target} tabIndex={0} aria-label="Карта зон" />
    <button className="analysis-control analysis-menu" type="button" aria-label={menuLabel} title={menuLabel}
      aria-expanded={menuVisible} onClick={() => setMenuVisible(!menuVisible)}>
      {menuVisible ? <Maximize2 size={20} /> : <Menu size={21} />}
    </button>
    <div ref={controls} className="analysis-tools">
      <button type="button" className="analysis-control analysis-find" aria-label="Поиск на карте" title="Поиск на карте"
        aria-expanded={tool === "search"} aria-controls={tool === "search" ? "analysis-search" : undefined}
        onClick={() => setTool(tool === "search" ? null : "search")}>
        <Search size={20} />
      </button>
      <PlaceSearch open={tool === "search"} onClose={closeTool} onSelect={position => {
        setTool(null);
        target.current?.focus({ preventScroll: true });
        view.current?.animate({ center: fromLonLat(position), zoom: 15, duration: 400 });
      }} />
      <button type="button" className="analysis-control analysis-filters" title="Фильтры и настройки"
        aria-label="Фильтры и настройки" aria-controls="analysis-panel" aria-expanded={tool === "filters"}
        onClick={() => setTool(tool === "filters" ? null : "filters")}>
        <SlidersHorizontal size={20} />
      </button>
      <aside className="analysis-panel" id="analysis-panel" hidden={tool !== "filters"} aria-label="Настройки зон">
        <header><div><h1>Анализ</h1><p>Москва и Московская область</p></div>
          <button type="button" aria-label="Закрыть настройки" onClick={closeTool}><X size={19} /></button>
        </header>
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
        {!radii && <p className="analysis-warning" role="status">{status}</p>}
        <label className="analysis-transparency">
          Прозрачность зон
          <input type="range" min="0" max="100" step="1" value={transparency} aria-label="Прозрачность зон"
            aria-valuetext={transparency + "%"} onChange={event => setTransparency(event.target.valueAsNumber)} />
          <span>{transparency}%</span>
        </label>
        <p className="analysis-hint">{negative
          ? "В режиме «Негатив» подсвечены только места вне всех включённых зон."
          : "При приближении пунктиром показана ограда. Без неё радиус отсчитывается от контура объекта или точки."}</p>
        <p className="analysis-date">Данные OpenStreetMap{result && " от " + result.data_date.split("-").reverse().join(".")}</p>
      </aside>
    </div>
    <button className="analysis-control analysis-negative" type="button" aria-pressed={negative} aria-label="Негатив"
      title={negative ? "Вернуть цветные зоны" : "Негатив · Подсветить места вне зон"}
      onClick={() => { setSelected(undefined); setNegative(!negative); }}>
      <Contrast size={20} />
    </button>
    <button className="analysis-control analysis-home" type="button" title="К центру Москвы" aria-label="К центру Москвы"
      onClick={() => view.current?.animate({ ...home, duration: 400 })}>
      <Crosshair size={19} />
    </button>
    {(status || offline) && (radii || tool !== "filters") && <div className="analysis-status" role="status">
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
  </section>;
}
