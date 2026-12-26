import { MapPin } from "lucide-react";
import Map from "ol/Map";
import View from "ol/View";
import Zoom from "ol/control/Zoom";
import { defaults } from "ol/interaction/defaults";
import TileLayer from "ol/layer/Tile";
import { fromLonLat, toLonLat } from "ol/proj";
import OSM from "ol/source/OSM";
import { useLayoutEffect, useRef, useState } from "react";

import type { PhotoPoint } from "./utils/notePhoto";
import "ol/ol.css";

export function NotePositionMap({ point, expanded, onPick, onExpand }: {
  point: PhotoPoint | null;
  expanded: boolean;
  onPick: (point: PhotoPoint) => void;
  onExpand: () => void;
}) {
  const target = useRef<HTMLDivElement>(null);
  const mapRef = useRef<Map | null>(null);
  const syncing = useRef(false);
  const hasCenter = useRef(false);
  const [unavailable, setUnavailable] = useState(false);

  useLayoutEffect(() => {
    const source = new OSM();
    const view = new View({
      center: fromLonLat([87, 57]), zoom: 2, maxZoom: 20,
      enableRotation: false, constrainOnlyCenter: true,
    });
    const map = new Map({
      target: target.current!, view, layers: [new TileLayer({ source })],
      controls: expanded ? [new Zoom({ zoomInTipLabel: "Приблизить", zoomOutTipLabel: "Отдалить" })] : [],
      interactions: expanded ? defaults({ doubleClickZoom: false, pinchRotate: false }) : [],
    });
    mapRef.current = map;
    source.on("tileloaderror", () => setUnavailable(true));
    source.on("tileloadend", () => setUnavailable(false));
    if (expanded) {
      map.on("click", event => {
        view.cancelAnimations();
        view.setCenter(event.coordinate);
      });
      view.on("change:center", () => {
        const center = view.getCenter();
        if (!center || syncing.current) return;
        const [longitude, latitude] = toLonLat(center);
        hasCenter.current = true;
        onPick({ latitude, longitude });
      });
    }
    return () => {
      mapRef.current = null;
      hasCenter.current = false;
      map.dispose();
      source.dispose();
    };
  }, [expanded, onPick]);

  useLayoutEffect(() => {
    const view = mapRef.current?.getView();
    if (!view || !point) return;
    const [x, y] = fromLonLat([point.longitude, point.latitude]);
    const center = view.getCenter();
    // Не останавливаем жест перетаскивания и не принимаем обновление телефона за правку.
    if (center && Math.hypot(center[0] - x, center[1] - y) < 0.0001 && hasCenter.current) return;
    syncing.current = true;
    view.setCenter([x, y]);
    if (!hasCenter.current) view.setZoom(16);
    hasCenter.current = true;
    syncing.current = false;
  }, [point, expanded]);

  return <div className="note-map">
    <div className="note-map-layer" ref={target} aria-label="Карта местоположения" />
    {point && <MapPin className="note-map-pin" size={34} aria-hidden="true" />}
    {!expanded && <button type="button" className="note-map-expand" onClick={onExpand}>
      <span>{point ? "Уточнить на карте" : "Выбрать на карте"}</span>
    </button>}
    {unavailable && <span className="note-map-offline">Карта недоступна. Можно ввести координаты.</span>}
    <a className="note-map-credit" href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">
      © Участники OpenStreetMap
    </a>
  </div>;
}
