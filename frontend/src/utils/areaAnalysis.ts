import type { AnalysisCategory, AnalysisRequest } from "../api/types";

export const categories: { id: AnalysisCategory; name: string; color: string }[] = [
  { id: "school", name: "Школы", color: "#1261cb" },
  { id: "kindergarten", name: "Детские сады", color: "#008163" },
  { id: "playground", name: "Детские площадки", color: "#c02669" },
  { id: "police", name: "Полицейские участки", color: "#8145c6" },
  { id: "temple", name: "Храмы и церкви", color: "#cc5811" },
];

export const region = [35.1, 54.1, 40.3, 57.15];
export type LayerSetting = { enabled: boolean; radius: string };
export type Settings = Record<AnalysisCategory, LayerSetting>;

export function initialLayers(): Settings {
  return Object.fromEntries(categories.map(({ id }) => [id, { enabled: true, radius: "100" }])) as Settings;
}

export function enabledRadii(settings: Settings): AnalysisRequest["radii"] | null {
  const values: AnalysisRequest["radii"] = {};
  for (const { id } of categories) {
    if (!settings[id].enabled) continue;
    const value = Number(settings[id].radius);
    if (!Number.isInteger(value) || value < 1 || value > 5000) return null;
    values[id] = value;
  }
  return values;
}

export function searchCoordinates(value: string): [number, number] | null {
  const match = value.trim().match(/^(\d+(?:\.\d+)?)\s*[,;\s]\s*(\d+(?:\.\d+)?)$/);
  if (!match) return null;
  const [, latitude, longitude] = match.map(Number);
  return [longitude, latitude];
}
