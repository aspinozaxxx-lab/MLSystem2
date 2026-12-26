type Point = { x: number; y: number };
type Size = { w: number; h: number };
type View = Point & { scale: number };

// Координаты в окне просмотра отсчитываются от его центра, координаты метки — от угла кадра.
export function insetFrame(size: Size, view: View, mark: Point, enlargement: number) {
  const width = size.w * view.scale, height = size.h * view.scale;
  const side = Math.min(height, width * .44) / enlargement;
  const offset = (length: number, position: number) =>
    Math.min(length - side, Math.max(0, length * position - side / 2)) - length / 2;
  return { x: view.x + offset(width, mark.x), y: view.y + offset(height, mark.y), side };
}

export function focusMark(size: Size, mark: Point, scale: number): View {
  const offset = (length: number, position: number) => {
    const limit = length * (scale - 1) / 2;
    return Math.max(-limit, Math.min(limit, (.5 - position) * length * scale));
  };
  return { x: offset(size.w, mark.x), y: offset(size.h, mark.y), scale };
}
