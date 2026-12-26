// Короткая серия для неподвижных сцен. Храним один результат и текущий кадр.
type Level = { width: number; height: number; pixels: Uint8Array };

function pyramid({ width, height, data }: ImageData): Level[] {
  let pixels = new Uint8Array(width * height);
  for (let i = 0, k = 0; i < pixels.length; i++, k += 4) {
    pixels[i] = (data[k] + 2 * data[k + 1] + data[k + 2]) >> 2;
  }
  const levels = [{ width, height, pixels }];
  while (Math.max(width, height) > 320 && Math.min(width, height) >= 96) {
    const w = width >> 1, h = height >> 1;
    const next = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0, i = y * 2 * width; x < w; x++, i += 2) {
        next[y * w + x] = (pixels[i] + pixels[i + 1] + pixels[i + width] + pixels[i + width + 1] + 2) >> 2;
      }
    }
    width = w;
    height = h;
    pixels = next;
    levels.push({ width, height, pixels });
  }
  return levels;
}

// Ищем сдвиг на уменьшенном изображении, затем уточняем до целого пикселя.
// Ограничение ошибки отдельного пикселя уменьшает влияние движущихся предметов.
function offset(reference: Level[], frame: Level[]) {
  let candidates = [{ dx: 0, dy: 0, error: 0 }];
  for (let level = reference.length - 1; level >= 0; level--) {
    const { width, height, pixels } = reference[level];
    const other = frame[level].pixels;
    const coarse = level === reference.length - 1;
    const radius = coarse ? Math.min(10, Math.floor(Math.min(width, height) / 8)) : 2;
    const mx = Math.max(...candidates.map(p => Math.abs(p.dx))) * 2 + radius;
    const my = Math.max(...candidates.map(p => Math.abs(p.dy))) * 2 + radius;
    const sx = Math.ceil(width / 100), sy = Math.ceil(height / 72);
    const tested = new Set<number>();
    const matches = [];
    for (const { dx, dy } of candidates) {
      for (let v = dy * 2 - radius; v <= dy * 2 + radius; v++) {
        for (let u = dx * 2 - radius; u <= dx * 2 + radius; u++) {
          const shift = v * width + u;
          if (tested.has(shift)) continue;
          tested.add(shift);
          let sum = 0, n = 0;
          for (let y = my; y < height - my; y += sy) {
            for (let i = y * width + mx, end = (y + 1) * width - mx; i < end; i += sx) {
              sum += Math.min(40, Math.abs(pixels[i] - other[i + shift]));
              n++;
            }
          }
          const error = sum / n + .025 * (Math.abs(u) + Math.abs(v)) / 2 ** (reference.length - level - 1);
          matches.push({ dx: u, dy: v, error });
        }
      }
    }
    // У повторяющихся деталей несколько похожих совпадений. Уточняем их на следующем уровне.
    candidates = matches.sort((a, b) => a.error - b.error).slice(0, 4);
    const { dx, dy, error } = candidates[0];
    if (error > (coarse && level > 0 ? 9 : 18) ||
      (coarse && radius > 0 && Math.max(Math.abs(dx), Math.abs(dy)) === radius)) return null;
  }
  return candidates[0];
}

// Поднимаем тени с плавным переходом к исходным светам. Чёрная и белая точки остаются на месте.
const tones = Uint8ClampedArray.from({ length: 256 }, (_, x) => x + 2.5 * x * (1 - x / 255) ** 4);

export function nightStack(first: ImageData) {
  const { width, height, data } = first;
  const reference = pyramid(first);
  const counts = new Uint8Array(width * height).fill(1);
  return {
    add(frame: ImageData) {
      if (frame.width !== width || frame.height !== height) return false;
      const shift = offset(reference, pyramid(frame));
      if (!shift) return false;
      const { dx, dy } = shift;
      const source = frame.data;
      const delta = 4 * (dy * width + dx);
      for (let y = Math.max(0, -dy); y < Math.min(height, height - dy); y++) {
        const end = y * width + Math.min(width, width - dx);
        for (let p = y * width + Math.max(0, -dx); p < end; p++) {
          const i = p * 4, j = i + delta;
          const r = source[j] - data[i], g = source[j + 1] - data[i + 1], b = source[j + 2] - data[i + 2];
          // При движении внутри сцены не примешиваем второй контур к первому.
          if (Math.abs(r + 2 * g + b) > 84 || Math.max(Math.abs(r), Math.abs(g), Math.abs(b)) > 36) continue;
          const weight = 1 / ++counts[p];
          data[i] += r * weight;
          data[i + 1] += g * weight;
          data[i + 2] += b * weight;
        }
      }
      return true;
    },
    finish() {
      for (let i = 0; i < data.length; i += 4) {
        data[i] = tones[data[i]];
        data[i + 1] = tones[data[i + 1]];
        data[i + 2] = tones[data[i + 2]];
      }
      return first;
    },
  };
}

function nextFrame(video: HTMLVideoElement, until: number) {
  return new Promise<boolean>(resolve => {
    // У остановившейся камеры колбэк нового кадра может не прийти.
    const id = video.requestVideoFrameCallback(() => {
      window.clearTimeout(timer);
      resolve(true);
    });
    const timer = window.setTimeout(() => {
      video.cancelVideoFrameCallback(id);
      resolve(false);
    }, Math.max(0, until - performance.now()));
  });
}

export async function collectNightFrames(video: HTMLVideoElement, canvas: HTMLCanvasElement,
  progress: (fraction: number) => void) {
  const w = video.videoWidth, h = video.videoHeight;
  // Ограничиваем рабочую память на телефоне при потоке 4К.
  const scale = Math.min(1, Math.sqrt(4_000_000 / (w * h)));
  const width = canvas.width = Math.max(1, Math.round(w * scale));
  const height = canvas.height = Math.max(1, Math.round(h * scale));
  const ctx = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
  if (!ctx) throw new Error("Не удалось прочитать кадры камеры.");
  const read = () => {
    ctx.drawImage(video, 0, 0, width, height);
    return ctx.getImageData(0, 0, width, height);
  };
  const start = performance.now();
  const until = start + 1000;
  let last = start, mediaTime = video.currentTime;
  const stack = nightStack(read());
  const signalsFrames = typeof video.requestVideoFrameCallback === "function";
  let frames = 1;
  while (frames < 9 && performance.now() < until && !video.paused && !document.hidden) {
    if (signalsFrames) {
      if (!await nextFrame(video, until)) break;
    } else {
      await new Promise(resolve => window.setTimeout(resolve, 60));
    }
    const now = performance.now();
    if (now >= until || video.videoWidth !== w || video.videoHeight !== h || video.readyState < 2) break;
    progress((now - start) / 1000);
    if (now - last < 105 || (!signalsFrames && video.currentTime === mediaTime)) continue;
    last = now;
    mediaTime = video.currentTime;
    stack.add(read());
    frames++;
  }
  progress(1);
  ctx.putImageData(stack.finish(), 0, 0);
}
