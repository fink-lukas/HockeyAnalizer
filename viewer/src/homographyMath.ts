/** Client-side 3x3 homography inversion & exact visible-ice camera frustum polygon projection. */

export function invert3x3(m: number[]): number[] | null {
  if (m.length !== 9) return null;
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const inv = [A / det, D / det, G / det, B / det, E / det, H / det, C / det, F / det, I / det];
  const s = Math.abs(inv[8]) > 1e-9 ? inv[8] : 1.0;
  return inv.map((v) => v / s);
}

export function projectPoint(H: number[], x: number, y: number): { x: number; y: number; z: number } {
  const z = H[6] * x + H[7] * y + H[8];
  if (Math.abs(z) < 1e-9) return { x: NaN, y: NaN, z: 0 };
  return { x: (H[0] * x + H[1] * y + H[2]) / z, y: (H[3] * x + H[4] * y + H[5]) / z, z };
}

/**
 * Compute the exact visible portion of the 2D IIHF ice surface seen by the broadcast camera.
 *
 * Samples the 4 image borders and clips strictly against the camera's forward half-plane (above-horizon
 * sky/crowd rays where projective denominator flips sign are clipped cleanly to the horizon margin).
 */
export function computeVisibleIcePolygon(
  H_r2i: number[],
  imgW: number,
  imgH: number
): { x: number; y: number }[] | null {
  const H_i2r = invert3x3(H_r2i);
  if (!H_i2r) return null;

  // Determine the positive depth sign using the bottom-center of the frame (always on the ice!)
  const ref = projectPoint(H_i2r, imgW * 0.5, imgH * 0.78);
  if (!Number.isFinite(ref.x) || Math.abs(ref.z) < 1e-7) return null;
  const sign = ref.z >= 0 ? 1 : -1;

  // Sample densely around the video frame perimeter (clockwise)
  const rawPerimeter: [number, number][] = [];
  const N = 16;
  for (let k = 0; k < N; k++) rawPerimeter.push([(k / N) * imgW, 0]);
  for (let k = 0; k < N; k++) rawPerimeter.push([imgW, (k / N) * imgH]);
  for (let k = 0; k < N; k++) rawPerimeter.push([imgW * (1 - k / N), imgH]);
  for (let k = 0; k < N; k++) rawPerimeter.push([0, imgH * (1 - k / N)]);

  // Clip polygon in homogeneous image-to-rink space against signed_z >= eps (horizon plane!)
  const eps = 0.08 * Math.abs(ref.z);
  const evalSignedZ = (px: number, py: number) => sign * (H_i2r[6] * px + H_i2r[7] * py + H_i2r[8]);

  const clippedImg: [number, number][] = [];
  const len = rawPerimeter.length;
  for (let i = 0; i < len; i++) {
    const a = rawPerimeter[i];
    const b = rawPerimeter[(i + 1) % len];
    const za = evalSignedZ(a[0], a[1]);
    const zb = evalSignedZ(b[0], b[1]);
    const inA = za >= eps;
    const inB = zb >= eps;

    if (inA) clippedImg.push(a);
    if (inA !== inB) {
      const t = (eps - za) / (zb - za);
      clippedImg.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
    }
  }

  if (clippedImg.length < 3) return null;

  const poly: { x: number; y: number }[] = [];
  for (const [px, py] of clippedImg) {
    const p = projectPoint(H_i2r, px, py);
    if (Number.isFinite(p.x) && Number.isFinite(p.y)) {
      // Clamp extreme distant horizon coordinates gently so Canvas doesn't overflow
      poly.push({
        x: Math.max(-25, Math.min(85, p.x)),
        y: Math.max(-25, Math.min(55, p.y)),
      });
    }
  }
  return poly.length >= 3 ? poly : null;
}
