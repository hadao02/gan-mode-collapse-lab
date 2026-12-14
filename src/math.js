export const MODELS = ['vanilla', 'cgan', 'normalized-mlp', 'wgangp'];
export const centers = Array.from({ length: 8 }, (_, i) => [2 * Math.cos(i * Math.PI / 4), 2 * Math.sin(i * Math.PI / 4)]);
export function allocation(k) {
  if (!Number.isInteger(k) || k < 1 || k > 8) throw new RangeError("Expected 1 to 8 modes");
  const target = Array(8).fill(1 / 8);
  const generated = target.map((_, i) => i < k ? 1 / k : 0);
  return { target, generated, entropy: Math.log(k), reverseKL: Math.log(8 / k) };
}
export function gradients(a) {
  const d = 1 / (1 + Math.exp(-a));
  return { d, minimax: -d, nonSaturating: d - 1 };
}
export function pointDistances(theta) {
  if (!Number.isFinite(theta)) throw new RangeError("Expected finite separation");
  return { js: theta === 0 ? 0 : Math.log(2), wasserstein: Math.abs(theta) };
}
export function modeMetrics(points) {
  if (!Array.isArray(points) || !points.length) throw new RangeError("Expected a nonempty point array");
  const counts = Array(8).fill(0);
  for (const [x, y] of points) {
    const distances = centers.map(([cx, cy]) => Math.hypot(x - cx, y - cy));
    const distance = Math.min(...distances);
    if (distance < 0.35) counts[distances.indexOf(distance)]++;
  }
  const valid = counts.reduce((a, b) => a + b, 0);
  const entropy = valid ? -counts.reduce((sum, n) => n ? sum + n / valid * Math.log(n / valid) : sum, 0) / Math.log(8) : 0;
  return { counts, covered: counts.filter(n => n > points.length * 0.02).length, offMode: 1 - valid / points.length, entropy };
}
const finite = v => typeof v === 'number' && Number.isFinite(v);
// Only the versioned exporter contract is accepted; arbitrary JSON is never rendered as HTML.
export function validateTrajectory(data) {
  const fail = () => { throw new Error('Expected a version-1 2D ring trajectory.'); };
  if (!data || data.schema_version !== 1 || data.dataset !== 'ring_of_8_gaussians_2d' || !MODELS.includes(data.model) || !Number.isInteger(data.seed) || !data.config || data.config.radius !== 2 || data.config.mode_threshold !== 0.35 || data.config.coverage_fraction !== 0.02) fail();
  const point = p => Array.isArray(p) && p.length === 2 && p.every(v => finite(v) && Math.abs(v) <= 10000);
  if (!Array.isArray(data.real_points) || data.real_points.length < 8 || data.real_points.length > 4096 || !data.real_points.every(point)) fail();
  if (!Array.isArray(data.snapshots) || !data.snapshots.length || data.snapshots.length > 501) fail();
  let previous = -1;
  for (const s of data.snapshots) {
    if (!s || !Number.isInteger(s.step) || s.step <= previous || !Array.isArray(s.points) || s.points.length < 8 || s.points.length > 4096 || !s.points.every(point)) fail();
    if (!(s.loss_G === null || finite(s.loss_G)) || !(s.loss_D === null || finite(s.loss_D))) fail();
    previous = s.step;
    const m = modeMetrics(s.points);
    if (!Array.isArray(s.mode_counts) || s.mode_counts.length !== 8 || s.mode_counts.some((n, i) => n !== m.counts[i]) || s.modes_covered !== m.covered || !finite(s.off_mode_fraction) || Math.abs(s.off_mode_fraction - m.offMode) > 0.00001 || !finite(s.normalized_entropy) || Math.abs(s.normalized_entropy - m.entropy) > 0.00001) fail();
  }
  return data;
}
