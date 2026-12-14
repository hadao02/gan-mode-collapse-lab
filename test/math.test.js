import test from 'node:test';
import assert from 'node:assert/strict';
import { allocation, gradients, pointDistances, modeMetrics, centers, validateTrajectory } from '../src/math.js';
const near = (a,b) => assert.ok(Math.abs(a-b)<1e-7, `${a} != ${b}`);
test('constructed allocations conserve mass; missing modes do not make total reverse KL zero', () => {
  for (let k=1;k<=8;k++) {
    const a=allocation(k); near(a.generated.reduce((x,y)=>x+y,0),1);
    near(a.generated.reduce((s,q,i)=>q?s+q*Math.log(q/a.target[i]):s,0),a.reverseKL);
    near(-a.generated.reduce((s,q)=>q?s+q*Math.log(q):s,0),a.entropy);
  }
  near(allocation(1).reverseKL,Math.log(8)); near(allocation(8).reverseKL,0);
});
test('loss derivatives agree with finite differences, including strongly rejected fakes', () => {
  for (const a of [-8,-4,0,4]) {
    const h=1e-5, mm=x=>-Math.log1p(Math.exp(x)), ns=x=>Math.log1p(Math.exp(-x));
    const g=gradients(a);
    near((mm(a+h)-mm(a-h))/(2*h),g.minimax);
    near((ns(a+h)-ns(a-h))/(2*h),g.nonSaturating);
  }
  assert.ok(Math.abs(gradients(-8).minimax)<.001); assert.ok(Math.abs(gradients(-8).nonSaturating)>.999);
});
test('point-mass JS has a discontinuity at equality while W1 tracks separation', () => {
  assert.deepEqual(pointDistances(0),{js:0,wasserstein:0});
  near(pointDistances(.001).js,Math.log(2)); near(pointDistances(3).js,Math.log(2)); near(pointDistances(-3).wasserstein,3);
});
test('coverage, off-mode fraction and conditional entropy are distinct', () => {
  const balanced=modeMetrics(centers); assert.equal(balanced.covered,8); near(balanced.entropy,1); near(balanced.offMode,0);
  const collapsed=modeMetrics(Array(256).fill(centers[0])); assert.equal(collapsed.covered,1); near(collapsed.entropy,0);
  const off=modeMetrics(Array(256).fill([0,0])); assert.equal(off.covered,0); assert.equal(off.offMode,1); assert.equal(off.entropy,0);
});
function fixture(){
  const points=Array(256).fill(centers[0]), m=modeMetrics(points);
  return {schema_version:1,model:'vanilla',seed:42,dataset:'ring_of_8_gaussians_2d',config:{radius:2,mode_threshold:.35,coverage_fraction:.02},real_points:centers,
    snapshots:[{step:0,points,loss_G:null,loss_D:null,mode_counts:m.counts,modes_covered:m.covered,off_mode_fraction:m.offMode,normalized_entropy:m.entropy}]};
}
test('import accepts versioned exports and rejects fabricated counts, nonfinite coordinates, legacy and oversized data',()=>{
  assert.equal(validateTrajectory(fixture()).model,'vanilla');
  for (const mutate of [d=>d.schema_version=0,d=>d.model='dcgan',d=>d.snapshots[0].points[0]=[Infinity,0],d=>d.snapshots[0].mode_counts[0]=1,d=>d.snapshots.push(d.snapshots[0]),d=>d.real_points=Array(5000).fill([0,0]),d=>d.snapshots[0].loss_G='0',d=>d.snapshots[0].points[0]=[2,0,1]]) {
    const d=fixture();mutate(d);assert.throws(()=>validateTrajectory(d));
  }
});
test('undefined distributions fail explicitly', () => {
  for (const k of [0, -1, 1.5, 9, NaN]) assert.throws(() => allocation(k), RangeError);
  assert.throws(() => modeMetrics([]), RangeError);
});
test('rejects nonfinite separations',()=>assert.throws(()=>pointDistances(NaN), RangeError));
