// Phase 5 GPU Accelerator: Hunt et al. (1988) Q-Criterion & Coherent Vortex Core Compaction
// Computes exact finite-difference velocity gradient tensor, Q = 0.5 * (||Omega||^2 - ||S||^2),
// and vorticity vector omega = curl(u) directly on GPU, then compacts active instances (<= maxInstances)
// so CPU readback drops from 16-175 MB to <= 256 KB.

struct VortexParams {
  nx: u32,
  ny: u32,
  nz: u32,
  totalCells: u32,
  dx: f32,
  threshold: f32,
  maxInstances: u32,
  _pad: u32,
};

struct VortexStats {
  maxQBits: atomic<u32>,
  maxOmegaBits: atomic<u32>,
  instanceCount: atomic<u32>,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> vParams: VortexParams;
@group(0) @binding(1) var<storage, read> cellFlags: array<u32>;
@group(0) @binding(2) var<storage, read> macroField: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vortexField: array<vec4<f32>>; // (ox, oy, oz, qVal)
@group(0) @binding(4) var<storage, read_write> stats: VortexStats;
@group(0) @binding(5) var<storage, read_write> instancesOut: array<vec4<f32>>; // 2 vec4s per instance

var<workgroup> wgMaxQ: array<f32, 64>;
var<workgroup> wgMaxOmega: array<f32, 64>;

@compute @workgroup_size(64)
fn computeQAndMax(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32
) {
  let idx = getGlobal1DIndex(gid);
  var localQ = 0.0;
  var localOmMag = 0.0;

  if (idx < vParams.totalCells) {
    let flag = cellFlags[idx];
    if (flag == 1u) {
      vortexField[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    } else {
      let nx = vParams.nx;
      let ny = vParams.ny;
      let nz = vParams.nz;
      let dx = vParams.dx;
      let inv2dx = 1.0 / (2.0 * dx);

      let ix = idx % nx;
      let rem = idx / nx;
      let iy = rem % ny;
      let iz = rem / ny;

      let xPrev = select(0u, ix - 1u, ix > 0u);
      let xNext = min(nx - 1u, ix + 1u);
      let yPrev = select(0u, iy - 1u, iy > 0u);
      let yNext = min(ny - 1u, iy + 1u);
      let zPrev = select(0u, iz - 1u, iz > 0u);
      let zNext = min(nz - 1u, iz + 1u);

      let dxScale = select(inv2dx, 1.0 / (f32(xNext - xPrev) * dx), xNext > xPrev);
      let dyScale = select(inv2dx, 1.0 / (f32(yNext - yPrev) * dx), yNext > yPrev);
      let dzScale = select(inv2dx, 1.0 / (f32(zNext - zPrev) * dx), zNext > zPrev);

      let uXP = macroField[xNext + nx * (iy + ny * iz)].xyz;
      let uXM = macroField[xPrev + nx * (iy + ny * iz)].xyz;
      let uYP = macroField[ix + nx * (yNext + ny * iz)].xyz;
      let uYM = macroField[ix + nx * (yPrev + ny * iz)].xyz;
      let uZP = macroField[ix + nx * (iy + ny * zNext)].xyz;
      let uZM = macroField[ix + nx * (iy + ny * zPrev)].xyz;

      let dux_dx = (uXP.x - uXM.x) * dxScale;
      let dux_dy = (uYP.x - uYM.x) * dyScale;
      let dux_dz = (uZP.x - uZM.x) * dzScale;

      let duy_dx = (uXP.y - uXM.y) * dxScale;
      let duy_dy = (uYP.y - uYM.y) * dyScale;
      let duy_dz = (uZP.y - uZM.y) * dzScale;

      let duz_dx = (uXP.z - uXM.z) * dxScale;
      let duz_dy = (uYP.z - uYM.z) * dyScale;
      let duz_dz = (uZP.z - uZM.z) * dzScale;

      // Symmetric strain rate tensor S_ij
      let S11 = dux_dx;
      let S22 = duy_dy;
      let S33 = duz_dz;
      let S12 = 0.5 * (dux_dy + duy_dx);
      let S13 = 0.5 * (dux_dz + duz_dx);
      let S23 = 0.5 * (duy_dz + duz_dy);
      let normS_sq = S11 * S11 + S22 * S22 + S33 * S33 + 2.0 * (S12 * S12 + S13 * S13 + S23 * S23);

      // Anti-symmetric spin tensor Omega_ij
      let Om12 = 0.5 * (dux_dy - duy_dx);
      let Om13 = 0.5 * (dux_dz - duz_dx);
      let Om23 = 0.5 * (duy_dz - duz_dy);
      let normOm_sq = 2.0 * (Om12 * Om12 + Om13 * Om13 + Om23 * Om23);

      let qVal = 0.5 * (normOm_sq - normS_sq);

      // Vorticity vector omega = curl(u)
      let ox = duz_dy - duy_dz;
      let oy = dux_dz - duz_dx;
      let oz = duy_dx - dux_dy;
      let omMag = sqrt(ox * ox + oy * oy + oz * oz);

      vortexField[idx] = vec4<f32>(ox, oy, oz, qVal);
      localQ = max(0.0, qVal);
      localOmMag = omMag;
    }
  }

  wgMaxQ[lid] = localQ;
  wgMaxOmega[lid] = localOmMag;
  workgroupBarrier();

  for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) {
      wgMaxQ[lid] = max(wgMaxQ[lid], wgMaxQ[lid + stride]);
      wgMaxOmega[lid] = max(wgMaxOmega[lid], wgMaxOmega[lid + stride]);
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    if (wgMaxQ[0] > 0.0 && wgMaxQ[0] < 1e30) {
      atomicMax(&stats.maxQBits, bitcast<u32>(wgMaxQ[0]));
    }
    if (wgMaxOmega[0] > 0.0 && wgMaxOmega[0] < 1e30) {
      atomicMax(&stats.maxOmegaBits, bitcast<u32>(wgMaxOmega[0]));
    }
  }
}

@compute @workgroup_size(64)
fn compactVortex(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = getGlobal1DIndex(gid);
  if (idx >= vParams.totalCells) {
    return;
  }

  let nx = vParams.nx;
  let ny = vParams.ny;
  let nz = vParams.nz;

  let ix = idx % nx;
  let rem = idx / nx;
  let iy = rem % ny;
  let iz = rem / ny;

  if (ix == 0u || ix >= nx - 1u || iy == 0u || iy >= ny - 1u || iz == 0u || iz >= nz - 1u) {
    return;
  }

  if (cellFlags[idx] == 1u) {
    return;
  }

  let maxQ = max(1e-6, bitcast<f32>(atomicLoad(&stats.maxQBits)));
  let cutoffQ = vParams.threshold * maxQ;

  let v = vortexField[idx];
  let qVal = v.w;
  if (qVal < cutoffQ) {
    return;
  }

  let omMag = length(v.xyz);
  if (omMag < 1e-5) {
    return;
  }

  let slot = atomicAdd(&stats.instanceCount, 1u);
  if (slot < vParams.maxInstances) {
    instancesOut[slot * 2u] = vec4<f32>(f32(ix), f32(iy), f32(iz), qVal);
    instancesOut[slot * 2u + 1u] = vec4<f32>(v.x, v.y, v.z, omMag);
  }
}
