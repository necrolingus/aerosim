// Phase 4: Galilean-Invariant Momentum-Exchange Force & Moment Integrator Shader (D3Q19)
// Performs parallel 64-thread workgroup reduction of (fx, fy, fz, mz) on GPU, shrinking CPU
// force readback & VRAM allocation by 64x with exact f32 summation.

struct ForceParams {
  nx: u32,
  ny: u32,
  nz: u32,
  totalCells: u32,
  boundaryCellCount: u32,
  dx: f32,
  dy: f32,
  dz: f32,
  originX: f32,
  originY: f32,
  originZ: f32,
  surfaceAreaRatio: f32,
};

@group(0) @binding(0) var<uniform> fParams: ForceParams;
@group(0) @binding(1) var<storage, read> fPostBoundary: array<f32>;
@group(0) @binding(2) var<storage, read> boundaryCellIndices: array<i32>;
@group(0) @binding(3) var<storage, read> boundaryQValues: array<f32>;
// Output per-workgroup summed (fx, fy, fz, mz) — 1 vec4<f32> per 64 boundary cells
@group(0) @binding(4) var<storage, read_write> forcePartialSums: array<vec4<f32>>;

var<workgroup> wgForces: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let bIdx = getGlobal1DIndex(gid);
  var fx = 0.0;
  var fy = 0.0;
  var fz = 0.0;
  var mz = 0.0;

  if (bIdx < fParams.boundaryCellCount) {
    let cellIdx = u32(boundaryCellIndices[bIdx]);
    let nx = fParams.nx;
    let ny = fParams.ny;
    let nz = fParams.nz;

    let ix = i32(cellIdx % nx);
    let rem = cellIdx / nx;
    let iy = i32(rem % ny);
    let iz = i32(rem / ny);

    let qBase = bIdx * 18u;
    for (var d = 1u; d <= 18u; d = d + 1u) {
      let q = boundaryQValues[qBase + (d - 1u)];
      if (q > 0.0) {
        let fOut = fPostBoundary[d * fParams.totalCells + cellIdx];
        let oppDir = OPP[d];
        let oppVec = vec3<i32>(CX[oppDir], CY[oppDir], CZ[oppDir]);
        let ffx = clamp(ix + oppVec.x, 0, i32(nx) - 1);
        let ffy = clamp(iy + oppVec.y, 0, i32(ny) - 1);
        let ffz = clamp(iz + oppVec.z, 0, i32(nz) - 1);
        let ffIdx = u32(ffx + i32(nx) * (ffy + i32(ny) * ffz));

        var fIn = fOut;
        if (q < 0.5) {
          let fOutNeighbor = fPostBoundary[d * fParams.totalCells + ffIdx];
          fIn = 2.0 * q * fOut + (1.0 - 2.0 * q) * fOutNeighbor;
        } else {
          let fInCurr = fPostBoundary[oppDir * fParams.totalCells + cellIdx];
          let inv2q = 1.0 / (2.0 * q);
          fIn = inv2q * fOut + (1.0 - inv2q) * fInCurr;
        }

        // Galilean-invariant momentum exchange (subtracting background hydrostatic pressure 2 * w_d * rho_0)
        let momTransfer = fOut + fIn - 2.0 * W[d];

        fx = fx + f32(CX[d]) * momTransfer;
        fy = fy + f32(CY[d]) * momTransfer;
        fz = fz + f32(CZ[d]) * momTransfer;
      }
    }

    // Pitching torque Mz = rx * fy - ry * fx in lattice units about model centroid
    let rx = (f32(ix) + 0.5) - 0.5 * f32(nx);
    let ry = (f32(iy) + 0.5) - 0.5 * f32(ny);
    mz = rx * fy - ry * fx;
  }

  wgForces[lid] = vec4<f32>(fx, fy, fz, mz);
  workgroupBarrier();

  for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) {
      wgForces[lid] = wgForces[lid] + wgForces[lid + stride];
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let wgIdx = wid.x + wid.y * 65535u;
    forcePartialSums[wgIdx] = wgForces[0];
  }
}
