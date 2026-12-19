// Phase 3: D3Q19 Regularized / TRT Collision + Smagorinsky LES Sub-Grid Turbulence Shader
// Uses Structure-of-Arrays (SoA) memory layout: f[d * totalCells + idx] for coalesced GPU memory bandwidth.
// Optimized with 3D workgroups (8x4x2) for L2 cache locality and zero-array analytic second-moment projection.

struct SolverParams {
  nx: u32,
  ny: u32,
  nz: u32,
  totalCells: u32,
  uInlet: f32,
  nuLattice: f32,
  smagorinskyCs: f32,
  groundNoSlip: u32,
  stepIndex: u32,
  sliceAxis: u32,
  sliceIndex: u32,
  fieldMode: u32,
  domainBoundaryCount: u32,
  writeInteriorMacro: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: SolverParams;
@group(0) @binding(1) var<storage, read> cellFlags: array<u32>;
@group(0) @binding(2) var<storage, read> fSrc: array<f32>;
@group(0) @binding(3) var<storage, read_write> fDst: array<f32>;
@group(0) @binding(4) var<storage, read_write> macroField: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> boundaryIndexMap: array<i32>;
@group(0) @binding(6) var<storage, read> boundaryQValues: array<f32>;

@compute @workgroup_size(8, 4, 2)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = params.nx;
  let ny = params.ny;
  let nz = params.nz;
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
    return;
  }

  let ix = i32(gid.x);
  let iy = i32(gid.y);
  let iz = i32(gid.z);
  let idx = gid.x + nx * (gid.y + ny * gid.z);
  let totalCells = params.totalCells;

  let isNearDomainBoundary =
    gid.x <= 1u || gid.x >= nx - 2u ||
    gid.y == 0u || gid.y == ny - 1u ||
    gid.z == 0u || gid.z == nz - 1u;

  let flag = cellFlags[idx];
  if (flag == 1u) {
    // Solid interior cell
    if (params.writeInteriorMacro == 1u || isNearDomainBoundary) {
      macroField[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return;
  }

  // 1. Pull-stream distributions from neighbors (with Bouzidi curved-wall reflection on solid links)
  // Accumulate 0th, 1st, and 2nd moments directly in registers (no fLocal[19] or feq[19] local arrays!)
  var rho = 0.0;
  var ux = 0.0;
  var uy = 0.0;
  var uz = 0.0;
  var mXX = 0.0;
  var mYY = 0.0;
  var mZZ = 0.0;
  var mXY = 0.0;
  var mXZ = 0.0;
  var mYZ = 0.0;

  let bIdx = select(-1, boundaryIndexMap[idx], flag == 2u);
  let maxX = i32(nx) - 1;
  let maxY = i32(ny) - 1;
  let maxZ = i32(nz) - 1;

  for (var d = 0u; d < 19u; d = d + 1u) {
    let cxi = CX[d];
    let cyi = CY[d];
    let czi = CZ[d];
    let sx = clamp(ix - cxi, 0, maxX);
    let sy = clamp(iy - cyi, 0, maxY);
    let sz = clamp(iz - czi, 0, maxZ);
    let srcIdx = u32(sx) + nx * (u32(sy) + ny * u32(sz));

    var val = 0.0;
    if (d > 0u && cellFlags[srcIdx] == 1u) {
      let wallDir = OPP[d];
      var qEff = 0.5;
      if (bIdx >= 0) {
        let q = boundaryQValues[u32(bIdx) * 18u + (wallDir - 1u)];
        if (q > 0.0) {
          qEff = q;
        }
      }
      let fOutCurr = fSrc[wallDir * totalCells + idx];
      let ffx = clamp(ix + cxi, 0, maxX);
      let ffy = clamp(iy + cyi, 0, maxY);
      let ffz = clamp(iz + czi, 0, maxZ);
      let ffIdx = u32(ffx) + nx * (u32(ffy) + ny * u32(ffz));

      if (cellFlags[ffIdx] != 1u) {
        if (qEff < 0.5) {
          let fOutNeighbor = fSrc[wallDir * totalCells + ffIdx];
          val = 2.0 * qEff * fOutCurr + (1.0 - 2.0 * qEff) * fOutNeighbor;
        } else {
          let fInCurr = fSrc[d * totalCells + idx];
          let inv2q = 1.0 / (2.0 * qEff);
          val = inv2q * fOutCurr + (1.0 - inv2q) * fInCurr;
        }
      } else {
        val = fOutCurr;
      }
    } else {
      val = fSrc[d * totalCells + srcIdx];
    }

    let cx = f32(cxi);
    let cy = f32(cyi);
    let cz = f32(czi);

    rho = rho + val;
    ux = ux + cx * val;
    uy = uy + cy * val;
    uz = uz + cz * val;

    mXX = mXX + (cx * cx) * val;
    mYY = mYY + (cy * cy) * val;
    mZZ = mZZ + (cz * cz) * val;
    mXY = mXY + (cx * cy) * val;
    mXZ = mXZ + (cx * cz) * val;
    mYZ = mYZ + (cy * cz) * val;
  }

  rho = clamp(rho, 0.5, 1.8);
  let invRho = 1.0 / rho;
  ux = ux * invRho;
  uy = uy * invRho;
  uz = uz * invRho;

  // Mach limiter for unconditionally stable high-Re transients
  let uMagSq = ux * ux + uy * uy + uz * uz;
  let maxUMag = 0.22;
  if (uMagSq > maxUMag * maxUMag) {
    let scale = maxUMag / sqrt(uMagSq);
    ux = ux * scale;
    uy = uy * scale;
    uz = uz * scale;
  }

  // 2. Analytic exact non-equilibrium stress tensor Pi^(1)_ab = M_ab - M^(eq)_ab
  // For D3Q19 2nd-order equilibrium: M^(eq)_ab = rho * (cs^2 * delta_ab + u_a * u_b), cs^2 = 1/3.
  let piXX = mXX - rho * (CS_SQ + ux * ux);
  let piYY = mYY - rho * (CS_SQ + uy * uy);
  let piZZ = mZZ - rho * (CS_SQ + uz * uz);
  let piXY = mXY - rho * (ux * uy);
  let piXZ = mXZ - rho * (ux * uz);
  let piYZ = mYZ - rho * (uy * uz);

  // Frobenius norm of non-equilibrium momentum flux tensor ||Pi||
  let piNorm = sqrt(
    piXX * piXX + piYY * piYY + piZZ * piZZ +
    2.0 * (piXY * piXY + piXZ * piXZ + piYZ * piYZ)
  );

  // Smagorinsky LES effective relaxation time tau_eff
  let tau0 = 3.0 * params.nuLattice + 0.5;
  let csSq = params.smagorinskyCs * params.smagorinskyCs;
  let tauEff = 0.5 * (tau0 + sqrt(tau0 * tau0 + 18.0 * sqrt(2.0) * csSq * piNorm / rho));
  let omega = 1.0 / clamp(tauEff, 0.5015, 1.95);
  let oneMinusOmega = 1.0 - omega;
  let uSq15 = 1.5 * (ux * ux + uy * uy + uz * uz);

  // 3. Regularized (Latt & Chopard) projection of f^(1) onto second-order Hermite polynomials H^(2)_i
  for (var d = 0u; d < 19u; d = d + 1u) {
    let cx = f32(CX[d]);
    let cy = f32(CY[d]);
    let cz = f32(CZ[d]);

    let cu = 3.0 * (cx * ux + cy * uy + cz * uz);
    let wd = W[d];
    let eq = wd * rho * (1.0 + cu + 0.5 * cu * cu - uSq15);

    let qXX = cx * cx - CS_SQ;
    let qYY = cy * cy - CS_SQ;
    let qZZ = cz * cz - CS_SQ;
    let qXY = cx * cy;
    let qXZ = cx * cz;
    let qYZ = cy * cz;

    let f1Reg = 4.5 * wd * (
      qXX * piXX + qYY * piYY + qZZ * piZZ +
      2.0 * (qXY * piXY + qXZ * piXZ + qYZ * piYZ)
    );

    fDst[d * totalCells + idx] = eq + oneMinusOmega * f1Reg;
  }

  if (params.writeInteriorMacro == 1u || isNearDomainBoundary) {
    macroField[idx] = vec4<f32>(ux, uy, uz, rho);
  }
}
