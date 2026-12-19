// Phase 5 GPU Accelerator: Sparse Surface Heatmap Macroscopic Gather
// Reads only the unique lattice cells touched by the STL mesh surface (typically 2k-30k cells)
// instead of copying the entire 3D macroscopic volume (16-175 MB) to the CPU.

struct GatherParams {
  cellCount: u32,
  totalCells: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> gParams: GatherParams;
@group(0) @binding(1) var<storage, read> macroField: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> uniqueCellIndices: array<u32>;
@group(0) @binding(3) var<storage, read_write> gatheredOut: array<vec2<f32>>; // (ux, rho)

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = getGlobal1DIndex(gid);
  if (i >= gParams.cellCount) {
    return;
  }
  let cellIdx = min(uniqueCellIndices[i], gParams.totalCells - 1u);
  let m = macroField[cellIdx];
  gatheredOut[i] = vec2<f32>(m.x, m.w);
}
