import * as THREE from 'three';
import type { VoxelGridResult } from '../geometry/voxelizer';
import { sampleCFDColormap } from '../solver/lbmCpuReference';
import { LBM_CONSTANTS } from '../solver/lbmConstants';

export type SurfaceHeatmapMode = 'off' | 'cp' | 'drag';

/**
 * Projects local 3D surface pressure coefficient (Cp) or local aerodynamic drag
 * onto the STL mesh vertices in real time, rendering a high-contrast Green / Orange / Red
 * scientific aerodynamic surface heatmap.
 */
export class SurfaceHeatmapRenderer {
  private activeMesh: THREE.Mesh | null = null;
  private currentMode: SurfaceHeatmapMode = 'off';
  private originalMaterial: THREE.Material | THREE.Material[] | null = null;
  private heatmapMaterial: THREE.MeshStandardMaterial;

  // Cached static mapping from STL mesh vertices -> unique lattice cells (rebuilt only on mesh/transform/voxel change)
  private cachedMappingKey = '';
  private uniqueCellIndices: Uint32Array = new Uint32Array(0);
  private vertexToUniqueSlot: Uint32Array = new Uint32Array(0);
  private paletteRgb: Float32Array = new Float32Array(0);
  private tmpRgb: [number, number, number] = [0, 0, 0];

  constructor() {
    this.heatmapMaterial = new THREE.MeshStandardMaterial({
      roughness: 0.35,
      metalness: 0.1,
      vertexColors: true,
      side: THREE.DoubleSide,
    });
  }

  public setMesh(mesh: THREE.Mesh | null): void {
    if (this.activeMesh && this.originalMaterial) {
      this.activeMesh.material = this.originalMaterial;
    }
    this.activeMesh = mesh;
    this.invalidateMapping();
    if (mesh) {
      this.originalMaterial = mesh.material;
      if (this.currentMode !== 'off') {
        mesh.material = this.heatmapMaterial;
      }
    } else {
      this.originalMaterial = null;
    }
  }

  public invalidateMapping(): void {
    this.cachedMappingKey = '';
    this.uniqueCellIndices = new Uint32Array(0);
    this.vertexToUniqueSlot = new Uint32Array(0);
    this.paletteRgb = new Float32Array(0);
  }

  public setMode(mode: SurfaceHeatmapMode): void {
    this.currentMode = mode;
    if (!this.activeMesh) return;

    if (mode === 'off') {
      if (this.originalMaterial) {
        this.activeMesh.material = this.originalMaterial;
      }
    } else {
      this.activeMesh.material = this.heatmapMaterial;
    }
  }

  public getMode(): SurfaceHeatmapMode {
    return this.currentMode;
  }

  public getUniqueCellIndices(): Uint32Array {
    return this.uniqueCellIndices;
  }

  /**
   * Precomputes the exact mapping from each mesh vertex -> its lattice cell index and compacts
   * them into a list of unique touched cells. Eliminates per-frame worldMatrix multiplications
   * and shrinks GPU readback from 16-175 MB to ~40-250 KB.
   */
  public prepareSurfaceMapping(voxel: VoxelGridResult, worldMatrix?: THREE.Matrix4): Uint32Array {
    if (!this.activeMesh) {
      this.invalidateMapping();
      return this.uniqueCellIndices;
    }

    const geom = this.activeMesh.geometry;
    const posAttr = geom.getAttribute('position');
    if (!posAttr || posAttr.count === 0) {
      this.invalidateMapping();
      return this.uniqueCellIndices;
    }

    const { nx, ny, nz, dx, originX, originY, originZ } = voxel;
    const m = worldMatrix ? worldMatrix.elements : null;
    const matKey = m
      ? `${m[0].toFixed(4)},${m[1].toFixed(4)},${m[2].toFixed(4)},${m[4].toFixed(4)},${m[5].toFixed(4)},${m[6].toFixed(4)},${m[8].toFixed(4)},${m[9].toFixed(4)},${m[10].toFixed(4)},${m[12].toFixed(4)},${m[13].toFixed(4)},${m[14].toFixed(4)}`
      : 'I';
    const key = `${geom.uuid}|${nx}x${ny}x${nz}|${dx.toFixed(6)}|${matKey}`;
    if (key === this.cachedMappingKey && this.uniqueCellIndices.length > 0) {
      return this.uniqueCellIndices;
    }

    const vertexCount = posAttr.count;
    const posArray = posAttr.array as ArrayLike<number>;
    const invDx = 1.0 / dx;
    const maxIx = nx - 1;
    const maxIy = ny - 1;
    const maxIz = nz - 1;

    const vertexToUnique = new Uint32Array(vertexCount);
    const cellToSlot = new Map<number, number>();
    const uniqueList: number[] = [];

    const m0 = m ? m[0] : 1, m1 = m ? m[1] : 0, m2 = m ? m[2] : 0;
    const m4 = m ? m[4] : 0, m5 = m ? m[5] : 1, m6 = m ? m[6] : 0;
    const m8 = m ? m[8] : 0, m9 = m ? m[9] : 0, m10 = m ? m[10] : 1;
    const m12 = m ? m[12] : 0, m13 = m ? m[13] : 0, m14 = m ? m[14] : 0;

    for (let i = 0; i < vertexCount; i++) {
      const i3 = i * 3;
      const lx = posArray[i3];
      const ly = posArray[i3 + 1];
      const lz = posArray[i3 + 2];

      const wx = m ? m0 * lx + m4 * ly + m8 * lz + m12 : lx;
      const wy = m ? m1 * lx + m5 * ly + m9 * lz + m13 : ly;
      const wz = m ? m2 * lx + m6 * ly + m10 * lz + m14 : lz;

      let ix = Math.round((wx - originX) * invDx - 0.5);
      let iy = Math.round((wy - originY) * invDx - 0.5);
      let iz = Math.round((wz - originZ) * invDx - 0.5);

      if (ix < 0) ix = 0;
      else if (ix > maxIx) ix = maxIx;
      if (iy < 0) iy = 0;
      else if (iy > maxIy) iy = maxIy;
      if (iz < 0) iz = 0;
      else if (iz > maxIz) iz = maxIz;

      const cellIdx = ix + nx * (iy + ny * iz);
      let slot = cellToSlot.get(cellIdx);
      if (slot === undefined) {
        slot = uniqueList.length;
        cellToSlot.set(cellIdx, slot);
        uniqueList.push(cellIdx);
      }
      vertexToUnique[i] = slot;
    }

    this.uniqueCellIndices = new Uint32Array(uniqueList);
    this.vertexToUniqueSlot = vertexToUnique;
    this.paletteRgb = new Float32Array(uniqueList.length * 3);
    this.cachedMappingKey = key;

    return this.uniqueCellIndices;
  }

  /**
   * Fast GPU-gathered update: receives compact interleaved [ux0, rho0, ux1, rho1, ...] for ONLY
   * the unique surface cells, evaluates the CFD colormap once per unique cell, and scatters RGB
   * to the mesh vertex color attribute.
   */
  public updateFromGatheredCells(uxRhoPairs: Float32Array, uInletLattice: number): void {
    if (!this.activeMesh || this.currentMode === 'off') return;
    const uniqueCount = this.uniqueCellIndices.length;
    if (uniqueCount === 0 || uxRhoPairs.length < uniqueCount * 2) return;

    const geom = this.activeMesh.geometry;
    const posAttr = geom.getAttribute('position');
    if (!posAttr) return;

    const vertexCount = posAttr.count;
    if (this.vertexToUniqueSlot.length !== vertexCount) return;

    let colorAttr = geom.getAttribute('color') as THREE.BufferAttribute | undefined;
    if (!colorAttr || colorAttr.count !== vertexCount) {
      colorAttr = new THREE.Float32BufferAttribute(new Float32Array(vertexCount * 3), 3);
      geom.setAttribute('color', colorAttr);
    }

    const qLat = Math.max(1e-6, 0.5 * 1.0 * uInletLattice * uInletLattice);
    const invUInlet = 1.0 / Math.max(1e-4, uInletLattice);
    const palette = this.paletteRgb;
    const rgb = this.tmpRgb;
    const isCpMode = this.currentMode === 'cp';

    for (let u = 0; u < uniqueCount; u++) {
      const localUx = uxRhoPairs[u * 2] || 0.0;
      const localRho = uxRhoPairs[u * 2 + 1] || 1.0;

      if (isCpMode) {
        const cp = (LBM_CONSTANTS.CS_SQ * (localRho - 1.0)) / qLat;
        let tVal: number;
        if (cp >= 0.0) {
          tVal = 0.6 + 0.4 * Math.min(1.0, cp);
        } else {
          tVal = Math.max(0.0, 0.6 + (cp / 1.5) * 0.6);
        }
        sampleCFDColormap(tVal, rgb);
      } else {
        const deficit = Math.max(0.0, Math.min(1.5, 1.0 - localUx * invUInlet));
        const tVal = Math.max(0.0, Math.min(1.0, deficit / 1.2));
        sampleCFDColormap(tVal, rgb);
      }

      const p3 = u * 3;
      palette[p3] = rgb[0];
      palette[p3 + 1] = rgb[1];
      palette[p3 + 2] = rgb[2];
    }

    const colors = colorAttr.array as Float32Array;
    const vToU = this.vertexToUniqueSlot;
    for (let i = 0; i < vertexCount; i++) {
      const p3 = vToU[i] * 3;
      const c3 = i * 3;
      colors[c3] = palette[p3];
      colors[c3 + 1] = palette[p3 + 1];
      colors[c3 + 2] = palette[p3 + 2];
    }

    colorAttr.needsUpdate = true;
  }

  /**
   * Updates surface vertex colors from the full macroscopic density rho and velocity field
   * (used by CPU fallback or when full macroField is already available).
   */
  public updateFromField(params: {
    voxel: VoxelGridResult;
    rho: Float32Array;
    ux: Float32Array;
    uInletLattice: number;
    worldMatrix?: THREE.Matrix4;
  }): void {
    if (!this.activeMesh || this.currentMode === 'off') return;

    const { voxel, rho, ux, uInletLattice, worldMatrix } = params;
    const uniqueCells = this.prepareSurfaceMapping(voxel, worldMatrix);
    const uniqueCount = uniqueCells.length;
    if (uniqueCount === 0) return;

    const geom = this.activeMesh.geometry;
    const posAttr = geom.getAttribute('position');
    if (!posAttr) return;

    const vertexCount = posAttr.count;
    let colorAttr = geom.getAttribute('color') as THREE.BufferAttribute | undefined;
    if (!colorAttr || colorAttr.count !== vertexCount) {
      colorAttr = new THREE.Float32BufferAttribute(new Float32Array(vertexCount * 3), 3);
      geom.setAttribute('color', colorAttr);
    }

    const qLat = Math.max(1e-6, 0.5 * 1.0 * uInletLattice * uInletLattice);
    const invUInlet = 1.0 / Math.max(1e-4, uInletLattice);
    const palette = this.paletteRgb;
    const rgb = this.tmpRgb;
    const isCpMode = this.currentMode === 'cp';

    for (let u = 0; u < uniqueCount; u++) {
      const cellIdx = uniqueCells[u];
      const localRho = rho[cellIdx] || 1.0;
      const localUx = ux[cellIdx] || 0.0;

      if (isCpMode) {
        const cp = (LBM_CONSTANTS.CS_SQ * (localRho - 1.0)) / qLat;
        let tVal: number;
        if (cp >= 0.0) {
          tVal = 0.6 + 0.4 * Math.min(1.0, cp);
        } else {
          tVal = Math.max(0.0, 0.6 + (cp / 1.5) * 0.6);
        }
        sampleCFDColormap(tVal, rgb);
      } else {
        const deficit = Math.max(0.0, Math.min(1.5, 1.0 - localUx * invUInlet));
        const tVal = Math.max(0.0, Math.min(1.0, deficit / 1.2));
        sampleCFDColormap(tVal, rgb);
      }

      const p3 = u * 3;
      palette[p3] = rgb[0];
      palette[p3 + 1] = rgb[1];
      palette[p3 + 2] = rgb[2];
    }

    const colors = colorAttr.array as Float32Array;
    const vToU = this.vertexToUniqueSlot;
    for (let i = 0; i < vertexCount; i++) {
      const p3 = vToU[i] * 3;
      const c3 = i * 3;
      colors[c3] = palette[p3];
      colors[c3 + 1] = palette[p3 + 1];
      colors[c3 + 2] = palette[p3 + 2];
    }

    colorAttr.needsUpdate = true;
  }
}
