import initShaderWgsl from './shaders/init.wgsl?raw';
import collideStreamWgsl from './shaders/collideStream.wgsl?raw';
import boundaryWgsl from './shaders/boundary.wgsl?raw';
import postProcessWgsl from './shaders/postProcess.wgsl?raw';
import forcesWgsl from './shaders/forces.wgsl?raw';
import vortexQWgsl from './shaders/vortexQ.wgsl?raw';
import surfaceGatherWgsl from './shaders/surfaceGather.wgsl?raw';
import { calculateDispatchWorkgroups, D3Q19_COMMON_WGSL, LBM_CONSTANTS } from './lbmConstants';
import type { VoxelGridResult } from '../geometry/voxelizer';
import type { CompactVortexGPUData } from '../render/vortexIso';
import { LBMCpuReferenceSolver, type SliceAxis, type SliceFieldMode } from './lbmCpuReference';
import {
  computeNormalizedForceCoefficients,
  ForceConvergenceTracker,
  integrateLatticeMomentumExchange,
  type AerodynamicForceReadout,
} from './forceIntegrator';
import { FLUID_PRESETS, type FluidPreset, type TunnelDimensions, type Vector3D } from '../core/types';

export interface LBMSolverConfig {
  uInletLattice: number; // Lattice velocity (typically 0.075 - 0.10 for incompressible Mach < 0.2)
  nuLattice: number;     // Lattice kinematic viscosity nu_lat = U_lat * L_lat / Re
  smagorinskyCs: number; // Smagorinsky LES sub-grid constant (0.10 - 0.14)
  groundNoSlip: boolean;
  sliceAxis: SliceAxis;
  sliceFraction: number; // 0..1
  fieldMode: SliceFieldMode;
  windSpeedMps: number;
  fluid: FluidPreset;
  trueSurfaceAreaM2: number;
  frontalAreaM2: number;
  characteristicLengthM: number;
  boundingBoxSize: Vector3D;
  tunnel: TunnelDimensions;
}

export interface StepExtractOptions {
  /** Read full 3D macroscopic volume (only needed for Streamlines or Point Probe) */
  readMacroField?: boolean;
  /** Gather compact (ux, rho) pairs for unique STL surface cells on GPU */
  extractSurfaceGather?: boolean;
  /** Compute Q-criterion and compact active vortex instances (<= 8192) on GPU */
  extractVortexCores?: boolean;
  vortexThreshold?: number;
}
/**
 * Orchestrates the Phase 3 & Phase 4 3D Lattice Boltzmann (D3Q19) Fluid Solver on WebGPU
 * + Galilean-Invariant Momentum-Exchange Force Integrator (`forces.wgsl`),
 * with automatic fallback to `LBMCpuReferenceSolver` if WebGPU compute is unavailable.
 */
export class LBMEngine {
  private device: GPUDevice | null;
  private voxel: VoxelGridResult | null = null;
  private config: LBMSolverConfig = {
    uInletLattice: 0.085,
    nuLattice: 0.0005,
    smagorinskyCs: LBM_CONSTANTS.DEFAULT_SMAGORINSKY_CS,
    groundNoSlip: false,
    sliceAxis: 'z',
    sliceFraction: 0.5,
    fieldMode: 'vorticity',
    windSpeedMps: 25.0,
    fluid: { ...FLUID_PRESETS.air_20c },
    trueSurfaceAreaM2: Math.PI,
    frontalAreaM2: Math.PI * 0.25,
    characteristicLengthM: 1.0,
    boundingBoxSize: { x: 1, y: 1, z: 1 },
    tunnel: { length: 6.0, width: 2.8, height: 2.4 },
  };

  private stepCount = 0;
  private isBusy = false;
  private forceTracker = new ForceConvergenceTracker();
  private totalCutFaceLinks = 100;

  // WebGPU Pipelines & Buffers
  private initPipeline: GPUComputePipeline | null = null;
  private collidePipeline: GPUComputePipeline | null = null;
  private boundaryPipeline: GPUComputePipeline | null = null;
  private postProcessPipeline: GPUComputePipeline | null = null;
  private forcesPipeline: GPUComputePipeline | null = null;
  private vortexQPipeline: GPUComputePipeline | null = null;
  private vortexCompactPipeline: GPUComputePipeline | null = null;
  private surfaceGatherPipeline: GPUComputePipeline | null = null;

  private paramsBuffer: GPUBuffer | null = null;
  private forceParamsBuffer: GPUBuffer | null = null;
  private cellFlagsBuffer: GPUBuffer | null = null;
  private domainBoundaryIndicesBuffer: GPUBuffer | null = null;
  private domainBoundaryCount = 0;
  private fBufferA: GPUBuffer | null = null;
  private fBufferB: GPUBuffer | null = null;
  private macroBuffer: GPUBuffer | null = null;
  private macroReadbackBuffer: GPUBuffer | null = null;
  private boundaryMapBuffer: GPUBuffer | null = null;
  private boundaryIndicesBuffer: GPUBuffer | null = null;
  private boundaryQBuffer: GPUBuffer | null = null;
  private forceMomentsBuffer: GPUBuffer | null = null;
  private forceReadbackBuffer: GPUBuffer | null = null;
  private sliceRgbaBuffer: GPUBuffer | null = null;
  private sliceReadbackBuffer: GPUBuffer | null = null;

  // Batched substep uniform staging & pre-allocated BindGroups (1 queue.submit per frame, 0 per-frame createBindGroup)
  private readonly maxBatchSubsteps = 8;
  private readonly paramsStride = 256; // WebGPU minUniformBufferOffsetAlignment
  private paramsStaging = new ArrayBuffer(8 * 256);
  private cachedCollideBG: [GPUBindGroup[], GPUBindGroup[]] = [[], []];
  private cachedBoundaryBG: [GPUBindGroup[], GPUBindGroup[]] = [[], []];
  private cachedPostBG: GPUBindGroup[] = [];
  private cachedForceBG: [GPUBindGroup | null, GPUBindGroup | null] = [null, null];
  private allocatedNx = 0;
  private allocatedNy = 0;
  private allocatedNz = 0;

  // Lazy GPU buffers for Phase 5 Vortex Q-Criterion Compaction (<= 256 KB readback)
  private readonly maxVortexInstances = 8192;
  private vortexParamsBuffer: GPUBuffer | null = null;
  private vortexFieldBuffer: GPUBuffer | null = null;
  private vortexStatsBuffer: GPUBuffer | null = null;
  private vortexStatsReadbackBuffer: GPUBuffer | null = null;
  private vortexInstancesBuffer: GPUBuffer | null = null;
  private vortexInstancesReadbackBuffer: GPUBuffer | null = null;
  private vortexCpuInstances = new Float32Array(8192 * 8);

  // Lazy GPU buffers for Phase 5 Sparse Surface Heatmap Gather (~40-250 KB readback)
  private surfaceGatherParamsBuffer: GPUBuffer | null = null;
  private surfaceCellIndicesBuffer: GPUBuffer | null = null;
  private surfaceGatherOutBuffer: GPUBuffer | null = null;
  private surfaceGatherReadbackBuffer: GPUBuffer | null = null;
  private surfaceGatherCellCount = 0;
  private surfaceGatherCpuBuf = new Float32Array(0);
  private pendingSurfaceGatherCells: Uint32Array | null = null;

  // Reusable CPU readback arrays (eliminates per-frame 16-175 MB GC allocations)
  private cachedSliceRgba: Uint8Array | null = null;
  private cachedMacroUx: Float32Array | null = null;
  private cachedMacroUy: Float32Array | null = null;
  private cachedMacroUz: Float32Array | null = null;
  private cachedMacroRho: Float32Array | null = null;

  private pingPong = 0; // 0: A->B, 1: B->A
  private allocatedTotalCells = 0;

  // CPU Fallback / Reference Solver
  private cpuSolver: LBMCpuReferenceSolver | null = null;

  constructor(device: GPUDevice | null) {
    this.device = device;
    if (this.device) {
      this.compilePipelines(this.device);
    }
  }

  private compilePipelines(device: GPUDevice): void {
    const initMod = device.createShaderModule({ code: D3Q19_COMMON_WGSL + '\n' + initShaderWgsl });
    const collideMod = device.createShaderModule({ code: D3Q19_COMMON_WGSL + '\n' + collideStreamWgsl });
    const boundaryMod = device.createShaderModule({ code: D3Q19_COMMON_WGSL + '\n' + boundaryWgsl });
    const postMod = device.createShaderModule({ code: D3Q19_COMMON_WGSL + '\n' + postProcessWgsl });
    const forcesMod = device.createShaderModule({ code: D3Q19_COMMON_WGSL + '\n' + forcesWgsl });
    const vortexMod = device.createShaderModule({ code: D3Q19_COMMON_WGSL + '\n' + vortexQWgsl });
    const surfaceGatherMod = device.createShaderModule({ code: D3Q19_COMMON_WGSL + '\n' + surfaceGatherWgsl });

    this.initPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: initMod, entryPoint: 'main' },
    });
    this.collidePipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: collideMod, entryPoint: 'main' },
    });
    this.boundaryPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: boundaryMod, entryPoint: 'main' },
    });
    this.postProcessPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: postMod, entryPoint: 'main' },
    });
    this.forcesPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: forcesMod, entryPoint: 'main' },
    });
    this.vortexQPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: vortexMod, entryPoint: 'computeQAndMax' },
    });
    this.vortexCompactPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: vortexMod, entryPoint: 'compactVortex' },
    });
    this.surfaceGatherPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: surfaceGatherMod, entryPoint: 'main' },
    });
  }

  /**
   * Registers the unique lattice cell indices touched by the active STL surface for sparse GPU gather.
   * Safely deferred if a GPU readback is currently in flight.
   */
  public setSurfaceGatherCells(uniqueCellIndices: Uint32Array): void {
    if (!this.device) return;
    if (this.isBusy) {
      this.pendingSurfaceGatherCells = new Uint32Array(uniqueCellIndices);
      return;
    }
    this.applySurfaceGatherCells(uniqueCellIndices);
  }

  private applySurfaceGatherCells(uniqueCellIndices: Uint32Array): void {
    if (!this.device || !this.voxel) return;
    this.surfaceCellIndicesBuffer?.destroy();
    this.surfaceGatherOutBuffer?.destroy();
    this.surfaceGatherReadbackBuffer?.destroy();
    this.surfaceCellIndicesBuffer = null;
    this.surfaceGatherOutBuffer = null;
    this.surfaceGatherReadbackBuffer = null;

    const count = uniqueCellIndices.length;
    this.surfaceGatherCellCount = count;
    if (count === 0) return;

    if (!this.surfaceGatherParamsBuffer) {
      this.surfaceGatherParamsBuffer = this.device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }

    const totalCells = this.voxel.nx * this.voxel.ny * this.voxel.nz;
    const pBuf = new Uint32Array([count, totalCells, 0, 0]);
    this.device.queue.writeBuffer(this.surfaceGatherParamsBuffer, 0, pBuf.buffer);

    const idxBytes = Math.max(16, count * 4);
    this.surfaceCellIndicesBuffer = this.device.createBuffer({
      size: idxBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(
      this.surfaceCellIndicesBuffer,
      0,
      uniqueCellIndices.buffer as ArrayBuffer,
      uniqueCellIndices.byteOffset,
      uniqueCellIndices.byteLength
    );

    const outBytes = Math.max(16, count * 8);
    this.surfaceGatherOutBuffer = this.device.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.surfaceGatherReadbackBuffer = this.device.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    if (this.surfaceGatherCpuBuf.length < count * 2) {
      this.surfaceGatherCpuBuf = new Float32Array(count * 2);
    }
  }

  private ensureVortexBuffers(totalCells: number): void {
    if (!this.device) return;
    if (this.vortexFieldBuffer && this.vortexParamsBuffer && this.vortexStatsBuffer && this.vortexInstancesBuffer) {
      return;
    }

    this.vortexParamsBuffer = this.device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.vortexFieldBuffer = this.device.createBuffer({
      size: Math.max(16, totalCells * 16),
      usage: GPUBufferUsage.STORAGE,
    });
    this.vortexStatsBuffer = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.vortexStatsReadbackBuffer = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const instBytes = this.maxVortexInstances * 32;
    this.vortexInstancesBuffer = this.device.createBuffer({
      size: instBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.vortexInstancesReadbackBuffer = this.device.createBuffer({
      size: instBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  private countCutFaceLinks(voxel: VoxelGridResult): number {
    let count = 0;
    const { boundaryCellCount, boundaryQValues } = voxel;
    for (let b = 0; b < boundaryCellCount; b++) {
      const qBase = b * 18;
      for (let d = 1; d <= 6; d++) {
        if (boundaryQValues[qBase + (d - 1)] > 0) {
          count++;
        }
      }
    }
    return Math.max(1, count);
  }

  public setVoxelGrid(voxel: VoxelGridResult, config: Partial<LBMSolverConfig>, resetFlow = true): void {
    this.voxel = voxel;
    Object.assign(this.config, config);
    this.totalCutFaceLinks = this.countCutFaceLinks(voxel);
    this.forceTracker.reset(60);

    if (!this.device) {
      if (!this.cpuSolver || resetFlow || this.cpuSolver.totalCells !== voxel.nx * voxel.ny * voxel.nz) {
        this.cpuSolver = new LBMCpuReferenceSolver(voxel, {
          uInlet: this.config.uInletLattice,
          nuLattice: this.config.nuLattice,
          smagorinskyCs: this.config.smagorinskyCs,
          groundNoSlip: this.config.groundNoSlip,
        });
      } else {
        this.cpuSolver.updateVoxelGrid(voxel);
      }
      return;
    }

    const totalCells = voxel.nx * voxel.ny * voxel.nz;
    const needsRealloc =
      totalCells !== this.allocatedTotalCells ||
      voxel.nx !== this.allocatedNx ||
      voxel.ny !== this.allocatedNy ||
      voxel.nz !== this.allocatedNz ||
      !this.fBufferA;

    if (needsRealloc) {
      this.destroyBuffers();
      this.allocatedTotalCells = totalCells;
      this.allocatedNx = voxel.nx;
      this.allocatedNy = voxel.ny;
      this.allocatedNz = voxel.nz;

      this.paramsBuffer = this.device.createBuffer({
        size: this.maxBatchSubsteps * this.paramsStride,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      this.forceParamsBuffer = this.device.createBuffer({
        size: 64,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      this.cellFlagsBuffer = this.device.createBuffer({
        size: totalCells * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });

      // Build compact list of outer tunnel domain face cells so boundary.wgsl skips >94% interior cells
      const { nx, ny, nz } = voxel;
      const hasSideWalls = nz > 4;
      const domList: number[] = [];
      for (let iz = 0; iz < nz; iz++) {
        const zWall = hasSideWalls && (iz === 0 || iz === nz - 1);
        for (let iy = 0; iy < ny; iy++) {
          const yWall = iy === 0 || iy === ny - 1;
          const rowOff = nx * (iy + ny * iz);
          if (zWall || yWall) {
            for (let ix = 0; ix < nx; ix++) {
              domList.push(rowOff + ix);
            }
          } else {
            domList.push(rowOff);
            if (nx > 1) domList.push(rowOff + nx - 1);
          }
        }
      }
      const domU32 = new Uint32Array(domList);
      this.domainBoundaryCount = domU32.length;
      this.domainBoundaryIndicesBuffer = this.device.createBuffer({
        size: Math.max(16, domU32.byteLength),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      if (domU32.length > 0) {
        this.device.queue.writeBuffer(this.domainBoundaryIndicesBuffer, 0, domU32.buffer);
      }

      const fBytes = totalCells * 19 * 4;
      this.fBufferA = this.device.createBuffer({
        size: fBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.fBufferB = this.device.createBuffer({
        size: fBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });

      this.macroBuffer = this.device.createBuffer({
        size: totalCells * 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this.macroReadbackBuffer = this.device.createBuffer({
        size: totalCells * 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });

      const maxSlicePixels = Math.max(voxel.nx * voxel.ny, voxel.nx * voxel.nz, voxel.ny * voxel.nz);
      this.sliceRgbaBuffer = this.device.createBuffer({
        size: maxSlicePixels * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      this.sliceReadbackBuffer = this.device.createBuffer({
        size: maxSlicePixels * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });

      // Workgroup-reduced partial force sums: 1 vec4<f32> (16 bytes) per 64 boundary cells
      const maxBoundaryCells = Math.max(2048, Math.ceil(totalCells * 0.35));
      const maxForceWorkgroups = Math.max(64, Math.ceil(maxBoundaryCells / 64));
      const maxForceBytes = maxForceWorkgroups * 16;
      this.forceMomentsBuffer = this.device.createBuffer({
        size: maxForceBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      this.forceReadbackBuffer = this.device.createBuffer({
        size: maxForceBytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    // Upload cellFlags as u32 array
    const flagsU32 = new Uint32Array(totalCells);
    for (let i = 0; i < totalCells; i++) {
      flagsU32[i] = voxel.cellFlags[i];
    }
    this.device.queue.writeBuffer(this.cellFlagsBuffer!, 0, flagsU32.buffer);

    // Upload boundaryIndexMap, boundaryCellIndices, and boundaryQValues buffers
    this.boundaryMapBuffer?.destroy();
    this.boundaryIndicesBuffer?.destroy();
    this.boundaryQBuffer?.destroy();

    this.boundaryMapBuffer = this.device.createBuffer({
      size: Math.max(16, voxel.boundaryIndexMap.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(
      this.boundaryMapBuffer,
      0,
      voxel.boundaryIndexMap.buffer as ArrayBuffer,
      voxel.boundaryIndexMap.byteOffset,
      voxel.boundaryIndexMap.byteLength
    );

    const bIndicesByteLen = Math.max(16, voxel.boundaryCellIndices.byteLength);
    this.boundaryIndicesBuffer = this.device.createBuffer({
      size: bIndicesByteLen,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    if (voxel.boundaryCellIndices.length > 0) {
      this.device.queue.writeBuffer(
        this.boundaryIndicesBuffer,
        0,
        voxel.boundaryCellIndices.buffer as ArrayBuffer,
        voxel.boundaryCellIndices.byteOffset,
        voxel.boundaryCellIndices.byteLength
      );
    }

    const qByteLen = Math.max(16, voxel.boundaryQValues.byteLength);
    this.boundaryQBuffer = this.device.createBuffer({
      size: qByteLen,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    if (voxel.boundaryQValues.length > 0) {
      this.device.queue.writeBuffer(
        this.boundaryQBuffer,
        0,
        voxel.boundaryQValues.buffer as ArrayBuffer,
        voxel.boundaryQValues.byteOffset,
        voxel.boundaryQValues.byteLength
      );
    }

    this.rebuildCachedBindGroups();

    if (resetFlow || needsRealloc) {
      this.stepCount = 0;
      this.pingPong = 0;
      this.uploadUniformParams();
      this.dispatchInitPass();
    } else {
      this.uploadUniformParams();
    }
  }

  private rebuildCachedBindGroups(): void {
    if (
      !this.device ||
      !this.collidePipeline ||
      !this.boundaryPipeline ||
      !this.postProcessPipeline ||
      !this.forcesPipeline ||
      !this.paramsBuffer ||
      !this.forceParamsBuffer ||
      !this.cellFlagsBuffer ||
      !this.domainBoundaryIndicesBuffer ||
      !this.fBufferA ||
      !this.fBufferB ||
      !this.macroBuffer ||
      !this.boundaryMapBuffer ||
      !this.boundaryIndicesBuffer ||
      !this.boundaryQBuffer ||
      !this.sliceRgbaBuffer ||
      !this.forceMomentsBuffer
    ) {
      return;
    }

    const collideLayout = this.collidePipeline.getBindGroupLayout(0);
    const boundaryLayout = this.boundaryPipeline.getBindGroupLayout(0);
    const postLayout = this.postProcessPipeline.getBindGroupLayout(0);
    const forceLayout = this.forcesPipeline.getBindGroupLayout(0);

    this.cachedCollideBG = [[], []];
    this.cachedBoundaryBG = [[], []];
    this.cachedPostBG = [];

    for (let slot = 0; slot < this.maxBatchSubsteps; slot++) {
      const paramBinding = {
        buffer: this.paramsBuffer,
        offset: slot * this.paramsStride,
        size: 64,
      };

      for (let pp = 0; pp < 2; pp++) {
        const srcBuf = pp === 0 ? this.fBufferA : this.fBufferB;
        const dstBuf = pp === 0 ? this.fBufferB : this.fBufferA;

        this.cachedCollideBG[pp].push(
          this.device.createBindGroup({
            layout: collideLayout,
            entries: [
              { binding: 0, resource: paramBinding },
              { binding: 1, resource: { buffer: this.cellFlagsBuffer } },
              { binding: 2, resource: { buffer: srcBuf } },
              { binding: 3, resource: { buffer: dstBuf } },
              { binding: 4, resource: { buffer: this.macroBuffer } },
              { binding: 5, resource: { buffer: this.boundaryMapBuffer } },
              { binding: 6, resource: { buffer: this.boundaryQBuffer } },
            ],
          })
        );

        this.cachedBoundaryBG[pp].push(
          this.device.createBindGroup({
            layout: boundaryLayout,
            entries: [
              { binding: 0, resource: paramBinding },
              { binding: 1, resource: { buffer: this.cellFlagsBuffer } },
              { binding: 2, resource: { buffer: this.domainBoundaryIndicesBuffer } },
              { binding: 3, resource: { buffer: dstBuf } },
              { binding: 4, resource: { buffer: this.macroBuffer } },
            ],
          })
        );
      }

      this.cachedPostBG.push(
        this.device.createBindGroup({
          layout: postLayout,
          entries: [
            { binding: 0, resource: paramBinding },
            { binding: 1, resource: { buffer: this.cellFlagsBuffer } },
            { binding: 4, resource: { buffer: this.macroBuffer } },
            { binding: 7, resource: { buffer: this.sliceRgbaBuffer } },
          ],
        })
      );
    }

    this.cachedForceBG = [
      this.device.createBindGroup({
        layout: forceLayout,
        entries: [
          { binding: 0, resource: { buffer: this.forceParamsBuffer } },
          { binding: 1, resource: { buffer: this.fBufferA } },
          { binding: 2, resource: { buffer: this.boundaryIndicesBuffer } },
          { binding: 3, resource: { buffer: this.boundaryQBuffer } },
          { binding: 4, resource: { buffer: this.forceMomentsBuffer } },
        ],
      }),
      this.device.createBindGroup({
        layout: forceLayout,
        entries: [
          { binding: 0, resource: { buffer: this.forceParamsBuffer } },
          { binding: 1, resource: { buffer: this.fBufferB } },
          { binding: 2, resource: { buffer: this.boundaryIndicesBuffer } },
          { binding: 3, resource: { buffer: this.boundaryQBuffer } },
          { binding: 4, resource: { buffer: this.forceMomentsBuffer } },
        ],
      }),
    ];
  }

  public updateConfig(config: Partial<LBMSolverConfig>): void {
    Object.assign(this.config, config);
    if (this.cpuSolver) {
      this.cpuSolver.uInlet = this.config.uInletLattice;
      this.cpuSolver.nuLattice = this.config.nuLattice;
      this.cpuSolver.smagorinskyCs = this.config.smagorinskyCs;
      this.cpuSolver.groundNoSlip = this.config.groundNoSlip;
    }
    if (this.device && this.voxel) {
      this.uploadUniformParams();
    }
  }

  private getSliceDimensions(): { width: number; height: number; sliceIndex: number; axisCode: number } {
    if (!this.voxel) return { width: 1, height: 1, sliceIndex: 0, axisCode: 0 };
    const { nx, ny, nz } = this.voxel;
    const frac = Math.max(0, Math.min(1, this.config.sliceFraction));

    if (this.config.sliceAxis === 'y') {
      return {
        width: nx,
        height: nz,
        sliceIndex: Math.min(ny - 1, Math.floor(frac * ny)),
        axisCode: 1,
      };
    } else if (this.config.sliceAxis === 'x') {
      return {
        width: nz,
        height: ny,
        sliceIndex: Math.min(nx - 1, Math.floor(frac * nx)),
        axisCode: 2,
      };
    }
    return {
      width: nx,
      height: ny,
      sliceIndex: Math.min(nz - 1, Math.floor(frac * nz)),
      axisCode: 0,
    };
  }

  private writeSubstepParamsBatch(substeps: number): void {
    if (!this.device || !this.paramsBuffer || !this.voxel) return;
    const { nx, ny, nz } = this.voxel;
    const totalCells = nx * ny * nz;
    const { sliceIndex, axisCode } = this.getSliceDimensions();
    const fieldCode = this.config.fieldMode === 'velocity' ? 0 : this.config.fieldMode === 'vorticity' ? 1 : 2;
    const count = Math.max(1, Math.min(this.maxBatchSubsteps, substeps));

    for (let s = 0; s < count; s++) {
      const byteOff = s * this.paramsStride;
      const u32 = new Uint32Array(this.paramsStaging, byteOff, 16);
      const f32 = new Float32Array(this.paramsStaging, byteOff, 16);

      u32[0] = nx;
      u32[1] = ny;
      u32[2] = nz;
      u32[3] = totalCells;
      f32[4] = this.config.uInletLattice;
      f32[5] = this.config.nuLattice;
      f32[6] = this.config.smagorinskyCs;
      u32[7] = this.config.groundNoSlip ? 1 : 0;
      u32[8] = this.stepCount + s;
      u32[9] = axisCode;
      u32[10] = sliceIndex;
      u32[11] = fieldCode;
      u32[12] = this.domainBoundaryCount;
      u32[13] = s === count - 1 ? 1 : 0; // Write interior macroField only on final substep
      u32[14] = 0;
      u32[15] = 0;
    }

    this.device.queue.writeBuffer(this.paramsBuffer, 0, this.paramsStaging, 0, count * this.paramsStride);
  }

  private uploadUniformParams(): void {
    if (!this.device || !this.paramsBuffer || !this.forceParamsBuffer || !this.voxel) return;
    const { nx, ny, nz, dx, dy, dz, originX, originY, originZ, boundaryCellCount } = this.voxel;
    const totalCells = nx * ny * nz;

    this.writeSubstepParamsBatch(1);

    const fBuf = new ArrayBuffer(48);
    const fu32 = new Uint32Array(fBuf);
    const ff32 = new Float32Array(fBuf);
    fu32[0] = nx;
    fu32[1] = ny;
    fu32[2] = nz;
    fu32[3] = totalCells;
    fu32[4] = boundaryCellCount;
    ff32[5] = dx;
    ff32[6] = dy;
    ff32[7] = dz;
    ff32[8] = originX;
    ff32[9] = originY;
    ff32[10] = originZ;
    ff32[11] = 1.0;

    this.device.queue.writeBuffer(this.forceParamsBuffer, 0, fBuf);
  }

  private dispatchInitPass(): void {
    if (!this.device || !this.initPipeline || !this.voxel) return;
    const totalCells = this.voxel.nx * this.voxel.ny * this.voxel.nz;

    const bindGroup = this.device.createBindGroup({
      layout: this.initPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer!, offset: 0, size: 64 } },
        { binding: 1, resource: { buffer: this.cellFlagsBuffer! } },
        { binding: 2, resource: { buffer: this.fBufferA! } },
        { binding: 3, resource: { buffer: this.fBufferB! } },
        { binding: 4, resource: { buffer: this.macroBuffer! } },
      ],
    });

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.initPipeline);
    pass.setBindGroup(0, bindGroup);
    const [wx, wy, wz] = calculateDispatchWorkgroups(totalCells);
    pass.dispatchWorkgroups(wx, wy, wz);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * Advances the 3D LBM simulation by `substeps` iterations and returns the updated 2D slice RGBA8 pixels,
   * integrated AerodynamicForceReadout, and any requested Phase 5 compact GPU visual data.
   */
  public async stepAndExtractSlice(
    substeps = 4,
    optionsOrReadMacro: boolean | StepExtractOptions = false
  ): Promise<{
    width: number;
    height: number;
    rgba: Uint8Array;
    stepCount: number;
    forceReadout: AerodynamicForceReadout;
    macroField?: {
      ux: Float32Array;
      uy: Float32Array;
      uz: Float32Array;
      rho: Float32Array;
    };
    surfaceGatherData?: Float32Array;
    vortexData?: CompactVortexGPUData;
  } | null> {
    if (!this.voxel || this.isBusy) return null;

    const opts: StepExtractOptions =
      typeof optionsOrReadMacro === 'boolean'
        ? { readMacroField: optionsOrReadMacro }
        : optionsOrReadMacro;
    const readMacroField = Boolean(opts.readMacroField);
    const extractSurfaceGather = Boolean(opts.extractSurfaceGather);
    const extractVortexCores = Boolean(opts.extractVortexCores);
    const vortexThreshold = opts.vortexThreshold ?? 0.2;

    if (
      !this.device ||
      !this.collidePipeline ||
      !this.boundaryPipeline ||
      !this.postProcessPipeline ||
      !this.forcesPipeline
    ) {
      if (!this.cpuSolver) return null;
      this.cpuSolver.step(substeps);
      this.stepCount = this.cpuSolver.stepIndex;
      const slice = this.cpuSolver.extractSliceRGBA(
        this.config.sliceAxis,
        this.config.sliceFraction,
        this.config.fieldMode
      );

      const forces = integrateLatticeMomentumExchange({
        voxel: this.voxel,
        fPreStream: this.cpuSolver.fDst,
        fPostBoundary: this.cpuSolver.fSrc,
        ux: this.cpuSolver.ux,
        uy: this.cpuSolver.uy,
        uz: this.cpuSolver.uz,
        rho: this.cpuSolver.rho,
        uInletLattice: this.config.uInletLattice,
        nuLattice: this.config.nuLattice,
        trueSurfaceAreaM2: this.config.trueSurfaceAreaM2,
        frontalAreaM2: this.config.frontalAreaM2,
        characteristicLengthM: this.config.characteristicLengthM,
        boundingBoxSize: this.config.boundingBoxSize,
        tunnel: this.config.tunnel,
      });

      const forceReadout = this.forceTracker.pushSample({
        step: this.stepCount,
        cd: forces.cdCorrected,
        cl: forces.cl,
        cm: forces.cmPitch,
        xcp: forces.centerOfPressureX,
        windSpeed: this.config.windSpeedMps,
        fluid: this.config.fluid,
        frontalAreaM2: this.config.frontalAreaM2,
      });

      const needCpuMacro = readMacroField || extractSurfaceGather || extractVortexCores;
      const macroField = needCpuMacro
        ? {
            ux: this.cpuSolver.ux,
            uy: this.cpuSolver.uy,
            uz: this.cpuSolver.uz,
            rho: this.cpuSolver.rho,
          }
        : undefined;

      return { ...slice, stepCount: this.stepCount, forceReadout, macroField };
    }

    this.isBusy = true;
    try {
      if (this.pendingSurfaceGatherCells) {
        const queued = this.pendingSurfaceGatherCells;
        this.pendingSurfaceGatherCells = null;
        this.applySurfaceGatherCells(queued);
      }

      const totalCells = this.voxel.nx * this.voxel.ny * this.voxel.nz;
      const batchSubsteps = Math.max(1, Math.min(this.maxBatchSubsteps, substeps));
      const [cellWx, cellWy, cellWz] = calculateDispatchWorkgroups(totalCells);
      const [domWx, domWy, domWz] = calculateDispatchWorkgroups(Math.max(1, this.domainBoundaryCount));
      const collideWx = Math.ceil(this.voxel.nx / 8);
      const collideWy = Math.ceil(this.voxel.ny / 4);
      const collideWz = Math.ceil(this.voxel.nz / 2);

      // Upload all substep uniform slots in a single writeBuffer call
      this.writeSubstepParamsBatch(batchSubsteps);

      // Dispatch ALL substeps + Post-Process Slice + Workgroup Force Reduction + optional Phase 5 GPU passes
      // in ONE CommandEncoder and ONE queue.submit() with zero per-frame core BindGroup allocations!
      const { width, height } = this.getSliceDimensions();
      const slicePixels = width * height;
      const sliceBytes = slicePixels * 4;

      const boundaryCellCount = this.voxel.boundaryCellCount;
      const forceWorkgroups = boundaryCellCount > 0 ? Math.ceil(boundaryCellCount / 64) : 0;
      const forceBytes = Math.max(16, forceWorkgroups * 16);

      const canSurfaceGather =
        extractSurfaceGather &&
        !readMacroField &&
        this.surfaceGatherPipeline !== null &&
        this.surfaceGatherCellCount > 0 &&
        this.surfaceGatherParamsBuffer !== null &&
        this.surfaceCellIndicesBuffer !== null &&
        this.surfaceGatherOutBuffer !== null &&
        this.surfaceGatherReadbackBuffer !== null;

      const canVortexGPU =
        extractVortexCores &&
        this.vortexQPipeline !== null &&
        this.vortexCompactPipeline !== null;

      if (canVortexGPU) {
        this.ensureVortexBuffers(totalCells);
        const vpBuf = new ArrayBuffer(32);
        const vpU32 = new Uint32Array(vpBuf);
        const vpF32 = new Float32Array(vpBuf);
        vpU32[0] = this.voxel.nx;
        vpU32[1] = this.voxel.ny;
        vpU32[2] = this.voxel.nz;
        vpU32[3] = totalCells;
        vpF32[4] = this.voxel.dx;
        vpF32[5] = vortexThreshold;
        vpU32[6] = this.maxVortexInstances;
        vpU32[7] = 0;
        this.device.queue.writeBuffer(this.vortexParamsBuffer!, 0, vpBuf);
      }

      const encoder = this.device.createCommandEncoder();
      if (canVortexGPU) {
        encoder.clearBuffer(this.vortexStatsBuffer!, 0, 16);
      }

      const pass = encoder.beginComputePass();

      for (let s = 0; s < batchSubsteps; s++) {
        pass.setPipeline(this.collidePipeline);
        pass.setBindGroup(0, this.cachedCollideBG[this.pingPong][s]);
        pass.dispatchWorkgroups(collideWx, collideWy, collideWz);

        if (this.domainBoundaryCount > 0) {
          pass.setPipeline(this.boundaryPipeline);
          pass.setBindGroup(0, this.cachedBoundaryBG[this.pingPong][s]);
          pass.dispatchWorkgroups(domWx, domWy, domWz);
        }

        this.pingPong = 1 - this.pingPong;
        this.stepCount++;
      }

      pass.setPipeline(this.postProcessPipeline);
      pass.setBindGroup(0, this.cachedPostBG[batchSubsteps - 1]);
      const [postWx, postWy, postWz] = calculateDispatchWorkgroups(slicePixels);
      pass.dispatchWorkgroups(postWx, postWy, postWz);

      if (boundaryCellCount > 0) {
        pass.setPipeline(this.forcesPipeline);
        pass.setBindGroup(0, this.cachedForceBG[this.pingPong]!);
        const [forceWx, forceWy, forceWz] = calculateDispatchWorkgroups(boundaryCellCount);
        pass.dispatchWorkgroups(forceWx, forceWy, forceWz);
      }

      if (canSurfaceGather) {
        const gatherBG = this.device.createBindGroup({
          layout: this.surfaceGatherPipeline!.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.surfaceGatherParamsBuffer! } },
            { binding: 1, resource: { buffer: this.macroBuffer! } },
            { binding: 2, resource: { buffer: this.surfaceCellIndicesBuffer! } },
            { binding: 3, resource: { buffer: this.surfaceGatherOutBuffer! } },
          ],
        });
        pass.setPipeline(this.surfaceGatherPipeline!);
        pass.setBindGroup(0, gatherBG);
        const [gWx, gWy, gWz] = calculateDispatchWorkgroups(this.surfaceGatherCellCount);
        pass.dispatchWorkgroups(gWx, gWy, gWz);
      }

      if (canVortexGPU) {
        const vortexQBG = this.device.createBindGroup({
          layout: this.vortexQPipeline!.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.vortexParamsBuffer! } },
            { binding: 1, resource: { buffer: this.cellFlagsBuffer! } },
            { binding: 2, resource: { buffer: this.macroBuffer! } },
            { binding: 3, resource: { buffer: this.vortexFieldBuffer! } },
            { binding: 4, resource: { buffer: this.vortexStatsBuffer! } },
          ],
        });
        pass.setPipeline(this.vortexQPipeline!);
        pass.setBindGroup(0, vortexQBG);
        pass.dispatchWorkgroups(cellWx, cellWy, cellWz);

        const vortexCompactBG = this.device.createBindGroup({
          layout: this.vortexCompactPipeline!.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.vortexParamsBuffer! } },
            { binding: 1, resource: { buffer: this.cellFlagsBuffer! } },
            { binding: 3, resource: { buffer: this.vortexFieldBuffer! } },
            { binding: 4, resource: { buffer: this.vortexStatsBuffer! } },
            { binding: 5, resource: { buffer: this.vortexInstancesBuffer! } },
          ],
        });
        pass.setPipeline(this.vortexCompactPipeline!);
        pass.setBindGroup(0, vortexCompactBG);
        pass.dispatchWorkgroups(cellWx, cellWy, cellWz);
      }
      pass.end();

      encoder.copyBufferToBuffer(this.sliceRgbaBuffer!, 0, this.sliceReadbackBuffer!, 0, sliceBytes);
      if (boundaryCellCount > 0) {
        encoder.copyBufferToBuffer(this.forceMomentsBuffer!, 0, this.forceReadbackBuffer!, 0, forceBytes);
      }
      const macroBytes = totalCells * 16;
      if (readMacroField && this.macroBuffer && this.macroReadbackBuffer) {
        encoder.copyBufferToBuffer(this.macroBuffer, 0, this.macroReadbackBuffer, 0, macroBytes);
      }
      const gatherBytes = this.surfaceGatherCellCount * 8;
      if (canSurfaceGather) {
        encoder.copyBufferToBuffer(
          this.surfaceGatherOutBuffer!,
          0,
          this.surfaceGatherReadbackBuffer!,
          0,
          gatherBytes
        );
      }
      const vortexInstBytes = this.maxVortexInstances * 32;
      if (canVortexGPU) {
        encoder.copyBufferToBuffer(this.vortexStatsBuffer!, 0, this.vortexStatsReadbackBuffer!, 0, 16);
        encoder.copyBufferToBuffer(
          this.vortexInstancesBuffer!,
          0,
          this.vortexInstancesReadbackBuffer!,
          0,
          vortexInstBytes
        );
      }
      this.device.queue.submit([encoder.finish()]);

      try {
        await Promise.all([
          this.sliceReadbackBuffer!.mapAsync(GPUMapMode.READ, 0, sliceBytes),
          boundaryCellCount > 0
            ? this.forceReadbackBuffer!.mapAsync(GPUMapMode.READ, 0, forceBytes)
            : Promise.resolve(),
          readMacroField && this.macroReadbackBuffer
            ? this.macroReadbackBuffer.mapAsync(GPUMapMode.READ, 0, macroBytes)
            : Promise.resolve(),
          canSurfaceGather
            ? this.surfaceGatherReadbackBuffer!.mapAsync(GPUMapMode.READ, 0, gatherBytes)
            : Promise.resolve(),
          canVortexGPU
            ? this.vortexStatsReadbackBuffer!.mapAsync(GPUMapMode.READ, 0, 16)
            : Promise.resolve(),
          canVortexGPU
            ? this.vortexInstancesReadbackBuffer!.mapAsync(GPUMapMode.READ, 0, vortexInstBytes)
            : Promise.resolve(),
        ]);
      } catch (err: unknown) {
        // Buffer was reallocated/destroyed during a live grid resolution switch or reset
        const isAbort = (err instanceof Error || (typeof DOMException !== 'undefined' && err instanceof DOMException)) && err.name === 'AbortError';
        if (isAbort) {
          return null;
        }
        throw err;
      }

      if (!this.sliceReadbackBuffer) return null;

      const mappedSlice = this.sliceReadbackBuffer.getMappedRange(0, sliceBytes);
      if (!this.cachedSliceRgba || this.cachedSliceRgba.length !== sliceBytes) {
        this.cachedSliceRgba = new Uint8Array(sliceBytes);
      }
      this.cachedSliceRgba.set(new Uint8Array(mappedSlice));
      this.sliceReadbackBuffer.unmap();
      const rgba = this.cachedSliceRgba;

      let macroField: { ux: Float32Array; uy: Float32Array; uz: Float32Array; rho: Float32Array } | undefined = undefined;
      if (readMacroField && this.macroReadbackBuffer) {
        const mappedMacro = new Float32Array(this.macroReadbackBuffer.getMappedRange(0, macroBytes));
        if (!this.cachedMacroUx || this.cachedMacroUx.length !== totalCells) {
          this.cachedMacroUx = new Float32Array(totalCells);
          this.cachedMacroUy = new Float32Array(totalCells);
          this.cachedMacroUz = new Float32Array(totalCells);
          this.cachedMacroRho = new Float32Array(totalCells);
        }
        const ux = this.cachedMacroUx;
        const uy = this.cachedMacroUy!;
        const uz = this.cachedMacroUz!;
        const rho = this.cachedMacroRho!;
        for (let i = 0; i < totalCells; i++) {
          const b = i * 4;
          ux[i] = mappedMacro[b];
          uy[i] = mappedMacro[b + 1];
          uz[i] = mappedMacro[b + 2];
          rho[i] = mappedMacro[b + 3];
        }
        this.macroReadbackBuffer.unmap();
        macroField = { ux, uy, uz, rho };
      }

      let surfaceGatherData: Float32Array | undefined = undefined;
      if (canSurfaceGather && this.surfaceGatherReadbackBuffer) {
        const mappedGather = new Float32Array(
          this.surfaceGatherReadbackBuffer.getMappedRange(0, gatherBytes)
        );
        this.surfaceGatherCpuBuf.set(mappedGather);
        this.surfaceGatherReadbackBuffer.unmap();
        surfaceGatherData = this.surfaceGatherCpuBuf;
      }

      let vortexData: CompactVortexGPUData | undefined = undefined;
      if (canVortexGPU && this.vortexStatsReadbackBuffer && this.vortexInstancesReadbackBuffer) {
        const statsBuf = this.vortexStatsReadbackBuffer.getMappedRange(0, 16);
        const statsF32 = new Float32Array(statsBuf);
        const statsU32 = new Uint32Array(statsBuf);
        const maxQ = Math.max(1e-6, statsF32[0]);
        const maxOmega = Math.max(1e-6, statsF32[1]);
        const instanceCount = Math.min(this.maxVortexInstances, statsU32[2]);
        this.vortexStatsReadbackBuffer.unmap();

        const mappedInst = new Float32Array(
          this.vortexInstancesReadbackBuffer.getMappedRange(0, vortexInstBytes)
        );
        if (instanceCount > 0) {
          this.vortexCpuInstances.set(mappedInst.subarray(0, instanceCount * 8));
        }
        this.vortexInstancesReadbackBuffer.unmap();

        vortexData = {
          maxQ,
          maxOmega,
          instanceCount,
          instances: this.vortexCpuInstances,
        };
      }

      let fxLat = 0;
      let fyLat = 0;
      let fzLat = 0;
      let mzLat = 0;

      if (forceWorkgroups > 0 && this.forceReadbackBuffer) {
        const mappedForce = new Float32Array(this.forceReadbackBuffer.getMappedRange(0, forceBytes));
        for (let w = 0; w < forceWorkgroups; w++) {
          const base = w * 4;
          fxLat += mappedForce[base];
          fyLat += mappedForce[base + 1];
          fzLat += mappedForce[base + 2];
          mzLat += mappedForce[base + 3];
        }
        this.forceReadbackBuffer.unmap();
      }

      const normForces = computeNormalizedForceCoefficients({
        fxLat,
        fyLat,
        fzLat,
        mzLat,
        totalCutFaceLinks: this.totalCutFaceLinks,
        voxel: this.voxel,
        uInletLattice: this.config.uInletLattice,
        nuLattice: this.config.nuLattice,
        trueSurfaceAreaM2: this.config.trueSurfaceAreaM2,
        frontalAreaM2: this.config.frontalAreaM2,
        characteristicLengthM: this.config.characteristicLengthM,
        boundingBoxSize: this.config.boundingBoxSize,
        tunnel: this.config.tunnel,
      });

      const forceReadout = this.forceTracker.pushSample({
        step: this.stepCount,
        cd: normForces.cdCorrected,
        cl: normForces.cl,
        cm: normForces.cmPitch,
        xcp: normForces.centerOfPressureX,
        windSpeed: this.config.windSpeedMps,
        fluid: this.config.fluid,
        frontalAreaM2: this.config.frontalAreaM2,
      });

      return {
        width,
        height,
        rgba,
        stepCount: this.stepCount,
        forceReadout,
        macroField,
        surfaceGatherData,
        vortexData,
      };
    } finally {
      this.isBusy = false;
    }
  }

  public resetFlow(): void {
    this.stepCount = 0;
    this.pingPong = 0;
    this.forceTracker.reset(60);
    if (this.cpuSolver) {
      this.cpuSolver.resetEquilibrium();
    }
    if (this.device && this.voxel) {
      this.uploadUniformParams();
      this.dispatchInitPass();
    }
  }

  public getStepCount(): number {
    return this.stepCount;
  }

  private destroyBuffers(): void {
    this.paramsBuffer?.destroy();
    this.forceParamsBuffer?.destroy();
    this.cellFlagsBuffer?.destroy();
    this.domainBoundaryIndicesBuffer?.destroy();
    this.domainBoundaryIndicesBuffer = null;
    this.domainBoundaryCount = 0;
    this.cachedCollideBG = [[], []];
    this.cachedBoundaryBG = [[], []];
    this.cachedPostBG = [];
    this.cachedForceBG = [null, null];
    this.fBufferA?.destroy();
    this.fBufferB?.destroy();
    this.macroBuffer?.destroy();
    this.macroReadbackBuffer?.destroy();
    this.boundaryMapBuffer?.destroy();
    this.boundaryIndicesBuffer?.destroy();
    this.boundaryQBuffer?.destroy();
    this.forceMomentsBuffer?.destroy();
    this.forceReadbackBuffer?.destroy();
    this.sliceRgbaBuffer?.destroy();
    this.sliceReadbackBuffer?.destroy();
    this.vortexParamsBuffer?.destroy();
    this.vortexFieldBuffer?.destroy();
    this.vortexStatsBuffer?.destroy();
    this.vortexStatsReadbackBuffer?.destroy();
    this.vortexInstancesBuffer?.destroy();
    this.vortexInstancesReadbackBuffer?.destroy();
    this.surfaceGatherParamsBuffer?.destroy();
    this.surfaceCellIndicesBuffer?.destroy();
    this.surfaceGatherOutBuffer?.destroy();
    this.surfaceGatherReadbackBuffer?.destroy();

    this.vortexParamsBuffer = null;
    this.vortexFieldBuffer = null;
    this.vortexStatsBuffer = null;
    this.vortexStatsReadbackBuffer = null;
    this.vortexInstancesBuffer = null;
    this.vortexInstancesReadbackBuffer = null;
    this.surfaceGatherParamsBuffer = null;
    this.surfaceCellIndicesBuffer = null;
    this.surfaceGatherOutBuffer = null;
    this.surfaceGatherReadbackBuffer = null;
    this.surfaceGatherCellCount = 0;

    this.cachedMacroUx = null;
    this.cachedMacroUy = null;
    this.cachedMacroUz = null;
    this.cachedMacroRho = null;
  }
}
