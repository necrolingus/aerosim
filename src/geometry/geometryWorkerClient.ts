import * as THREE from 'three';
import type { GridResolution, MeshStats, TunnelDimensions, Vector3D } from '../core/types';
import { MeshBVH } from './bvh';
import type { FrontalAreaMaskResult } from './frontalArea';
import {
  computeGeometryInvariants,
  computeTransformedMeshMetricsFromRaw,
  normalizeAndCenterGeometry,
  parseSTL,
  type GeometryInvariants,
} from './stlLoader';
import { voxelizeFromBVH, type VoxelGridResult } from './voxelizer';
import type { GeometryWorkerRequest, GeometryWorkerResponse } from './geometryWorker';

export interface ParsedSTLWorkerOutput {
  geometry: THREE.BufferGeometry;
  autoScaledFromMm: boolean;
  invariants: GeometryInvariants;
}

export interface ProcessedMeshWorkerOutput {
  voxel: VoxelGridResult;
  meshStats: MeshStats;
  trueSurfaceAreaM2: number;
  frontalMask: FrontalAreaMaskResult;
  bvh: MeshBVH;
}

interface PendingJob {
  resolve: (value: GeometryWorkerResponse) => void;
  reject: (err: Error) => void;
}

/**
 * Offloads heavy STL parsing, BVH construction, 3D sub-grid voxelization, and frontal-area
 * rasterization to a dedicated Web Worker so the main thread & 60 FPS viewport stay responsive.
 * Gracefully falls back to synchronous execution when Web Workers are unavailable.
 */
export class GeometryWorkerClient {
  private worker: Worker | null = null;
  private nextJobId = 1;
  private pending = new Map<number, PendingJob>();

  // Fallback state if Worker is unavailable
  private fallbackGeometry: THREE.BufferGeometry | null = null;
  private fallbackInvariants: GeometryInvariants | null = null;

  constructor() {
    if (typeof Worker !== 'undefined') {
      try {
        this.worker = new Worker(new URL('./geometryWorker.ts', import.meta.url), {
          type: 'module',
        });
        this.worker.onmessage = (event: MessageEvent<GeometryWorkerResponse>) => {
          const msg = event.data;
          const job = this.pending.get(msg.jobId);
          if (!job) return;
          this.pending.delete(msg.jobId);
          if (msg.type === 'error') {
            job.reject(new Error(msg.message));
          } else {
            job.resolve(msg);
          }
        };
        this.worker.onerror = (err) => {
          console.error('Geometry worker error, falling back to main thread:', err);
          for (const [, job] of this.pending) {
            job.reject(new Error(err.message || 'Geometry worker crashed'));
          }
          this.pending.clear();
          this.worker?.terminate();
          this.worker = null;
        };
      } catch {
        this.worker = null;
      }
    }
  }

  private postRequest(req: GeometryWorkerRequest, transfer?: Transferable[]): Promise<GeometryWorkerResponse> {
    return new Promise((resolve, reject) => {
      if (!this.worker) {
        reject(new Error('Worker unavailable'));
        return;
      }
      this.pending.set(req.jobId, { resolve, reject });
      if (transfer && transfer.length > 0) {
        this.worker.postMessage(req, transfer);
      } else {
        this.worker.postMessage(req);
      }
    });
  }

  public async parseSTLBuffer(buffer: ArrayBuffer): Promise<ParsedSTLWorkerOutput> {
    if (!this.worker) {
      const rawGeom = parseSTL(buffer);
      const { geometry, autoScaledFromMm } = normalizeAndCenterGeometry(rawGeom);
      const invariants = computeGeometryInvariants(geometry);
      this.fallbackGeometry = geometry;
      this.fallbackInvariants = invariants;
      return { geometry, autoScaledFromMm, invariants };
    }

    const jobId = this.nextJobId++;
    const resp = await this.postRequest({ type: 'parseSTL', jobId, buffer }, [buffer]);
    if (resp.type !== 'parseSTLResult') {
      throw new Error('Unexpected worker response for parseSTL');
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(resp.positions, 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(resp.normals, 3));
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();

    this.fallbackGeometry = geometry;
    this.fallbackInvariants = resp.invariants;

    return {
      geometry,
      autoScaledFromMm: resp.autoScaledFromMm,
      invariants: resp.invariants,
    };
  }

  public async setActiveGeometry(geometry: THREE.BufferGeometry): Promise<GeometryInvariants> {
    this.fallbackGeometry = geometry;

    if (!this.worker) {
      const invariants = computeGeometryInvariants(geometry);
      this.fallbackInvariants = invariants;
      return invariants;
    }

    const posAttr = geometry.getAttribute('position');
    const indexAttr = geometry.getIndex();
    const positions = new Float32Array(posAttr.array as ArrayLike<number>);
    let indices: Uint32Array | Uint16Array | null = null;
    const transfer: Transferable[] = [positions.buffer];

    if (indexAttr) {
      if (indexAttr.array instanceof Uint32Array) {
        indices = new Uint32Array(indexAttr.array);
      } else {
        indices = new Uint16Array(indexAttr.array as ArrayLike<number>);
      }
      transfer.push(indices.buffer);
    }

    const jobId = this.nextJobId++;
    const resp = await this.postRequest(
      { type: 'setGeometry', jobId, positions, indices },
      transfer
    );
    if (resp.type !== 'setGeometryResult') {
      throw new Error('Unexpected worker response for setGeometry');
    }
    this.fallbackInvariants = resp.invariants;
    return resp.invariants;
  }

  public async processMesh(params: {
    name: string;
    worldMatrix?: THREE.Matrix4;
    scale: Vector3D;
    tunnel: TunnelDimensions;
    grid: Pick<GridResolution, 'nx' | 'ny' | 'nz'>;
  }): Promise<ProcessedMeshWorkerOutput> {
    const matrixElements = params.worldMatrix
      ? Array.from(params.worldMatrix.elements)
      : [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

    if (!this.worker) {
      if (!this.fallbackGeometry) {
        throw new Error('No geometry loaded.');
      }
      const t0 = performance.now();
      const bvh = new MeshBVH(this.fallbackGeometry, params.worldMatrix);
      const voxel = voxelizeFromBVH(bvh, params.tunnel, params.grid, t0);
      const invariants = this.fallbackInvariants ?? computeGeometryInvariants(this.fallbackGeometry);
      const posAttr = this.fallbackGeometry.getAttribute('position');
      const indexAttr = this.fallbackGeometry.getIndex();
      const metrics = computeTransformedMeshMetricsFromRaw({
        posArray: posAttr.array as ArrayLike<number>,
        indexArray: indexAttr ? (indexAttr.array as ArrayLike<number>) : null,
        vertexCount: posAttr.count,
        name: params.name,
        invariants,
        matrixElements,
        scale: params.scale,
        gridResolution: 512,
      });
      return {
        voxel,
        meshStats: metrics.meshStats,
        trueSurfaceAreaM2: metrics.trueSurfaceAreaM2,
        frontalMask: metrics.frontalMask,
        bvh,
      };
    }

    const jobId = this.nextJobId++;
    const resp = await this.postRequest({
      type: 'processMesh',
      jobId,
      name: params.name,
      matrixElements,
      scale: params.scale,
      tunnel: params.tunnel,
      grid: params.grid,
    });
    if (resp.type !== 'processMeshResult') {
      throw new Error('Unexpected worker response for processMesh');
    }

    return {
      voxel: resp.voxel,
      meshStats: resp.meshStats,
      trueSurfaceAreaM2: resp.trueSurfaceAreaM2,
      frontalMask: resp.frontalMask,
      bvh: MeshBVH.fromSerialized(resp.bvh),
    };
  }

  public dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    this.pending.clear();
  }
}
