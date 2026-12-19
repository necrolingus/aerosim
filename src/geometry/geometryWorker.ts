import type { GridResolution, MeshStats, TunnelDimensions, Vector3D } from '../core/types';
import { MeshBVH, type SerializedMeshBVH } from './bvh';
import type { FrontalAreaMaskResult } from './frontalArea';
import {
  computeGeometryInvariantsFromRaw,
  computeTransformedMeshMetricsFromRaw,
  normalizeAndCenterGeometry,
  parseSTL,
  type GeometryInvariants,
} from './stlLoader';
import { voxelizeFromBVH, type VoxelGridResult } from './voxelizer';

export type GeometryWorkerRequest =
  | {
      type: 'parseSTL';
      jobId: number;
      buffer: ArrayBuffer;
    }
  | {
      type: 'setGeometry';
      jobId: number;
      positions: Float32Array;
      indices: Uint32Array | Uint16Array | null;
    }
  | {
      type: 'processMesh';
      jobId: number;
      name: string;
      matrixElements: number[];
      scale: Vector3D;
      tunnel: TunnelDimensions;
      grid: Pick<GridResolution, 'nx' | 'ny' | 'nz'>;
    };

export type GeometryWorkerResponse =
  | {
      type: 'parseSTLResult';
      jobId: number;
      positions: Float32Array;
      normals: Float32Array;
      autoScaledFromMm: boolean;
      invariants: GeometryInvariants;
    }
  | {
      type: 'setGeometryResult';
      jobId: number;
      invariants: GeometryInvariants;
    }
  | {
      type: 'processMeshResult';
      jobId: number;
      voxel: VoxelGridResult;
      meshStats: MeshStats;
      trueSurfaceAreaM2: number;
      frontalMask: FrontalAreaMaskResult;
      bvh: SerializedMeshBVH;
    }
  | {
      type: 'error';
      jobId: number;
      message: string;
    };

let cachedPositions: Float32Array | null = null;
let cachedIndices: Uint32Array | Uint16Array | null = null;
let cachedInvariants: GeometryInvariants | null = null;

function collectUniqueTransferables(arrays: Array<{ buffer: ArrayBufferLike }>): Transferable[] {
  const seen = new Set<ArrayBuffer>();
  const list: Transferable[] = [];
  for (const arr of arrays) {
    if (arr.buffer instanceof ArrayBuffer && arr.buffer.byteLength > 0 && !seen.has(arr.buffer)) {
      seen.add(arr.buffer);
      list.push(arr.buffer);
    }
  }
  return list;
}

self.onmessage = (event: MessageEvent<GeometryWorkerRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'parseSTL') {
      const rawGeom = parseSTL(req.buffer);
      const { geometry, autoScaledFromMm } = normalizeAndCenterGeometry(rawGeom);

      const posAttr = geometry.getAttribute('position');
      const normAttr = geometry.getAttribute('normal');
      const positions = new Float32Array(posAttr.array as Float32Array);
      const normals = normAttr
        ? new Float32Array(normAttr.array as Float32Array)
        : new Float32Array(positions.length);

      const vertexCount = Math.floor(positions.length / 3);
      const triCount = Math.floor(vertexCount / 3);
      const invariants = computeGeometryInvariantsFromRaw(positions, null, vertexCount, triCount);

      // Keep a worker-side copy for subsequent voxelization/frontal-area jobs
      cachedPositions = new Float32Array(positions);
      cachedIndices = null;
      cachedInvariants = invariants;

      geometry.dispose();

      const resp: GeometryWorkerResponse = {
        type: 'parseSTLResult',
        jobId: req.jobId,
        positions,
        normals,
        autoScaledFromMm,
        invariants,
      };
      self.postMessage(resp, { transfer: collectUniqueTransferables([positions, normals]) });
      return;
    }

    if (req.type === 'setGeometry') {
      cachedPositions = req.positions;
      cachedIndices = req.indices;
      const vertexCount = Math.floor(cachedPositions.length / 3);
      const triCount = cachedIndices ? Math.floor(cachedIndices.length / 3) : Math.floor(vertexCount / 3);
      cachedInvariants = computeGeometryInvariantsFromRaw(
        cachedPositions,
        cachedIndices,
        vertexCount,
        triCount
      );

      const resp: GeometryWorkerResponse = {
        type: 'setGeometryResult',
        jobId: req.jobId,
        invariants: cachedInvariants,
      };
      self.postMessage(resp);
      return;
    }

    if (req.type === 'processMesh') {
      if (!cachedPositions || !cachedInvariants) {
        throw new Error('Geometry worker has no active mesh loaded.');
      }

      const t0 = performance.now();
      const bvh = MeshBVH.fromRawBuffers(cachedPositions, cachedIndices, req.matrixElements);
      const voxel = voxelizeFromBVH(bvh, req.tunnel, req.grid, t0);

      const vertexCount = Math.floor(cachedPositions.length / 3);
      const { meshStats, trueSurfaceAreaM2, frontalMask } = computeTransformedMeshMetricsFromRaw({
        posArray: cachedPositions,
        indexArray: cachedIndices,
        vertexCount,
        name: req.name,
        invariants: cachedInvariants,
        matrixElements: req.matrixElements,
        scale: req.scale,
        gridResolution: 512,
      });

      const bvhSerialized = bvh.serialize();
      const resp: GeometryWorkerResponse = {
        type: 'processMeshResult',
        jobId: req.jobId,
        voxel,
        meshStats,
        trueSurfaceAreaM2,
        frontalMask,
        bvh: bvhSerialized,
      };

      const transferables = collectUniqueTransferables([
        voxel.cellFlags,
        voxel.boundaryIndexMap,
        voxel.boundaryCellIndices,
        voxel.boundaryQValues,
        voxel.boundaryMinQ,
        frontalMask.mask,
        bvhSerialized.triData,
        bvhSerialized.triNormals,
        bvhSerialized.nodeBounds,
        bvhSerialized.nodeLeftOrFirst,
        bvhSerialized.nodeTriCount,
        bvhSerialized.triIndices,
      ]);

      self.postMessage(resp, { transfer: transferables });
      return;
    }
  } catch (err) {
    const resp: GeometryWorkerResponse = {
      type: 'error',
      jobId: req.jobId,
      message: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(resp);
  }
};
