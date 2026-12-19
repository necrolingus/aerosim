import * as THREE from 'three';
import type { MeshStats, ModelTransform } from '../core/types';
import { computeProjectedFrontalArea, computeProjectedFrontalAreaFromRaw, type FrontalAreaMaskResult } from './frontalArea';

/**
 * Transform-invariant topological and local geometric properties of a mesh.
 * Computed once per model load and reused across transforms, sliders, and tunnel changes.
 */
export interface GeometryInvariants {
  triangleCount: number;
  vertexCount: number;
  isWatertight: boolean;
  openEdgeCount: number;
  localVolume: number;
  localSurfaceArea: number;
}

/**
 * Parses an ArrayBuffer containing either a Binary STL or ASCII STL file
 * and returns a centered, normals-computed THREE.BufferGeometry.
 */
export function parseSTL(buffer: ArrayBuffer): THREE.BufferGeometry {
  if (buffer.byteLength < 84) {
    return parseAsciiSTL(new TextDecoder().decode(buffer));
  }

  const view = new DataView(buffer);
  const faceCount = view.getUint32(80, true);
  const expectedByteLength = 84 + faceCount * 50;

  // Check if file size matches binary STL specification
  if (expectedByteLength === buffer.byteLength) {
    return parseBinarySTL(view, faceCount);
  }

  // Otherwise check if it starts with 'solid' and is ASCII
  const headerText = new TextDecoder().decode(new Uint8Array(buffer, 0, Math.min(256, buffer.byteLength)));
  if (headerText.trimStart().toLowerCase().startsWith('solid')) {
    const fullText = new TextDecoder().decode(buffer);
    if (fullText.includes('facet') && fullText.includes('vertex')) {
      return parseAsciiSTL(fullText);
    }
  }

  // Fallback to binary if faceCount fits within buffer
  if (expectedByteLength <= buffer.byteLength && faceCount > 0) {
    return parseBinarySTL(view, faceCount);
  }

  throw new Error('Invalid or corrupted STL file.');
}

function parseBinarySTL(view: DataView, faceCount: number): THREE.BufferGeometry {
  const positions = new Float32Array(faceCount * 9);

  let offset = 84;
  for (let i = 0; i < faceCount; i++) {
    // Skip 12-byte facet normal (recomputed cleanly below via computeVertexNormals)
    offset += 12;

    const baseIdx = i * 9;
    positions[baseIdx] = view.getFloat32(offset, true);
    positions[baseIdx + 1] = view.getFloat32(offset + 4, true);
    positions[baseIdx + 2] = view.getFloat32(offset + 8, true);
    positions[baseIdx + 3] = view.getFloat32(offset + 12, true);
    positions[baseIdx + 4] = view.getFloat32(offset + 16, true);
    positions[baseIdx + 5] = view.getFloat32(offset + 20, true);
    positions[baseIdx + 6] = view.getFloat32(offset + 24, true);
    positions[baseIdx + 7] = view.getFloat32(offset + 28, true);
    positions[baseIdx + 8] = view.getFloat32(offset + 32, true);

    offset += 38; // 36 bytes vertices + 2-byte attribute byte count
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.computeVertexNormals();
  return geometry;
}

function parseAsciiSTL(text: string): THREE.BufferGeometry {
  const positions: number[] = [];
  const vertexRegex = /vertex\s+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)/g;

  let match: RegExpExecArray | null;
  while ((match = vertexRegex.exec(text)) !== null) {
    positions.push(parseFloat(match[1]), parseFloat(match[2]), parseFloat(match[3]));
  }

  if (positions.length < 9 || positions.length % 9 !== 0) {
    throw new Error('ASCII STL file contains no valid triangles.');
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.computeVertexNormals();
  return geometry;
}

/**
 * Centers a geometry around the origin (0,0,0) and optionally normalizes its scale
 * if it was exported in millimeters (e.g. > 10m bounding box) so it fits naturally inside the wind tunnel.
 */
export function normalizeAndCenterGeometry(geometry: THREE.BufferGeometry): {
  geometry: THREE.BufferGeometry;
  autoScaledFromMm: boolean;
} {
  geometry.computeBoundingBox();
  const box = geometry.boundingBox!;
  const center = new THREE.Vector3();
  box.getCenter(center);
  geometry.translate(-center.x, -center.y, -center.z);

  const size = new THREE.Vector3();
  box.getSize(size);
  const maxDim = Math.max(size.x, size.y, size.z);

  let autoScaledFromMm = false;
  // STL files from CAD/3D printing slicers (Fusion360, SolidWorks, OpenSCAD) are almost always in millimeters.
  // If maxDim > 10 units, convert mm -> meters (scale by 0.001), or if still tiny/huge, normalize to ~1.0m.
  if (maxDim > 10.0) {
    const scaleFactor = maxDim > 50 ? 0.001 : 1.0 / maxDim;
    geometry.scale(scaleFactor, scaleFactor, scaleFactor);
    autoScaledFromMm = true;
  }

  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return { geometry, autoScaledFromMm };
}

/**
 * Computes transform-invariant mesh topology (watertightness, open edges), local signed volume,
 * and local surface area directly from raw vertex/index arrays.
 */
export function computeGeometryInvariantsFromRaw(
  posArray: ArrayLike<number>,
  indexArray: ArrayLike<number> | null,
  vertexCount: number,
  triangleCount: number
): GeometryInvariants {
  let signedVolume6 = 0;
  let localSurfaceArea = 0;

  // Watertightness via quantized vertex IDs + numeric undirected edge keys (avoids edge-pair string GC)
  const checkWatertight = triangleCount > 0 && triangleCount <= 100000;
  const vertIdMap = checkWatertight ? new Map<string, number>() : null;
  const edgeCounts = checkWatertight ? new Map<number, number>() : null;
  let nextVertId = 0;

  const getVertId = (x: number, y: number, z: number): number => {
    const k = `${Math.round(x * 1e5)},${Math.round(y * 1e5)},${Math.round(z * 1e5)}`;
    let id = vertIdMap!.get(k);
    if (id === undefined) {
      id = nextVertId++;
      vertIdMap!.set(k, id);
    }
    return id;
  };

  const addEdge = (a: number, b: number) => {
    if (a === b) return;
    // triangleCount <= 100k => nextVertId <= 300k < 2^20 (1,048,576), so a * 1048576 + b < 3.2e11 << MAX_SAFE_INTEGER
    const key = a < b ? a * 1048576 + b : b * 1048576 + a;
    edgeCounts!.set(key, (edgeCounts!.get(key) ?? 0) + 1);
  };

  for (let t = 0; t < triangleCount; t++) {
    let i0: number, i1: number, i2: number;
    if (indexArray) {
      const t3 = t * 3;
      i0 = indexArray[t3] * 3;
      i1 = indexArray[t3 + 1] * 3;
      i2 = indexArray[t3 + 2] * 3;
    } else {
      const t9 = t * 9;
      i0 = t9;
      i1 = t9 + 3;
      i2 = t9 + 6;
    }

    const ax = posArray[i0], ay = posArray[i0 + 1], az = posArray[i0 + 2];
    const bx = posArray[i1], by = posArray[i1 + 1], bz = posArray[i1 + 2];
    const cx = posArray[i2], cy = posArray[i2 + 1], cz = posArray[i2 + 2];

    if (checkWatertight) {
      const k0 = getVertId(ax, ay, az);
      const k1 = getVertId(bx, by, bz);
      const k2 = getVertId(cx, cy, cz);
      addEdge(k0, k1);
      addEdge(k1, k2);
      addEdge(k2, k0);
    }

    signedVolume6 +=
      ax * (by * cz - bz * cy) +
      ay * (bz * cx - bx * cz) +
      az * (bx * cy - by * cx);

    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    localSurfaceArea += 0.5 * Math.sqrt(nx * nx + ny * ny + nz * nz);
  }

  let openEdgeCount = 0;
  if (edgeCounts) {
    for (const count of edgeCounts.values()) {
      if (count !== 2) {
        openEdgeCount++;
      }
    }
  }

  return {
    triangleCount,
    vertexCount,
    isWatertight: openEdgeCount === 0 && triangleCount > 0,
    openEdgeCount,
    localVolume: Math.abs(signedVolume6) / 6.0,
    localSurfaceArea,
  };
}

export function computeGeometryInvariants(geometry: THREE.BufferGeometry): GeometryInvariants {
  const posAttr = geometry.getAttribute('position');
  if (!posAttr) {
    return {
      triangleCount: 0,
      vertexCount: 0,
      isWatertight: false,
      openEdgeCount: 0,
      localVolume: 0,
      localSurfaceArea: 0,
    };
  }
  const indexAttr = geometry.getIndex();
  const posArray = posAttr.array as ArrayLike<number>;
  const indexArray = indexAttr ? (indexAttr.array as ArrayLike<number>) : null;
  const triangleCount = indexArray ? Math.floor(indexArray.length / 3) : Math.floor(posAttr.count / 3);
  return computeGeometryInvariantsFromRaw(posArray, indexArray, posAttr.count, triangleCount);
}

/**
 * Computes transformed bounding box, exact world volume, exact true surface area, and frontal area
 * using cached GeometryInvariants so watertightness and redundant passes are never repeated.
 */
export function computeTransformedMeshMetricsFromRaw(params: {
  posArray: ArrayLike<number>;
  indexArray: ArrayLike<number> | null;
  vertexCount: number;
  name: string;
  invariants: GeometryInvariants;
  matrixElements: ArrayLike<number>;
  scale: { x: number; y: number; z: number };
  gridResolution?: number;
}): {
  meshStats: MeshStats;
  trueSurfaceAreaM2: number;
  frontalMask: FrontalAreaMaskResult;
} {
  const { posArray, indexArray, vertexCount, name, invariants, matrixElements: m, scale, gridResolution = 512 } = params;

  const m0 = m[0], m1 = m[1], m2 = m[2];
  const m4 = m[4], m5 = m[5], m6 = m[6];
  const m8 = m[8], m9 = m[9], m10 = m[10];
  const m12 = m[12], m13 = m[13], m14 = m[14];

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let i = 0; i < vertexCount; i++) {
    const i3 = i * 3;
    const x = posArray[i3];
    const y = posArray[i3 + 1];
    const z = posArray[i3 + 2];
    const wx = m0 * x + m4 * y + m8 * z + m12;
    const wy = m1 * x + m5 * y + m9 * z + m13;
    const wz = m2 * x + m6 * y + m10 * z + m14;
    if (wx < minX) minX = wx;
    if (wx > maxX) maxX = wx;
    if (wy < minY) minY = wy;
    if (wy > maxY) maxY = wy;
    if (wz < minZ) minZ = wz;
    if (wz > maxZ) maxZ = wz;
  }

  const sizeX = vertexCount > 0 ? Math.max(0, maxX - minX) : 0;
  const sizeY = vertexCount > 0 ? Math.max(0, maxY - minY) : 0;
  const sizeZ = vertexCount > 0 ? Math.max(0, maxZ - minZ) : 0;

  // Volume scales strictly by |sx * sy * sz| under rigid rotation + translation + scale
  const absSx = Math.abs(scale.x);
  const absSy = Math.abs(scale.y);
  const absSz = Math.abs(scale.z);
  const worldVolume = invariants.localVolume * absSx * absSy * absSz;

  // Surface area scales strictly by s^2 for uniform scale; fallback to exact triangle sum for non-uniform scale
  let trueSurfaceAreaM2: number;
  if (Math.abs(absSx - absSy) < 1e-6 && Math.abs(absSy - absSz) < 1e-6) {
    trueSurfaceAreaM2 = invariants.localSurfaceArea * absSx * absSx;
  } else {
    trueSurfaceAreaM2 = 0;
    const triCount = invariants.triangleCount;
    for (let t = 0; t < triCount; t++) {
      let i0: number, i1: number, i2: number;
      if (indexArray) {
        const t3 = t * 3;
        i0 = indexArray[t3] * 3;
        i1 = indexArray[t3 + 1] * 3;
        i2 = indexArray[t3 + 2] * 3;
      } else {
        const t9 = t * 9;
        i0 = t9;
        i1 = t9 + 3;
        i2 = t9 + 6;
      }
      const x0 = posArray[i0], y0 = posArray[i0 + 1], z0 = posArray[i0 + 2];
      const x1 = posArray[i1], y1 = posArray[i1 + 1], z1 = posArray[i1 + 2];
      const x2 = posArray[i2], y2 = posArray[i2 + 1], z2 = posArray[i2 + 2];

      const ax = m0 * x0 + m4 * y0 + m8 * z0 + m12;
      const ay = m1 * x0 + m5 * y0 + m9 * z0 + m13;
      const az = m2 * x0 + m6 * y0 + m10 * z0 + m14;

      const bx = m0 * x1 + m4 * y1 + m8 * z1 + m12;
      const by = m1 * x1 + m5 * y1 + m9 * z1 + m13;
      const bz = m2 * x1 + m6 * y1 + m10 * z1 + m14;

      const cx = m0 * x2 + m4 * y2 + m8 * z2 + m12;
      const cy = m1 * x2 + m5 * y2 + m9 * z2 + m13;
      const cz = m2 * x2 + m6 * y2 + m10 * z2 + m14;

      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      trueSurfaceAreaM2 += 0.5 * Math.sqrt(nx * nx + ny * ny + nz * nz);
    }
  }

  const frontalMask = computeProjectedFrontalAreaFromRaw(
    posArray,
    indexArray,
    vertexCount,
    invariants.triangleCount,
    m,
    gridResolution
  );

  const characteristicLength = Math.max(1e-4, sizeX);

  return {
    meshStats: {
      name,
      triangleCount: invariants.triangleCount,
      vertexCount: invariants.vertexCount,
      isWatertight: invariants.isWatertight,
      openEdgeCount: invariants.openEdgeCount,
      boundingBoxSize: { x: sizeX, y: sizeY, z: sizeZ },
      characteristicLength,
      frontalArea: frontalMask.area,
      volume: worldVolume,
    },
    trueSurfaceAreaM2,
    frontalMask,
  };
}

/**
 * Analyzes topological watertightness (manifold closed edges), signed volume,
 * transformed bounding box, characteristic streamwise length (L_ref), and exact frontal area (A_ref).
 */
export function computeMeshStats(
  geometry: THREE.BufferGeometry,
  name: string,
  transform: ModelTransform,
  cachedInvariants?: GeometryInvariants
): MeshStats {
  const posAttr = geometry.getAttribute('position');
  const invariants = cachedInvariants ?? computeGeometryInvariants(geometry);

  // Build world transformation matrix from transform state
  const matrix = new THREE.Matrix4();
  const euler = new THREE.Euler(
    THREE.MathUtils.degToRad(transform.rotationDeg.x),
    THREE.MathUtils.degToRad(transform.rotationDeg.y),
    THREE.MathUtils.degToRad(transform.rotationDeg.z),
    'XYZ'
  );
  const quaternion = new THREE.Quaternion().setFromEuler(euler);
  const posVec = new THREE.Vector3(transform.position.x, transform.position.y, transform.position.z);
  const scaleVec = new THREE.Vector3(transform.scale.x, transform.scale.y, transform.scale.z);
  matrix.compose(posVec, quaternion, scaleVec);

  if (!posAttr) {
    return {
      name,
      triangleCount: 0,
      vertexCount: 0,
      isWatertight: false,
      openEdgeCount: 0,
      boundingBoxSize: { x: 0, y: 0, z: 0 },
      characteristicLength: 1e-4,
      frontalArea: 0,
      volume: 0,
    };
  }

  const posArray = posAttr.array as ArrayLike<number>;
  const m = matrix.elements;
  const m0 = m[0], m1 = m[1], m2 = m[2];
  const m4 = m[4], m5 = m[5], m6 = m[6];
  const m8 = m[8], m9 = m[9], m10 = m[10];
  const m12 = m[12], m13 = m[13], m14 = m[14];

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  const vertexCount = posAttr.count;
  for (let i = 0; i < vertexCount; i++) {
    const i3 = i * 3;
    const x = posArray[i3];
    const y = posArray[i3 + 1];
    const z = posArray[i3 + 2];
    const wx = m0 * x + m4 * y + m8 * z + m12;
    const wy = m1 * x + m5 * y + m9 * z + m13;
    const wz = m2 * x + m6 * y + m10 * z + m14;
    if (wx < minX) minX = wx;
    if (wx > maxX) maxX = wx;
    if (wy < minY) minY = wy;
    if (wy > maxY) maxY = wy;
    if (wz < minZ) minZ = wz;
    if (wz > maxZ) maxZ = wz;
  }

  const sizeX = vertexCount > 0 ? Math.max(0, maxX - minX) : 0;
  const sizeY = vertexCount > 0 ? Math.max(0, maxY - minY) : 0;
  const sizeZ = vertexCount > 0 ? Math.max(0, maxZ - minZ) : 0;

  const frontalArea = computeProjectedFrontalArea(geometry, matrix, 512);
  const characteristicLength = Math.max(1e-4, sizeX);
  const volume =
    invariants.localVolume *
    Math.abs(transform.scale.x * transform.scale.y * transform.scale.z);

  return {
    name,
    triangleCount: invariants.triangleCount,
    vertexCount: invariants.vertexCount,
    isWatertight: invariants.isWatertight,
    openEdgeCount: invariants.openEdgeCount,
    boundingBoxSize: { x: sizeX, y: sizeY, z: sizeZ },
    characteristicLength,
    frontalArea,
    volume,
  };
}
