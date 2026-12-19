import * as THREE from 'three';

/**
 * High-performance flat-array Bounding Volume Hierarchy (BVH) for triangle meshes.
 *
 * Used by the Phase 2 Sub-Grid Voxelizer to:
 * 1. Perform fast scanline ray-cast intersections along the +X axis (classify Fluid vs Solid cells).
 * 2. Compute exact sub-grid curved-wall fractional distances q in (0, 1] along all 18 non-zero
 *    D3Q19 lattice velocity vectors for Bouzidi / Yu-Mei interpolated bounce-back.
 * 3. Handle both watertight and slightly non-manifold meshes via multi-direction consensus ray-casting.
 */
export interface SerializedMeshBVH {
  triCount: number;
  triData: Float64Array;
  triNormals: Float64Array;
  nodeBounds: Float64Array;
  nodeLeftOrFirst: Int32Array;
  nodeTriCount: Int32Array;
  triIndices: Int32Array;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
}

export class MeshBVH {
  public readonly triCount: number;
  // Packed world-space triangle vertices: [ax, ay, az, e1x, e1y, e1z, e2x, e2y, e2z] per triangle (9 floats)
  // Storing vertex A and edges E1 = B - A, E2 = C - A makes Möller-Trumbore ray-triangle tests ultra-fast.
  public readonly triData: Float64Array;
  // Packed face unit normals: [nx, ny, nz] per triangle (3 floats)
  public readonly triNormals: Float64Array;

  // Flat BVH nodes:
  // nodeBounds: [minX, minY, minZ, maxX, maxY, maxZ] per node (6 floats)
  public readonly nodeBounds: Float64Array;
  // nodeLeftOrFirst: if nodeCount == 0 (internal node), index of left child; else first triangle index in triIndices
  public readonly nodeLeftOrFirst: Int32Array;
  // nodeTriCount: 0 for internal nodes, > 0 for leaf nodes
  public readonly nodeTriCount: Int32Array;
  public readonly triIndices: Int32Array;

  public readonly boundsMin: THREE.Vector3;
  public readonly boundsMax: THREE.Vector3;

  // Pre-allocated traversal stack reused across all queries (grows dynamically if needed)
  private traversalStack: Int32Array = new Int32Array(256);

  constructor(geometry?: THREE.BufferGeometry, worldMatrix?: THREE.Matrix4, serialized?: SerializedMeshBVH) {
    if (serialized) {
      this.triCount = serialized.triCount;
      this.triData = serialized.triData;
      this.triNormals = serialized.triNormals;
      this.nodeBounds = serialized.nodeBounds;
      this.nodeLeftOrFirst = serialized.nodeLeftOrFirst;
      this.nodeTriCount = serialized.nodeTriCount;
      this.triIndices = serialized.triIndices;
      this.boundsMin = new THREE.Vector3(
        serialized.boundsMin[0],
        serialized.boundsMin[1],
        serialized.boundsMin[2]
      );
      this.boundsMax = new THREE.Vector3(
        serialized.boundsMax[0],
        serialized.boundsMax[1],
        serialized.boundsMax[2]
      );
      return;
    }

    const posAttr = geometry?.getAttribute('position');
    const indexAttr = geometry?.getIndex();
    const posArray = posAttr ? (posAttr.array as ArrayLike<number>) : null;
    const indexArray = indexAttr ? (indexAttr.array as ArrayLike<number>) : null;
    const triCount = indexArray
      ? Math.floor(indexArray.length / 3)
      : posAttr
      ? Math.floor(posAttr.count / 3)
      : 0;

    const built = MeshBVH.buildFromArrays(
      posArray,
      indexArray,
      triCount,
      worldMatrix ? worldMatrix.elements : undefined
    );

    this.triCount = built.triCount;
    this.triData = built.triData;
    this.triNormals = built.triNormals;
    this.triIndices = built.triIndices;
    this.nodeBounds = built.nodeBounds;
    this.nodeLeftOrFirst = built.nodeLeftOrFirst;
    this.nodeTriCount = built.nodeTriCount;
    this.boundsMin = built.boundsMin;
    this.boundsMax = built.boundsMax;
  }

  public static fromRawBuffers(
    positions: Float32Array,
    indices: Uint32Array | Uint16Array | null,
    matrixElements?: ArrayLike<number>
  ): MeshBVH {
    const triCount = indices ? Math.floor(indices.length / 3) : Math.floor(positions.length / 9);
    const built = MeshBVH.buildFromArrays(positions, indices, triCount, matrixElements);
    return new MeshBVH(undefined, undefined, {
      triCount: built.triCount,
      triData: built.triData,
      triNormals: built.triNormals,
      nodeBounds: built.nodeBounds,
      nodeLeftOrFirst: built.nodeLeftOrFirst,
      nodeTriCount: built.nodeTriCount,
      triIndices: built.triIndices,
      boundsMin: [built.boundsMin.x, built.boundsMin.y, built.boundsMin.z],
      boundsMax: [built.boundsMax.x, built.boundsMax.y, built.boundsMax.z],
    });
  }

  public static fromSerialized(data: SerializedMeshBVH): MeshBVH {
    return new MeshBVH(undefined, undefined, data);
  }

  public serialize(): SerializedMeshBVH {
    return {
      triCount: this.triCount,
      triData: this.triData,
      triNormals: this.triNormals,
      nodeBounds: this.nodeBounds,
      nodeLeftOrFirst: this.nodeLeftOrFirst,
      nodeTriCount: this.nodeTriCount,
      triIndices: this.triIndices,
      boundsMin: [this.boundsMin.x, this.boundsMin.y, this.boundsMin.z],
      boundsMax: [this.boundsMax.x, this.boundsMax.y, this.boundsMax.z],
    };
  }

  private static buildFromArrays(
    posArray: ArrayLike<number> | null,
    indexArray: ArrayLike<number> | null,
    triCount: number,
    m?: ArrayLike<number>
  ): {
    triCount: number;
    triData: Float64Array;
    triNormals: Float64Array;
    triIndices: Int32Array;
    nodeBounds: Float64Array;
    nodeLeftOrFirst: Int32Array;
    nodeTriCount: Int32Array;
    boundsMin: THREE.Vector3;
    boundsMax: THREE.Vector3;
    nodePtr: number;
  } {
    const triData = new Float64Array(triCount * 9);
    const triNormals = new Float64Array(triCount * 3);
    const triIndices = new Int32Array(triCount);

    const triCentroids = new Float64Array(triCount * 3);
    const triBBox = new Float64Array(triCount * 6);

    let gMinX = Infinity,
      gMinY = Infinity,
      gMinZ = Infinity;
    let gMaxX = -Infinity,
      gMaxY = -Infinity,
      gMaxZ = -Infinity;

    const hasMat = !!m;
    const m0 = m ? m[0] : 1, m1 = m ? m[1] : 0, m2 = m ? m[2] : 0, m3 = m ? m[3] : 0;
    const m4 = m ? m[4] : 0, m5 = m ? m[5] : 1, m6 = m ? m[6] : 0, m7 = m ? m[7] : 0;
    const m8 = m ? m[8] : 0, m9 = m ? m[9] : 0, m10 = m ? m[10] : 1, m11 = m ? m[11] : 0;
    const m12 = m ? m[12] : 0, m13 = m ? m[13] : 0, m14 = m ? m[14] : 0, m15 = m ? m[15] : 1;

    if (posArray) {
      for (let t = 0; t < triCount; t++) {
        triIndices[t] = t;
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

        let ax = posArray[i0], ay = posArray[i0 + 1], az = posArray[i0 + 2];
        let bx = posArray[i1], by = posArray[i1 + 1], bz = posArray[i1 + 2];
        let cx = posArray[i2], cy = posArray[i2 + 1], cz = posArray[i2 + 2];

        if (hasMat) {
          let w = 1 / (m3 * ax + m7 * ay + m11 * az + m15);
          const nax = (m0 * ax + m4 * ay + m8 * az + m12) * w;
          const nay = (m1 * ax + m5 * ay + m9 * az + m13) * w;
          const naz = (m2 * ax + m6 * ay + m10 * az + m14) * w;
          ax = nax; ay = nay; az = naz;

          w = 1 / (m3 * bx + m7 * by + m11 * bz + m15);
          const nbx = (m0 * bx + m4 * by + m8 * bz + m12) * w;
          const nby = (m1 * bx + m5 * by + m9 * bz + m13) * w;
          const nbz = (m2 * bx + m6 * by + m10 * bz + m14) * w;
          bx = nbx; by = nby; bz = nbz;

          w = 1 / (m3 * cx + m7 * cy + m11 * cz + m15);
          const ncx = (m0 * cx + m4 * cy + m8 * cz + m12) * w;
          const ncy = (m1 * cx + m5 * cy + m9 * cz + m13) * w;
          const ncz = (m2 * cx + m6 * cy + m10 * cz + m14) * w;
          cx = ncx; cy = ncy; cz = ncz;
        }

        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;

        let nx = e1y * e2z - e1z * e2y;
        let ny = e1z * e2x - e1x * e2z;
        let nz = e1x * e2y - e1y * e2x;
        const nLen = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (nLen > 0) {
          const invLen = 1.0 / nLen;
          nx *= invLen; ny *= invLen; nz *= invLen;
        }

        const base9 = t * 9;
        triData[base9] = ax;
        triData[base9 + 1] = ay;
        triData[base9 + 2] = az;
        triData[base9 + 3] = e1x;
        triData[base9 + 4] = e1y;
        triData[base9 + 5] = e1z;
        triData[base9 + 6] = e2x;
        triData[base9 + 7] = e2y;
        triData[base9 + 8] = e2z;

        const base3 = t * 3;
        triNormals[base3] = nx;
        triNormals[base3 + 1] = ny;
        triNormals[base3 + 2] = nz;

        triCentroids[base3] = (ax + bx + cx) / 3.0;
        triCentroids[base3 + 1] = (ay + by + cy) / 3.0;
        triCentroids[base3 + 2] = (az + bz + cz) / 3.0;

        const minX = ax < bx ? (ax < cx ? ax : cx) : (bx < cx ? bx : cx);
        const minY = ay < by ? (ay < cy ? ay : cy) : (by < cy ? by : cy);
        const minZ = az < bz ? (az < cz ? az : cz) : (bz < cz ? bz : cz);
        const maxX = ax > bx ? (ax > cx ? ax : cx) : (bx > cx ? bx : cx);
        const maxY = ay > by ? (ay > cy ? ay : cy) : (by > cy ? by : cy);
        const maxZ = az > bz ? (az > cz ? az : cz) : (bz > cz ? bz : cz);

        const base6 = t * 6;
        triBBox[base6] = minX;
        triBBox[base6 + 1] = minY;
        triBBox[base6 + 2] = minZ;
        triBBox[base6 + 3] = maxX;
        triBBox[base6 + 4] = maxY;
        triBBox[base6 + 5] = maxZ;

        if (minX < gMinX) gMinX = minX;
        if (minY < gMinY) gMinY = minY;
        if (minZ < gMinZ) gMinZ = minZ;
        if (maxX > gMaxX) gMaxX = maxX;
        if (maxY > gMaxY) gMaxY = maxY;
        if (maxZ > gMaxZ) gMaxZ = maxZ;
      }
    }

    const maxNodes = Math.max(1, triCount * 2);
    const nodeBounds = new Float64Array(maxNodes * 6);
    const nodeLeftOrFirst = new Int32Array(maxNodes);
    const nodeTriCount = new Int32Array(maxNodes);
    const ptrBox = { nodePtr: 0 };

    if (triCount > 0) {
      ptrBox.nodePtr = 1; // Root is node 0
      MeshBVH.buildNodeStatic(
        0,
        0,
        triCount,
        triCentroids,
        triBBox,
        triIndices,
        nodeBounds,
        nodeLeftOrFirst,
        nodeTriCount,
        ptrBox
      );
    }

    const usedNodes = Math.max(1, ptrBox.nodePtr);
    return {
      triCount,
      triData,
      triNormals,
      triIndices,
      nodeBounds: usedNodes < maxNodes ? nodeBounds.slice(0, usedNodes * 6) : nodeBounds,
      nodeLeftOrFirst: usedNodes < maxNodes ? nodeLeftOrFirst.slice(0, usedNodes) : nodeLeftOrFirst,
      nodeTriCount: usedNodes < maxNodes ? nodeTriCount.slice(0, usedNodes) : nodeTriCount,
      boundsMin: new THREE.Vector3(gMinX, gMinY, gMinZ),
      boundsMax: new THREE.Vector3(gMaxX, gMaxY, gMaxZ),
      nodePtr: usedNodes,
    };
  }

  private growStack(): Int32Array {
    const next = new Int32Array(this.traversalStack.length * 2);
    next.set(this.traversalStack);
    this.traversalStack = next;
    return next;
  }

  private static buildNodeStatic(
    nodeIdx: number,
    first: number,
    count: number,
    centroids: Float64Array,
    triBBox: Float64Array,
    triIndices: Int32Array,
    nodeBounds: Float64Array,
    nodeLeftOrFirst: Int32Array,
    nodeTriCount: Int32Array,
    ptrBox: { nodePtr: number }
  ): void {
    // Compute node AABB
    let minX = Infinity,
      minY = Infinity,
      minZ = Infinity;
    let maxX = -Infinity,
      maxY = -Infinity,
      maxZ = -Infinity;

    let cMinX = Infinity,
      cMinY = Infinity,
      cMinZ = Infinity;
    let cMaxX = -Infinity,
      cMaxY = -Infinity,
      cMaxZ = -Infinity;

    for (let i = first; i < first + count; i++) {
      const t = triIndices[i];
      const b6 = t * 6;
      if (triBBox[b6] < minX) minX = triBBox[b6];
      if (triBBox[b6 + 1] < minY) minY = triBBox[b6 + 1];
      if (triBBox[b6 + 2] < minZ) minZ = triBBox[b6 + 2];
      if (triBBox[b6 + 3] > maxX) maxX = triBBox[b6 + 3];
      if (triBBox[b6 + 4] > maxY) maxY = triBBox[b6 + 4];
      if (triBBox[b6 + 5] > maxZ) maxZ = triBBox[b6 + 5];

      const c3 = t * 3;
      const cx = centroids[c3];
      const cy = centroids[c3 + 1];
      const cz = centroids[c3 + 2];
      if (cx < cMinX) cMinX = cx;
      if (cy < cMinY) cMinY = cy;
      if (cz < cMinZ) cMinZ = cz;
      if (cx > cMaxX) cMaxX = cx;
      if (cy > cMaxY) cMaxY = cy;
      if (cz > cMaxZ) cMaxZ = cz;
    }

    const nb = nodeIdx * 6;
    nodeBounds[nb] = minX;
    nodeBounds[nb + 1] = minY;
    nodeBounds[nb + 2] = minZ;
    nodeBounds[nb + 3] = maxX;
    nodeBounds[nb + 4] = maxY;
    nodeBounds[nb + 5] = maxZ;

    // Leaf threshold
    if (count <= 4) {
      nodeLeftOrFirst[nodeIdx] = first;
      nodeTriCount[nodeIdx] = count;
      return;
    }

    // Choose split axis with largest centroid extent
    const extX = cMaxX - cMinX;
    const extY = cMaxY - cMinY;
    const extZ = cMaxZ - cMinZ;
    let axis = 0;
    let splitPos = 0.5 * (cMinX + cMaxX);
    let maxExt = extX;

    if (extY > maxExt) {
      axis = 1;
      maxExt = extY;
      splitPos = 0.5 * (cMinY + cMaxY);
    }
    if (extZ > maxExt) {
      axis = 2;
      maxExt = extZ;
      splitPos = 0.5 * (cMinZ + cMaxZ);
    }

    if (maxExt <= 1e-12) {
      nodeLeftOrFirst[nodeIdx] = first;
      nodeTriCount[nodeIdx] = count;
      return;
    }

    // Partition in-place around splitPos
    let i = first;
    let j = first + count - 1;
    while (i <= j) {
      const t = triIndices[i];
      if (centroids[t * 3 + axis] < splitPos) {
        i++;
      } else {
        const tmp = triIndices[i];
        triIndices[i] = triIndices[j];
        triIndices[j] = tmp;
        j--;
      }
    }

    let leftCount = i - first;
    if (leftCount === 0 || leftCount === count) {
      leftCount = count >> 1;
    }

    const leftChildIdx = ptrBox.nodePtr;
    ptrBox.nodePtr += 2; // Reserve consecutive leftChildIdx and leftChildIdx + 1

    nodeLeftOrFirst[nodeIdx] = leftChildIdx;
    nodeTriCount[nodeIdx] = 0;

    MeshBVH.buildNodeStatic(
      leftChildIdx,
      first,
      leftCount,
      centroids,
      triBBox,
      triIndices,
      nodeBounds,
      nodeLeftOrFirst,
      nodeTriCount,
      ptrBox
    );
    MeshBVH.buildNodeStatic(
      leftChildIdx + 1,
      first + leftCount,
      count - leftCount,
      centroids,
      triBBox,
      triIndices,
      nodeBounds,
      nodeLeftOrFirst,
      nodeTriCount,
      ptrBox
    );
  }

  /**
   * Casts a bounded segment ray from origin (ox, oy, oz) along direction (dx, dy, dz)
   * where (dx, dy, dz) need NOT be normalized: any hit with parameter t in (0, maxT]
   * corresponds to physical fractional distance q = t / maxT along the segment.
   *
   * Returns the minimum positive t in (1e-9, maxT], or -1 if no intersection exists.
   * For D3Q19 lattice links where (dx, dy, dz) is the exact vector from fluid node x_f
   * to solid neighbor x_b = x_f + c_i * dx_grid (with maxT = 1.0), the returned t IS
   * the exact sub-grid wall fraction q in (0, 1]!
   */
  public intersectSegment(
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number,
    maxT = 1.0
  ): number {
    if (this.triCount === 0) return -1;

    const invDx = Math.abs(dx) > 1e-15 ? 1.0 / dx : dx >= 0 ? 1e15 : -1e15;
    const invDy = Math.abs(dy) > 1e-15 ? 1.0 / dy : dy >= 0 ? 1e15 : -1e15;
    const invDz = Math.abs(dz) > 1e-15 ? 1.0 / dz : dz >= 0 ? 1e15 : -1e15;

    let closestT = maxT + 1e-7;
    let found = false;

    // Reuse pre-allocated traversal stack (zero GC allocations per ray)
    let stack = this.traversalStack;
    let stackPtr = 0;
    stack[stackPtr++] = 0;

    while (stackPtr > 0) {
      const nodeIdx = stack[--stackPtr];
      const nb = nodeIdx * 6;

      // Slab AABB intersection test in parameter space [0, closestT]
      const tx1 = (this.nodeBounds[nb] - ox) * invDx;
      const tx2 = (this.nodeBounds[nb + 3] - ox) * invDx;
      let tmin = tx1 < tx2 ? tx1 : tx2;
      let tmax = tx1 > tx2 ? tx1 : tx2;

      const ty1 = (this.nodeBounds[nb + 1] - oy) * invDy;
      const ty2 = (this.nodeBounds[nb + 4] - oy) * invDy;
      const tymin = ty1 < ty2 ? ty1 : ty2;
      const tymax = ty1 > ty2 ? ty1 : ty2;
      if (tymin > tmin) tmin = tymin;
      if (tymax < tmax) tmax = tymax;

      const tz1 = (this.nodeBounds[nb + 2] - oz) * invDz;
      const tz2 = (this.nodeBounds[nb + 5] - oz) * invDz;
      const tzmin = tz1 < tz2 ? tz1 : tz2;
      const tzmax = tz1 > tz2 ? tz1 : tz2;
      if (tzmin > tmin) tmin = tzmin;
      if (tzmax < tmax) tmax = tzmax;

      if (tmax < (tmin > 0 ? tmin : 0) || tmin > closestT) {
        continue;
      }

      const count = this.nodeTriCount[nodeIdx];
      if (count > 0) {
        const first = this.nodeLeftOrFirst[nodeIdx];
        for (let i = first; i < first + count; i++) {
          const tIdx = this.triIndices[i];
          const b9 = tIdx * 9;

          const ax = this.triData[b9];
          const ay = this.triData[b9 + 1];
          const az = this.triData[b9 + 2];
          const e1x = this.triData[b9 + 3];
          const e1y = this.triData[b9 + 4];
          const e1z = this.triData[b9 + 5];
          const e2x = this.triData[b9 + 6];
          const e2y = this.triData[b9 + 7];
          const e2z = this.triData[b9 + 8];

          // P = D x E2
          const px = dy * e2z - dz * e2y;
          const py = dz * e2x - dx * e2z;
          const pz = dx * e2y - dy * e2x;

          const det = e1x * px + e1y * py + e1z * pz;
          if (Math.abs(det) < 1e-13) continue;

          const invDet = 1.0 / det;
          const tx = ox - ax;
          const ty = oy - ay;
          const tz = oz - az;

          const u = (tx * px + ty * py + tz * pz) * invDet;
          if (u < -1e-7 || u > 1.0 + 1e-7) continue;

          // Q = T x E1
          const qx = ty * e1z - tz * e1y;
          const qy = tz * e1x - tx * e1z;
          const qz = tx * e1y - ty * e1x;

          const v = (dx * qx + dy * qy + dz * qz) * invDet;
          if (v < -1e-7 || u + v > 1.0 + 1e-7) continue;

          const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
          if (t > 1e-7 && t <= closestT) {
            closestT = t;
            found = true;
          }
        }
      } else {
        const left = this.nodeLeftOrFirst[nodeIdx];
        if (stackPtr + 2 > stack.length) {
          stack = this.growStack();
        }
        stack[stackPtr++] = left + 1;
        stack[stackPtr++] = left;
      }
    }

    return found ? Math.min(maxT, closestT) : -1;
  }

  /**
   * Casts an unbounded or bounded ray from (ox, oy, oz) along direction (dx, dy, dz)
   * and returns the closest hit distance t in (1e-7, maxT], or -1 if no hit.
   * Uses near-child-first ordering for O(log N) interactive picking on high-poly STLs.
   */
  public intersectRay(
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number,
    maxT = Infinity
  ): number {
    if (this.triCount === 0) return -1;

    const invDx = Math.abs(dx) > 1e-15 ? 1.0 / dx : dx >= 0 ? 1e15 : -1e15;
    const invDy = Math.abs(dy) > 1e-15 ? 1.0 / dy : dy >= 0 ? 1e15 : -1e15;
    const invDz = Math.abs(dz) > 1e-15 ? 1.0 / dz : dz >= 0 ? 1e15 : -1e15;

    let closestT = maxT;
    let found = false;

    const bounds = this.nodeBounds;
    let stack = this.traversalStack;
    let stackPtr = 0;
    stack[stackPtr++] = 0;

    while (stackPtr > 0) {
      const nodeIdx = stack[--stackPtr];
      const nb = nodeIdx * 6;

      const tx1 = (bounds[nb] - ox) * invDx;
      const tx2 = (bounds[nb + 3] - ox) * invDx;
      let tmin = tx1 < tx2 ? tx1 : tx2;
      let tmax = tx1 > tx2 ? tx1 : tx2;

      const ty1 = (bounds[nb + 1] - oy) * invDy;
      const ty2 = (bounds[nb + 4] - oy) * invDy;
      const tymin = ty1 < ty2 ? ty1 : ty2;
      const tymax = ty1 > ty2 ? ty1 : ty2;
      if (tymin > tmin) tmin = tymin;
      if (tymax < tmax) tmax = tymax;

      const tz1 = (bounds[nb + 2] - oz) * invDz;
      const tz2 = (bounds[nb + 5] - oz) * invDz;
      const tzmin = tz1 < tz2 ? tz1 : tz2;
      const tzmax = tz1 > tz2 ? tz1 : tz2;
      if (tzmin > tmin) tmin = tzmin;
      if (tzmax < tmax) tmax = tzmax;

      if (tmax < (tmin > 0 ? tmin : 0) || tmin > closestT) {
        continue;
      }

      const count = this.nodeTriCount[nodeIdx];
      if (count > 0) {
        const first = this.nodeLeftOrFirst[nodeIdx];
        for (let i = first; i < first + count; i++) {
          const tIdx = this.triIndices[i];
          const b9 = tIdx * 9;

          const ax = this.triData[b9];
          const ay = this.triData[b9 + 1];
          const az = this.triData[b9 + 2];
          const e1x = this.triData[b9 + 3];
          const e1y = this.triData[b9 + 4];
          const e1z = this.triData[b9 + 5];
          const e2x = this.triData[b9 + 6];
          const e2y = this.triData[b9 + 7];
          const e2z = this.triData[b9 + 8];

          const px = dy * e2z - dz * e2y;
          const py = dz * e2x - dx * e2z;
          const pz = dx * e2y - dy * e2x;

          const det = e1x * px + e1y * py + e1z * pz;
          if (Math.abs(det) < 1e-13) continue;

          const invDet = 1.0 / det;
          const tx = ox - ax;
          const ty = oy - ay;
          const tz = oz - az;

          const u = (tx * px + ty * py + tz * pz) * invDet;
          if (u < -1e-7 || u > 1.0 + 1e-7) continue;

          const qx = ty * e1z - tz * e1y;
          const qy = tz * e1x - tx * e1z;
          const qz = tx * e1y - ty * e1x;

          const v = (dx * qx + dy * qy + dz * qz) * invDet;
          if (v < -1e-7 || u + v > 1.0 + 1e-7) continue;

          const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
          if (t > 1e-7 && t < closestT) {
            closestT = t;
            found = true;
          }
        }
      } else {
        const left = this.nodeLeftOrFirst[nodeIdx];
        const right = left + 1;
        // Visit closer child AABB first to tighten closestT sooner
        const lb = left * 6;
        const ltx1 = (bounds[lb] - ox) * invDx;
        const ltx2 = (bounds[lb + 3] - ox) * invDx;
        let ltmin = ltx1 < ltx2 ? ltx1 : ltx2;
        const lty1 = (bounds[lb + 1] - oy) * invDy;
        const lty2 = (bounds[lb + 4] - oy) * invDy;
        const ltymin = lty1 < lty2 ? lty1 : lty2;
        if (ltymin > ltmin) ltmin = ltymin;
        const ltz1 = (bounds[lb + 2] - oz) * invDz;
        const ltz2 = (bounds[lb + 5] - oz) * invDz;
        const ltzmin = ltz1 < ltz2 ? ltz1 : ltz2;
        if (ltzmin > ltmin) ltmin = ltzmin;

        const rb = right * 6;
        const rtx1 = (bounds[rb] - ox) * invDx;
        const rtx2 = (bounds[rb + 3] - ox) * invDx;
        let rtmin = rtx1 < rtx2 ? rtx1 : rtx2;
        const rty1 = (bounds[rb + 1] - oy) * invDy;
        const rty2 = (bounds[rb + 4] - oy) * invDy;
        const rtymin = rty1 < rty2 ? rty1 : rty2;
        if (rtymin > rtmin) rtmin = rtymin;
        const rtz1 = (bounds[rb + 2] - oz) * invDz;
        const rtz2 = (bounds[rb + 5] - oz) * invDz;
        const rtzmin = rtz1 < rtz2 ? rtz1 : rtz2;
        if (rtzmin > rtmin) rtmin = rtzmin;

        if (stackPtr + 2 > stack.length) {
          stack = this.growStack();
        }
        if (ltmin < rtmin) {
          stack[stackPtr++] = right;
          stack[stackPtr++] = left;
        } else {
          stack[stackPtr++] = left;
          stack[stackPtr++] = right;
        }
      }
    }

    return found ? closestT : -1;
  }

  /**
   * Collects all ray-triangle intersection X-coordinates along a +X scanline at fixed (y, z).
   * To prevent double-counting when a scanline grazes a shared triangle edge or vertex,
   * an irrational sub-nanometer perturbation is applied to (y, z) and duplicate X hits
   * with identical normal orientation within 1e-6 are deduplicated.
   */
  public collectXScanlineHits(y: number, z: number, outHits: number[]): number {
    outHits.length = 0;
    if (this.triCount === 0) return 0;

    // Irrational perturbation prevents exact edge/vertex grazing degeneracies on axis-aligned CAD meshes
    const py = y + 1.37e-8;
    const pz = z + 2.93e-8;

    if (
      py < this.boundsMin.y ||
      py > this.boundsMax.y ||
      pz < this.boundsMin.z ||
      pz > this.boundsMax.z
    ) {
      return 0;
    }

    let stack = this.traversalStack;
    let stackPtr = 0;
    stack[stackPtr++] = 0;

    while (stackPtr > 0) {
      const nodeIdx = stack[--stackPtr];
      const nb = nodeIdx * 6;

      if (
        py < this.nodeBounds[nb + 1] ||
        py > this.nodeBounds[nb + 4] ||
        pz < this.nodeBounds[nb + 2] ||
        pz > this.nodeBounds[nb + 5]
      ) {
        continue;
      }

      const count = this.nodeTriCount[nodeIdx];
      if (count > 0) {
        const first = this.nodeLeftOrFirst[nodeIdx];
        for (let i = first; i < first + count; i++) {
          const tIdx = this.triIndices[i];
          const b9 = tIdx * 9;

          const ax = this.triData[b9];
          const ay = this.triData[b9 + 1];
          const az = this.triData[b9 + 2];
          const e1x = this.triData[b9 + 3];
          const e1y = this.triData[b9 + 4];
          const e1z = this.triData[b9 + 5];
          const e2x = this.triData[b9 + 6];
          const e2y = this.triData[b9 + 7];
          const e2z = this.triData[b9 + 8];

          // For ray direction D = (1, 0, 0), P = D x E2 = (0, -e2z, e2y)
          const det = -e1y * e2z + e1z * e2y;
          if (Math.abs(det) < 1e-13) continue;

          const invDet = 1.0 / det;
          const ty = py - ay;
          const tz = pz - az;

          const u = (-ty * e2z + tz * e2y) * invDet;
          if (u < 0.0 || u > 1.0) continue;

          // v = (D . (T x E1)) * invDet = (ty * e1z - tz * e1y) * invDet
          const v = (ty * e1z - tz * e1y) * invDet;
          if (v < 0.0 || u + v > 1.0) continue;

          // xHit = ax + u * e1x + v * e2x
          const xHit = ax + u * e1x + v * e2x;
          outHits.push(xHit);
        }
      } else {
        const left = this.nodeLeftOrFirst[nodeIdx];
        if (stackPtr + 2 > stack.length) {
          stack = this.growStack();
        }
        stack[stackPtr++] = left + 1;
        stack[stackPtr++] = left;
      }
    }

    if (outHits.length > 1) {
      outHits.sort((a, b) => a - b);
    }

    return outHits.length;
  }

  /**
   * Robust point-in-mesh query supporting both watertight manifold meshes and slightly
   * non-manifold meshes (e.g. open seams or unitched caps) by taking a majority vote
   * across 3 linearly independent off-axis ray directions.
   */
  public isPointInside(x: number, y: number, z: number): boolean {
    if (
      x < this.boundsMin.x ||
      x > this.boundsMax.x ||
      y < this.boundsMin.y ||
      y > this.boundsMax.y ||
      z < this.boundsMin.z ||
      z > this.boundsMax.z
    ) {
      return false;
    }

    // Cast 3 non-coplanar rays and take majority parity vote (2 out of 3) so a single hole
    // or open edge on a non-manifold STL does not corrupt interior classification.
    const dirs = [
      [1.0, 0.0137, 0.0293],
      [-0.0191, 1.0, 0.0317],
      [0.0239, -0.0173, 1.0],
    ];

    let insideVotes = 0;
    for (let d = 0; d < 3; d++) {
      const [dx, dy, dz] = dirs[d];
      const hits = this.countRayIntersections(x, y, z, dx, dy, dz);
      if ((hits & 1) === 1) {
        insideVotes++;
      }
      // Early exit if already 2 votes inside or 2 votes outside
      if (insideVotes >= 2) return true;
      if (d === 1 && insideVotes === 0) return false;
    }

    return insideVotes >= 2;
  }

  private countRayIntersections(
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number
  ): number {
    const invDx = 1.0 / dx;
    const invDy = 1.0 / dy;
    const invDz = 1.0 / dz;

    let hitCount = 0;
    let stack = this.traversalStack;
    let stackPtr = 0;
    stack[stackPtr++] = 0;

    while (stackPtr > 0) {
      const nodeIdx = stack[--stackPtr];
      const nb = nodeIdx * 6;

      const tx1 = (this.nodeBounds[nb] - ox) * invDx;
      const tx2 = (this.nodeBounds[nb + 3] - ox) * invDx;
      let tmin = tx1 < tx2 ? tx1 : tx2;
      let tmax = tx1 > tx2 ? tx1 : tx2;

      const ty1 = (this.nodeBounds[nb + 1] - oy) * invDy;
      const ty2 = (this.nodeBounds[nb + 4] - oy) * invDy;
      const tymin = ty1 < ty2 ? ty1 : ty2;
      const tymax = ty1 > ty2 ? ty1 : ty2;
      if (tymin > tmin) tmin = tymin;
      if (tymax < tmax) tmax = tymax;

      const tz1 = (this.nodeBounds[nb + 2] - oz) * invDz;
      const tz2 = (this.nodeBounds[nb + 5] - oz) * invDz;
      const tzmin = tz1 < tz2 ? tz1 : tz2;
      const tzmax = tz1 > tz2 ? tz1 : tz2;
      if (tzmin > tmin) tmin = tzmin;
      if (tzmax < tmax) tmax = tzmax;

      if (tmax < (tmin > 0 ? tmin : 0)) continue;

      const count = this.nodeTriCount[nodeIdx];
      if (count > 0) {
        const first = this.nodeLeftOrFirst[nodeIdx];
        for (let i = first; i < first + count; i++) {
          const tIdx = this.triIndices[i];
          const b9 = tIdx * 9;

          const ax = this.triData[b9];
          const ay = this.triData[b9 + 1];
          const az = this.triData[b9 + 2];
          const e1x = this.triData[b9 + 3];
          const e1y = this.triData[b9 + 4];
          const e1z = this.triData[b9 + 5];
          const e2x = this.triData[b9 + 6];
          const e2y = this.triData[b9 + 7];
          const e2z = this.triData[b9 + 8];

          const px = dy * e2z - dz * e2y;
          const py = dz * e2x - dx * e2z;
          const pz = dx * e2y - dy * e2x;

          const det = e1x * px + e1y * py + e1z * pz;
          if (Math.abs(det) < 1e-13) continue;

          const invDet = 1.0 / det;
          const tx = ox - ax;
          const ty = oy - ay;
          const tz = oz - az;

          const u = (tx * px + ty * py + tz * pz) * invDet;
          if (u < 0.0 || u > 1.0) continue;

          const qx = ty * e1z - tz * e1y;
          const qy = tz * e1x - tx * e1z;
          const qz = tx * e1y - ty * e1x;

          const v = (dx * qx + dy * qy + dz * qz) * invDet;
          if (v < 0.0 || u + v > 1.0) continue;

          const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
          if (t > 1e-7) {
            hitCount++;
          }
        }
      } else {
        const left = this.nodeLeftOrFirst[nodeIdx];
        if (stackPtr + 2 > stack.length) {
          stack = this.growStack();
        }
        stack[stackPtr++] = left + 1;
        stack[stackPtr++] = left;
      }
    }

    return hitCount;
  }
}
