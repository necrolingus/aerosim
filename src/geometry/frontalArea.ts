import * as THREE from 'three';

export interface FrontalAreaMaskResult {
  area: number;
  mask: Uint16Array;
  gridResolution: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
}

/**
 * Computes both the exact projected frontal silhouette area (A_ref) AND the 2D supersampled
 * coverage mask directly from raw vertex/index arrays (usable both on main thread and in Web Workers).
 */
export function computeProjectedFrontalAreaFromRaw(
  posArray: ArrayLike<number>,
  indexArray: ArrayLike<number> | null,
  vertexCount: number,
  triangleCount: number,
  matrixElements?: ArrayLike<number>,
  gridResolution = 512
): FrontalAreaMaskResult {
  const emptyResult: FrontalAreaMaskResult = {
    area: 0,
    mask: new Uint16Array(0),
    gridResolution,
    minY: 0,
    maxY: 0,
    minZ: 0,
    maxZ: 0,
  };

  if (vertexCount < 3 || triangleCount === 0) {
    return emptyResult;
  }

  // Extract transformed Y and Z coordinates for each vertex (since wind is along +X,
  // the frontal silhouette plane is the Y-Z plane).
  const projY = new Float64Array(vertexCount);
  const projZ = new Float64Array(vertexCount);

  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  if (matrixElements) {
    const m1 = matrixElements[1], m5 = matrixElements[5], m9 = matrixElements[9], m13 = matrixElements[13];
    const m2 = matrixElements[2], m6 = matrixElements[6], m10 = matrixElements[10], m14 = matrixElements[14];
    const m3 = matrixElements[3], m7 = matrixElements[7], m11 = matrixElements[11], m15 = matrixElements[15];
    const isAffine = m3 === 0 && m7 === 0 && m11 === 0 && m15 === 1;

    if (isAffine) {
      for (let i = 0; i < vertexCount; i++) {
        const i3 = i * 3;
        const x = posArray[i3];
        const y0 = posArray[i3 + 1];
        const z0 = posArray[i3 + 2];
        const y = m1 * x + m5 * y0 + m9 * z0 + m13;
        const z = m2 * x + m6 * y0 + m10 * z0 + m14;
        projY[i] = y;
        projZ[i] = z;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
      }
    } else {
      for (let i = 0; i < vertexCount; i++) {
        const i3 = i * 3;
        const x = posArray[i3];
        const y0 = posArray[i3 + 1];
        const z0 = posArray[i3 + 2];
        const w = 1 / (m3 * x + m7 * y0 + m11 * z0 + m15);
        const y = (m1 * x + m5 * y0 + m9 * z0 + m13) * w;
        const z = (m2 * x + m6 * y0 + m10 * z0 + m14) * w;
        projY[i] = y;
        projZ[i] = z;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
      }
    }
  } else {
    for (let i = 0; i < vertexCount; i++) {
      const i3 = i * 3;
      const y = posArray[i3 + 1];
      const z = posArray[i3 + 2];
      projY[i] = y;
      projZ[i] = z;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
  }

  const spanY = maxY - minY;
  const spanZ = maxZ - minZ;

  if (spanY <= 1e-9 || spanZ <= 1e-9) {
    return emptyResult;
  }

  // Use a high-resolution binary coverage grid (gridResolution x gridResolution, each cell holding
  // a 16-bit 4x4 subpixel mask stored in a Uint16Array).
  const ny = gridResolution;
  const nz = gridResolution;
  const subpixelMaskGrid = new Uint16Array(ny * nz);

  const invCellY = ny / spanY;
  const invCellZ = nz / spanZ;

  for (let t = 0; t < triangleCount; t++) {
    let i0: number, i1: number, i2: number;
    if (indexArray) {
      const t3 = t * 3;
      i0 = indexArray[t3];
      i1 = indexArray[t3 + 1];
      i2 = indexArray[t3 + 2];
    } else {
      const t3 = t * 3;
      i0 = t3;
      i1 = t3 + 1;
      i2 = t3 + 2;
    }

    // Map triangle vertices to grid coordinates [0, nz] x [0, ny]
    const z0 = (projZ[i0] - minZ) * invCellZ;
    const y0 = (projY[i0] - minY) * invCellY;
    const z1 = (projZ[i1] - minZ) * invCellZ;
    const y1 = (projY[i1] - minY) * invCellY;
    const z2 = (projZ[i2] - minZ) * invCellZ;
    const y2 = (projY[i2] - minY) * invCellY;

    // 2D signed area * 2 (cross product in Z-Y plane)
    const area2 = (z1 - z0) * (y2 - y0) - (y1 - y0) * (z2 - z0);
    if (Math.abs(area2) < 1e-11) {
      continue; // Degenerate or edge-on triangle in projection
    }

    // Ensure counter-clockwise winding in (z, y) for half-space edge test
    let az = z0, ay = y0, bz = z1, by = y1, cz = z2, cy = y2;
    if (area2 < 0) {
      bz = z2;
      by = y2;
      cz = z1;
      cy = y1;
    }

    const triMinZ = Math.max(0, Math.floor(az < bz ? (az < cz ? az : cz) : (bz < cz ? bz : cz)));
    const triMaxZ = Math.min(nz - 1, Math.floor(az > bz ? (az > cz ? az : cz) : (bz > cz ? bz : cz)));
    const triMinY = Math.max(0, Math.floor(ay < by ? (ay < cy ? ay : cy) : (by < cy ? by : cy)));
    const triMaxY = Math.min(ny - 1, Math.floor(ay > by ? (ay > cy ? ay : cy) : (by > cy ? by : cy)));

    // Standard CCW edge equations: E(z, y) = dz * (y - yA) - dy * (z - zA) >= -1e-9
    const dz01 = bz - az, dy01 = by - ay;
    const dz12 = cz - bz, dy12 = cy - by;
    const dz20 = az - cz, dy20 = ay - cy;

    // Exact linear bounds of E(iz + sz, iy + sy) over [0, 1] x [0, 1] for fast full-cell accept/reject
    const minOff0 = (dz01 < 0 ? dz01 : 0) + (dy01 > 0 ? -dy01 : 0);
    const maxOff0 = (dz01 > 0 ? dz01 : 0) + (dy01 < 0 ? -dy01 : 0);
    const minOff1 = (dz12 < 0 ? dz12 : 0) + (dy12 > 0 ? -dy12 : 0);
    const maxOff1 = (dz12 > 0 ? dz12 : 0) + (dy12 < 0 ? -dy12 : 0);
    const minOff2 = (dz20 < 0 ? dz20 : 0) + (dy20 > 0 ? -dy20 : 0);
    const maxOff2 = (dz20 > 0 ? dz20 : 0) + (dy20 < 0 ? -dy20 : 0);

    for (let iy = triMinY; iy <= triMaxY; iy++) {
      const rowOffset = iy * nz;
      const e0RowBase = dz01 * (iy - ay);
      const e1RowBase = dz12 * (iy - by);
      const e2RowBase = dz20 * (iy - cy);

      for (let iz = triMinZ; iz <= triMaxZ; iz++) {
        const cellIdx = rowOffset + iz;
        let mask = subpixelMaskGrid[cellIdx];
        if (mask === 0xffff) continue; // All 16 subpixels already covered!

        const e0Corner = e0RowBase - dy01 * (iz - az);
        if (e0Corner + maxOff0 < -1e-9) continue;
        const e1Corner = e1RowBase - dy12 * (iz - bz);
        if (e1Corner + maxOff1 < -1e-9) continue;
        const e2Corner = e2RowBase - dy20 * (iz - cz);
        if (e2Corner + maxOff2 < -1e-9) continue;

        // Convexity guarantee: if all 4 cell corners are inside the triangle, all 16 subpixels are inside
        if (
          e0Corner + minOff0 >= -1e-9 &&
          e1Corner + minOff1 >= -1e-9 &&
          e2Corner + minOff2 >= -1e-9
        ) {
          subpixelMaskGrid[cellIdx] = 0xffff;
          continue;
        }

        // Exact 4x4 subpixel test for partial edge cells (offsets: 0.125, 0.375, 0.625, 0.875)
        let bit = 1;
        for (let sy = 0; sy < 4; sy++) {
          const subY = 0.125 + sy * 0.25;
          const e0y = e0RowBase + dz01 * subY;
          const e1y = e1RowBase + dz12 * subY;
          const e2y = e2RowBase + dz20 * subY;

          for (let sz = 0; sz < 4; sz++) {
            if ((mask & bit) === 0) {
              const pz = iz + (0.125 + sz * 0.25);
              if (e0y - dy01 * (pz - az) >= -1e-9) {
                if (e1y - dy12 * (pz - bz) >= -1e-9) {
                  if (e2y - dy20 * (pz - cz) >= -1e-9) {
                    mask |= bit;
                  }
                }
              }
            }
            bit <<= 1;
          }
        }
        subpixelMaskGrid[cellIdx] = mask & 0xffff;
      }
    }
  }

  // Count total covered subpixels using a fast 16-bit popcount
  let totalCoveredSubpixels = 0;
  for (let i = 0; i < subpixelMaskGrid.length; i++) {
    let v = subpixelMaskGrid[i];
    if (v === 0) continue;
    if (v === 0xffff) {
      totalCoveredSubpixels += 16;
      continue;
    }
    v = v - ((v >> 1) & 0x5555);
    v = (v & 0x3333) + ((v >> 2) & 0x3333);
    v = (v + (v >> 4)) & 0x0f0f;
    totalCoveredSubpixels += (v + (v >> 8)) & 0x1f;
  }

  const totalSubpixels = ny * nz * 16;
  const boundingBoxArea = spanY * spanZ;
  const area = (totalCoveredSubpixels / totalSubpixels) * boundingBoxArea;

  return {
    area,
    mask: subpixelMaskGrid,
    gridResolution,
    minY,
    maxY,
    minZ,
    maxZ,
  };
}

/**
 * Computes both the projected frontal area and its 2D coverage mask for a THREE.BufferGeometry.
 */
export function computeProjectedFrontalAreaWithMask(
  geometry: THREE.BufferGeometry,
  worldMatrix?: THREE.Matrix4,
  gridResolution = 512
): FrontalAreaMaskResult {
  const posAttr = geometry.getAttribute('position');
  if (!posAttr || posAttr.count < 3) {
    return {
      area: 0,
      mask: new Uint16Array(0),
      gridResolution,
      minY: 0,
      maxY: 0,
      minZ: 0,
      maxZ: 0,
    };
  }
  const indexAttr = geometry.getIndex();
  const posArray = posAttr.array as ArrayLike<number>;
  const indexArray = indexAttr ? (indexAttr.array as ArrayLike<number>) : null;
  const triangleCount = indexArray ? Math.floor(indexArray.length / 3) : Math.floor(posAttr.count / 3);
  return computeProjectedFrontalAreaFromRaw(
    posArray,
    indexArray,
    posAttr.count,
    triangleCount,
    worldMatrix ? worldMatrix.elements : undefined,
    gridResolution
  );
}

/**
 * Computes the exact projected frontal silhouette area (A_ref) of a triangle mesh
 * normal to the wind direction (+X axis, i.e., projected onto the Y-Z plane).
 */
export function computeProjectedFrontalArea(
  geometry: THREE.BufferGeometry,
  worldMatrix?: THREE.Matrix4,
  gridResolution = 512
): number {
  return computeProjectedFrontalAreaWithMask(geometry, worldMatrix, gridResolution).area;
}
