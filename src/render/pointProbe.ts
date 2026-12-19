import * as THREE from 'three';
import type { FluidPreset, TunnelDimensions } from '../core/types';
import type { VoxelGridResult } from '../geometry/voxelizer';
import type { MeshBVH } from '../geometry/bvh';
import { sampleVelocityTrilinear } from './streamlines';
import { LBM_CONSTANTS } from '../solver/lbmConstants';

export interface ProbeReadout {
  worldPos: { x: number; y: number; z: number };
  latticeCell: { ix: number; iy: number; iz: number };
  speedMps: number;
  speedMph: number;
  velocityMps: { ux: number; uy: number; uz: number };
  gaugePressurePa: number;
  pressureCoeffCp: number;
  densityRho: number;
  dynamicPressurePa: number;
  isInsideSolid: boolean;
}

/**
 * Computes exact physical aerodynamic flow properties at any point from local macroscopic variables.
 */
export function computeProbePhysics(params: {
  localRho: number;
  localUx: number;
  localUy: number;
  localUz: number;
  windSpeedMps: number;
  uInletLattice: number;
  fluid: FluidPreset;
  isSolid?: boolean;
  worldPos: { x: number; y: number; z: number };
  latticeCell: { ix: number; iy: number; iz: number };
}): ProbeReadout {
  const {
    localRho,
    localUx,
    localUy,
    localUz,
    windSpeedMps,
    uInletLattice,
    fluid,
    isSolid = false,
    worldPos,
    latticeCell,
  } = params;

  // LBM pressure: p = cs^2 * rho, where cs^2 = 1/3
  // Cp = (cs^2 * (rho - 1.0)) / (0.5 * uInletLattice^2)
  const qDynamic = 0.5 * fluid.density * windSpeedMps * windSpeedMps;
  const qLat = 0.5 * 1.0 * uInletLattice * uInletLattice;
  const pressureCoeffCp = (LBM_CONSTANTS.CS_SQ * (localRho - 1.0)) / Math.max(1e-6, qLat);

  // Gauge pressure: Delta p = Cp * q_inf
  const gaugePressurePa = pressureCoeffCp * qDynamic;

  if (isSolid) {
    return {
      worldPos,
      latticeCell,
      speedMps: 0,
      speedMph: 0,
      velocityMps: { ux: 0, uy: 0, uz: 0 },
      gaugePressurePa,
      pressureCoeffCp,
      densityRho: localRho,
      dynamicPressurePa: qDynamic,
      isInsideSolid: true,
    };
  }

  // Velocity scaling factor: U_phys / U_lat
  const velScale = windSpeedMps / Math.max(1e-4, uInletLattice);
  const uxPhys = localUx * velScale;
  const uyPhys = localUy * velScale;
  const uzPhys = localUz * velScale;
  const speedMps = Math.sqrt(uxPhys * uxPhys + uyPhys * uyPhys + uzPhys * uzPhys);
  const speedMph = speedMps * LBM_CONSTANTS.SPEED_MPS_TO_MPH;

  return {
    worldPos,
    latticeCell,
    speedMps,
    speedMph,
    velocityMps: { ux: uxPhys, uy: uyPhys, uz: uzPhys },
    gaugePressurePa,
    pressureCoeffCp,
    densityRho: localRho,
    dynamicPressurePa: qDynamic,
    isInsideSolid: false,
  };
}

/**
 * Interactive 3D Point Probe Tool.
 * Casts rays from mouse pointer into the 3D scene (model, slice plane, or volume),
 * interpolates local flow quantities, and displays an interactive 3D reticle and floating CFD telemetry tooltip.
 */
export class PointProbeTool {
  private container: HTMLElement;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;

  private enabled = false;
  private reticleMesh: THREE.Group;
  private tooltipEl: HTMLElement;

  private raycaster = new THREE.Raycaster();
  private mouse = new THREE.Vector2();

  private activeMesh: THREE.Mesh | null = null;
  private activeBVH: MeshBVH | null = null;
  private sliceMesh: THREE.Mesh | null = null;
  private tunnel: TunnelDimensions = { length: 6, width: 2.8, height: 2.4 };

  private currentVoxel: VoxelGridResult | null = null;
  private currentField: {
    ux: Float32Array;
    uy: Float32Array;
    uz: Float32Array;
    rho: Float32Array;
  } | null = null;
  private uInletLattice = 0.085;
  private windSpeedMps = 25.0;
  private fluid: FluidPreset = {
    id: 'air_20c',
    name: 'Air (20°C, 1 atm)',
    density: 1.204,
    kinematicViscosity: 1.516e-5,
    speedOfSound: 343.2,
  };

  private lastReadout: ProbeReadout | null = null;

  constructor(container: HTMLElement, scene: THREE.Scene, camera: THREE.PerspectiveCamera) {
    this.container = container;
    this.scene = scene;
    this.camera = camera;

    // 1. Build 3D Reticle in Scene
    this.reticleMesh = new THREE.Group();
    this.reticleMesh.visible = false;
    this.scene.add(this.reticleMesh);
    this.buildReticle();

    // 2. Build DOM Floating Tooltip
    this.tooltipEl = document.createElement('div');
    this.tooltipEl.className = 'point-probe-tooltip';
    this.tooltipEl.style.display = 'none';
    this.container.appendChild(this.tooltipEl);

    // 3. Event Listeners
    this.container.addEventListener('pointermove', this.onPointerMove);
  }

  private buildReticle(): void {
    // Glowing central bead
    const beadGeom = new THREE.SphereGeometry(0.024, 12, 12);
    const beadMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const bead = new THREE.Mesh(beadGeom, beadMat);
    this.reticleMesh.add(bead);

    // Crosshair circle ring
    const ringGeom = new THREE.RingGeometry(0.045, 0.052, 24);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
    });
    const ring = new THREE.Mesh(ringGeom, ringMat);
    this.reticleMesh.add(ring);

    // 3-axis mini-tick markers
    const axisMat = new THREE.LineBasicMaterial({ color: 0xfacc15 });
    const pts = [
      new THREE.Vector3(-0.08, 0, 0),
      new THREE.Vector3(0.08, 0, 0),
      new THREE.Vector3(0, -0.08, 0),
      new THREE.Vector3(0, 0.08, 0),
    ];
    const axisGeom = new THREE.BufferGeometry().setFromPoints(pts);
    const axes = new THREE.LineSegments(axisGeom, axisMat);
    this.reticleMesh.add(axes);
  }

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.reticleMesh.visible = enabled;
    this.tooltipEl.style.display = enabled && this.lastReadout ? 'block' : 'none';
  }

  public isEnabled(): boolean {
    return this.enabled;
  }

  public setTargets(
    activeMesh: THREE.Mesh | null,
    sliceMesh: THREE.Mesh | null,
    tunnel: TunnelDimensions,
    bvh?: MeshBVH | null
  ): void {
    this.activeMesh = activeMesh;
    this.sliceMesh = sliceMesh;
    this.tunnel = tunnel;
    if (bvh !== undefined) {
      this.activeBVH = bvh;
    }
  }

  public setBVH(bvh: MeshBVH | null): void {
    this.activeBVH = bvh;
  }

  public updateFlowField(params: {
    voxel: VoxelGridResult;
    ux: Float32Array;
    uy: Float32Array;
    uz: Float32Array;
    rho: Float32Array;
    uInletLattice: number;
    windSpeedMps: number;
    fluid: FluidPreset;
  }): void {
    this.currentVoxel = params.voxel;
    this.currentField = {
      ux: params.ux,
      uy: params.uy,
      uz: params.uz,
      rho: params.rho,
    };
    this.uInletLattice = params.uInletLattice;
    this.windSpeedMps = params.windSpeedMps;
    this.fluid = params.fluid;
  }

  public getLatestReadout(): ProbeReadout | null {
    return this.lastReadout;
  }

  private onPointerMove = (e: PointerEvent): void => {
    if (!this.enabled || !this.currentVoxel || !this.currentField) {
      this.reticleMesh.visible = false;
      this.tooltipEl.style.display = 'none';
      return;
    }

    const rect = this.container.getBoundingClientRect();
    this.mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

    this.raycaster.setFromCamera(this.mouse, this.camera);

    // Targets to check: 1) Active Mesh via O(log N) BVH, 2) Flow Slice Mesh (2 tris), 3) Tunnel Center Plane
    let hitPoint: THREE.Vector3 | null = null;
    let closestDist = Infinity;
    let isMeshSurface = false;

    if (this.activeMesh && this.activeMesh.visible) {
      if (this.activeBVH) {
        const ray = this.raycaster.ray;
        const tHit = this.activeBVH.intersectRay(
          ray.origin.x,
          ray.origin.y,
          ray.origin.z,
          ray.direction.x,
          ray.direction.y,
          ray.direction.z
        );
        if (tHit > 0) {
          closestDist = tHit;
          hitPoint = new THREE.Vector3(
            ray.origin.x + ray.direction.x * tHit,
            ray.origin.y + ray.direction.y * tHit,
            ray.origin.z + ray.direction.z * tHit
          );
          isMeshSurface = true;
        }
      } else {
        // Non-recursive fallback so wireframe LineSegments are never raycasted
        const meshHits = this.raycaster.intersectObject(this.activeMesh, false);
        if (meshHits.length > 0 && meshHits[0].distance < closestDist) {
          closestDist = meshHits[0].distance;
          hitPoint = meshHits[0].point;
          isMeshSurface = true;
        }
      }
    }

    if (this.sliceMesh && this.sliceMesh.visible) {
      const sliceHits = this.raycaster.intersectObject(this.sliceMesh, false);
      if (sliceHits.length > 0 && sliceHits[0].distance < closestDist) {
        closestDist = sliceHits[0].distance;
        hitPoint = sliceHits[0].point;
        isMeshSurface = false;
      }
    }

    // Fallback: intersect with midplane (z = 0)
    if (!hitPoint) {
      const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
      hitPoint = new THREE.Vector3();
      if (!this.raycaster.ray.intersectPlane(plane, hitPoint)) {
        hitPoint = null;
      } else {
        // Clamp to tunnel bounding box
        const halfL = this.tunnel.length / 2;
        const halfH = this.tunnel.height / 2;
        if (Math.abs(hitPoint.x) > halfL || Math.abs(hitPoint.y) > halfH) {
          hitPoint = null;
        }
      }
    }

    if (!hitPoint) {
      this.reticleMesh.visible = false;
      this.tooltipEl.style.display = 'none';
      return;
    }

    // Position 3D Reticle
    this.reticleMesh.position.copy(hitPoint);
    this.reticleMesh.quaternion.copy(this.camera.quaternion);
    this.reticleMesh.visible = true;

    // Convert world position to lattice coordinates
    const { nx, ny, nz, dx, originX, originY, originZ, cellFlags } = this.currentVoxel;
    const fx = (hitPoint.x - originX) / dx - 0.5;
    const fy = (hitPoint.y - originY) / dx - 0.5;
    const fz = (hitPoint.z - originZ) / dx - 0.5;

    const ix = Math.max(0, Math.min(nx - 1, Math.round(fx)));
    const iy = Math.max(0, Math.min(ny - 1, Math.round(fy)));
    const iz = Math.max(0, Math.min(nz - 1, Math.round(fz)));
    const cellIdx = ix + nx * (iy + ny * iz);

    const isSolid = isMeshSurface || (cellFlags ? cellFlags[cellIdx] === 1 : false);

    const fxClamped = Math.max(0, Math.min(nx - 1.001, fx));
    const fyClamped = Math.max(0, Math.min(ny - 1.001, fy));
    const fzClamped = Math.max(0, Math.min(nz - 1.001, fz));

    const velSample = { x: 0, y: 0, z: 0 };
    const sampled = sampleVelocityTrilinear(
      fxClamped,
      fyClamped,
      fzClamped,
      nx,
      ny,
      nz,
      this.currentField.ux,
      this.currentField.uy,
      this.currentField.uz,
      velSample
    );

    if ((!sampled || (velSample.x === 0 && velSample.y === 0 && velSample.z === 0)) && !isSolid) {
      velSample.x = this.currentField.ux[cellIdx] || 0;
      velSample.y = this.currentField.uy[cellIdx] || 0;
      velSample.z = this.currentField.uz[cellIdx] || 0;
    }

    let localRho = this.currentField.rho[cellIdx] || 1.0;
    if (isSolid && cellFlags && cellFlags[cellIdx] === 1) {
      // Find nearest fluid neighbor for accurate surface wall pressure
      const neighbors = [
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1]
      ];
      for (const [ox, oy, oz] of neighbors) {
        const nxCell = ix + ox;
        const nyCell = iy + oy;
        const nzCell = iz + oz;
        if (nxCell >= 0 && nxCell < nx && nyCell >= 0 && nyCell < ny && nzCell >= 0 && nzCell < nz) {
          const nbIdx = nxCell + nx * (nyCell + ny * nzCell);
          if (cellFlags[nbIdx] === 0) {
            localRho = this.currentField.rho[nbIdx] || localRho;
            break;
          }
        }
      }
    }

    const readout = computeProbePhysics({
      localRho,
      localUx: velSample.x,
      localUy: velSample.y,
      localUz: velSample.z,
      windSpeedMps: this.windSpeedMps,
      uInletLattice: this.uInletLattice,
      fluid: this.fluid,
      isSolid,
      worldPos: { x: hitPoint.x, y: hitPoint.y, z: hitPoint.z },
      latticeCell: { ix, iy, iz },
    });

    this.lastReadout = readout;
    this.renderTooltip(e.clientX - rect.left, e.clientY - rect.top, readout);
  };

  private renderTooltip(mouseX: number, mouseY: number, r: ProbeReadout): void {
    const statusTag = r.isInsideSolid
      ? `<span class="probe-tag tag-solid">SOLID SURFACE</span>`
      : `<span class="probe-tag tag-fluid">FLUID DOMAIN</span>`;

    this.tooltipEl.innerHTML = `
      <div class="probe-header">
        <span class="probe-title">3D TELEMETRY PROBE</span>
        ${statusTag}
      </div>
      <div class="probe-grid">
        <div class="probe-cell"><span class="lbl">Coord (m):</span> <span class="val">[${r.worldPos.x >= 0 ? '+' : ''}${r.worldPos.x.toFixed(2)}, ${r.worldPos.y >= 0 ? '+' : ''}${r.worldPos.y.toFixed(2)}, ${r.worldPos.z >= 0 ? '+' : ''}${r.worldPos.z.toFixed(2)}]</span></div>
        <div class="probe-cell"><span class="lbl">Cell [X,Y,Z]:</span> <span class="val">[${r.latticeCell.ix}, ${r.latticeCell.iy}, ${r.latticeCell.iz}]</span></div>
        <div class="probe-cell"><span class="lbl">Speed:</span> <span class="val highlight">${r.speedMps.toFixed(1)} m/s <span class="sub">(${r.speedMph.toFixed(0)} mph)</span></span></div>
        <div class="probe-cell"><span class="lbl">Velocity (U):</span> <span class="val">[${r.velocityMps.ux.toFixed(1)}, ${r.velocityMps.uy.toFixed(1)}, ${r.velocityMps.uz.toFixed(1)}] m/s</span></div>
        <div class="probe-cell"><span class="lbl">Gauge Press (Δp):</span> <span class="val ${r.pressureCoeffCp >= 0 ? 'probe-val-positive' : 'probe-val-negative'}">${r.gaugePressurePa >= 0 ? '+' : ''}${r.gaugePressurePa.toFixed(1)} Pa</span></div>
        <div class="probe-cell"><span class="lbl">Pressure Coeff (Cp):</span> <span class="val ${r.pressureCoeffCp >= 0 ? 'probe-val-positive' : 'probe-val-negative'}">${r.pressureCoeffCp >= 0 ? '+' : ''}${r.pressureCoeffCp.toFixed(2)}</span></div>
      </div>
    `;

    // Position tooltip offset from cursor, clamped inside viewport
    const containerW = this.container.clientWidth;
    const containerH = this.container.clientHeight;
    let posX = mouseX + 18;
    let posY = mouseY + 18;

    if (posX + 240 > containerW) posX = mouseX - 250;
    if (posY + 160 > containerH) posY = mouseY - 170;

    this.tooltipEl.style.left = `${Math.max(10, posX)}px`;
    this.tooltipEl.style.top = `${Math.max(10, posY)}px`;
    this.tooltipEl.style.display = 'block';
  }

  public dispose(): void {
    this.container.removeEventListener('pointermove', this.onPointerMove);
    if (this.tooltipEl.parentElement) {
      this.tooltipEl.parentElement.removeChild(this.tooltipEl);
    }
    this.scene.remove(this.reticleMesh);
  }
}
