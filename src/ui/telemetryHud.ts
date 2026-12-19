import type {
  AerodynamicTelemetry,
  GPUCapabilitiesReport,
  MeshStats,
  SolverMode,
  VoxelTelemetry,
} from '../core/types';
import type { AerodynamicForceReadout } from '../solver/forceIntegrator';

export class TelemetryHudUI {
  private container: HTMLElement;
  private gpuReport: GPUCapabilitiesReport | null = null;
  private meshStats: MeshStats | null = null;
  private telemetry: AerodynamicTelemetry | null = null;
  private voxelTelemetry: VoxelTelemetry | null = null;
  private forceReadout: AerodynamicForceReadout | null = null;
  private solverMode: SolverMode = 'interactive';
  private groundPlaneEnabled = false;

  // Cached live telemetry DOM nodes (avoids 8 querySelector lookups per tick)
  private stepEl: HTMLElement | null = null;
  private mlupsEl: HTMLElement | null = null;
  private cdEl: HTMLElement | null = null;
  private cdSubEl: HTMLElement | null = null;
  private clEl: HTMLElement | null = null;
  private clSubEl: HTMLElement | null = null;
  private dragForceEl: HTMLElement | null = null;
  private dragSubEl: HTMLElement | null = null;

  constructor(container: HTMLElement) {
    this.container = container;
    this.render();
  }

  public updateGPU(report: GPUCapabilitiesReport): void {
    this.gpuReport = report;
    this.render();
  }

  public updateMeshAndTelemetry(
    stats: MeshStats,
    telemetry: AerodynamicTelemetry,
    solverMode: SolverMode,
    voxelTelemetry?: VoxelTelemetry,
    groundPlaneEnabled?: boolean
  ): void {
    this.meshStats = stats;
    this.telemetry = telemetry;
    this.solverMode = solverMode;
    if (groundPlaneEnabled !== undefined) {
      this.groundPlaneEnabled = groundPlaneEnabled;
    }
    if (voxelTelemetry) {
      this.voxelTelemetry = voxelTelemetry;
    }
    this.render();
  }

  public updateSolverSteps(
    stepCount: number,
    mlups: number,
    forceReadout?: AerodynamicForceReadout
  ): void {
    if (this.stepEl) this.stepEl.textContent = `${stepCount.toLocaleString()} steps`;
    if (this.mlupsEl) this.mlupsEl.textContent = `${mlups.toFixed(1)} MLUPS`;

    if (forceReadout) {
      this.forceReadout = forceReadout;
      if (this.cdEl) this.cdEl.innerHTML = `${forceReadout.meanCd.toFixed(3)} <small>±${forceReadout.stdCd.toFixed(3)}</small>`;
      if (this.cdSubEl) {
        this.cdSubEl.textContent = forceReadout.isConverged
          ? `STABLE (${forceReadout.stabilityPercent.toFixed(0)}% · ±${forceReadout.stdCd.toFixed(3)})`
          : `CONVERGING (${forceReadout.stabilityPercent.toFixed(0)}% stable)`;
      }
      if (this.clEl) {
        const sign = forceReadout.meanCl >= 0 ? '+' : '';
        this.clEl.innerHTML = `${sign}${forceReadout.meanCl.toFixed(3)} <small>C<sub>m</sub> ${forceReadout.pitchingMomentCm.toFixed(2)}</small>`;
      }
      if (this.clSubEl) {
        const liftSign = forceReadout.liftForceNewtons >= 0 ? '+' : '';
        const labelText = this.groundPlaneEnabled ? 'Roof Uplift' : 'Lift';
        this.clSubEl.textContent = `${labelText}: ${liftSign}${forceReadout.liftForceNewtons.toFixed(1)} N (${liftSign}${forceReadout.liftForceLbs.toFixed(1)} lbf)`;
      }
      if (this.dragForceEl) {
        this.dragForceEl.innerHTML = `${forceReadout.dragForceNewtons.toFixed(1)} <small>N</small>`;
      }
      if (this.dragSubEl) {
        this.dragSubEl.textContent = `${forceReadout.dragForceLbs.toFixed(1)} lbf · ${forceReadout.dragForceKgf.toFixed(1)} kgf`;
      }
    }
  }

  private formatSci(val: number): string {
    if (val === 0) return '0';
    if (val >= 1000 && val < 1e7) {
      return val.toLocaleString('en-US', { maximumFractionDigits: 0 });
    }
    return val.toExponential(2);
  }

  private render(): void {
    const gpu = this.gpuReport;
    const stats = this.meshStats;
    const tel = this.telemetry;
    const frc = this.forceReadout;

    const activeGrid =
      this.solverMode === 'high_precision' ? gpu?.highPrecisionGrid : gpu?.interactiveGrid;

    const blockageWarning =
      tel && tel.blockageRatioPercent > 10.0
        ? `<span class="badge-warn" title="Blockage > 10% increases wall-interference speed-up. Maskell correction active.">BLOCKAGE ${tel.blockageRatioPercent.toFixed(1)}% (CORRECTED)</span>`
        : `<span class="badge-ok">BLOCKAGE ${tel ? tel.blockageRatioPercent.toFixed(1) : '0.0'}%</span>`;

    const watertightBadge = stats?.isWatertight
      ? `<span class="badge-ok">MANIFOLD WATERTIGHT</span>`
      : `<span class="badge-warn">${stats?.openEdgeCount ?? 0} OPEN EDGES</span>`;

    this.container.innerHTML = `
      <div class="telemetry-card">
        <div class="card-header">
          <div class="card-header-left">
            <span class="card-title">AERODYNAMIC FORCES (MOMENTUM EXCHANGE)</span>
            ${this.groundPlaneEnabled ? '<span class="badge-neutral">GROUND ABL</span>' : '<span class="badge-accent">FREESTREAM</span>'}
          </div>
          ${blockageWarning}
        </div>
        <div class="metrics-grid">
          <div class="metric-item highlight-amber">
            <span class="metric-label">Drag Coefficient (C<sub>d</sub>)</span>
            <span class="metric-value" id="hud-cd-value">${frc ? `${frc.meanCd.toFixed(3)} <small>±${frc.stdCd.toFixed(3)}</small>` : '0.470'}</span>
            <span class="metric-sub" id="hud-cd-sub">${frc ? (frc.isConverged ? `✓ Converged (${frc.stabilityPercent.toFixed(0)}% stable)` : `⟳ Averaging (${frc.stabilityPercent.toFixed(0)}% stable)`) : 'Maskell Blockage Corrected'}</span>
          </div>
          <div class="metric-item highlight-cyan">
            <span class="metric-label">Lift & Moment (C<sub>l</sub> / C<sub>m</sub>)</span>
            <span class="metric-value" id="hud-cl-value">${frc ? `${frc.meanCl >= 0 ? '+' : ''}${frc.meanCl.toFixed(3)} <small>C<sub>m</sub> ${frc.pitchingMomentCm.toFixed(2)}</small>` : '+0.000'}</span>
            <span class="metric-sub" id="hud-cl-sub">${frc ? `Lift: ${frc.liftForceNewtons >= 0 ? '+' : ''}${frc.liftForceNewtons.toFixed(1)} N (${frc.liftForceLbs.toFixed(1)} lbf)` : 'Lift / Roof Uplift Force'}</span>
          </div>
          <div class="metric-item">
            <span class="metric-label">Physical Drag Force (F<sub>d</sub>)</span>
            <span class="metric-value" id="hud-drag-force">${frc ? `${frc.dragForceNewtons.toFixed(1)} <small>N</small>` : '—'}</span>
            <span class="metric-sub" id="hud-drag-sub">${frc ? `${frc.dragForceLbs.toFixed(1)} lbf · ${frc.dragForceKgf.toFixed(1)} kgf` : `A_ref = ${tel ? tel.frontalAreaM2.toFixed(3) : '—'} m²`}</span>
          </div>
          <div class="metric-item">
            <span class="metric-label">Reynolds Number (Re)</span>
            <span class="metric-value" id="hud-reynolds">${tel ? this.formatSci(tel.reynoldsNumber) : '—'}</span>
            <span class="metric-sub">q = ${tel ? tel.dynamicPressurePa.toFixed(0) : '—'} Pa · A<sub>ref</sub> ${tel ? tel.frontalAreaM2.toFixed(3) : '—'} m²</span>
          </div>
        </div>
      </div>

      <div class="telemetry-card">
        <div class="card-header">
          <span class="card-title">MESH TOPOLOGY & WEBGPU LBM ALLOCATION</span>
          ${watertightBadge}
        </div>
        <div class="mesh-gpu-rows">
          <div class="info-row">
            <span class="info-key">Active Specimen:</span>
            <strong id="hud-mesh-name">${stats ? stats.name : 'Loading...'}</strong>
            <span class="info-muted">(${stats ? stats.triangleCount.toLocaleString() : 0} tris | Vol: ${stats ? stats.volume.toFixed(4) : 0} m³)</span>
          </div>
          <div class="info-row">
            <span class="info-key">WebGPU Compute Engine:</span>
            <span class="${gpu?.supported ? 'status-ready' : 'status-fallback'}">
              ● ${gpu ? gpu.adapterName : 'Detecting GPU...'}
            </span>
          </div>
          <div class="info-row">
            <span class="info-key">Allocated D3Q19 Lattice (${this.solverMode === 'high_precision' ? 'High-Precision' : 'Interactive 60FPS'}):</span>
            <strong id="hud-grid-res">
              ${activeGrid ? `${activeGrid.nx} × ${activeGrid.ny} × ${activeGrid.nz}` : '—'}
            </strong>
            <span class="info-muted">
              (${activeGrid ? (activeGrid.totalCells / 1e6).toFixed(2) : 0}M cells · ~${activeGrid ? activeGrid.estimatedVramMB : 0} MB VRAM)
            </span>
          </div>
          <div class="info-row">
            <span class="info-key">Sub-Grid Voxelizer (18-Link q):</span>
            <strong id="hud-voxel-stats">
              ${this.voxelTelemetry ? `${this.voxelTelemetry.solidCellCount.toLocaleString()} solid · ${this.voxelTelemetry.boundaryCellCount.toLocaleString()} curved-wall links` : '—'}
            </strong>
            <span class="badge-ok" id="hud-voxel-time">
              ${this.voxelTelemetry ? `${this.voxelTelemetry.voxelizationTimeMs.toFixed(1)} ms` : '—'}
            </span>
          </div>
          <div class="info-row">
            <span class="info-key">D3Q19 + LES Solver Status:</span>
            <strong id="hud-solver-steps">0 steps</strong>
            <span class="badge-ok" id="hud-solver-mlups">Live WebGPU</span>
          </div>
        </div>
      </div>
    `;
    this.stepEl = this.container.querySelector('#hud-solver-steps');
    this.mlupsEl = this.container.querySelector('#hud-solver-mlups');
    this.cdEl = this.container.querySelector('#hud-cd-value');
    this.cdSubEl = this.container.querySelector('#hud-cd-sub');
    this.clEl = this.container.querySelector('#hud-cl-value');
    this.clSubEl = this.container.querySelector('#hud-cl-sub');
    this.dragForceEl = this.container.querySelector('#hud-drag-force');
    this.dragSubEl = this.container.querySelector('#hud-drag-sub');
  }
}
