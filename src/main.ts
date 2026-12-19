import './style.css';
import {
  FLUID_PRESETS,
  type MeshStats,
  type PresetModelId,
  type VoxelTelemetry,
  type WindTunnelState,
} from './core/types';
import { gpuContext } from './core/gpuContext';
import { eventBus } from './core/eventBus';
import { createPresetGeometry, PRESET_MODELS } from './geometry/presets';
import { GeometryWorkerClient } from './geometry/geometryWorkerClient';
import type { VoxelGridResult } from './geometry/voxelizer';
import { computeAerodynamicTelemetry } from './solver/fluidProperties';
import type { AerodynamicForceReadout } from './solver/forceIntegrator';
import { computeOptimalLatticeSpeed, LBM_CONSTANTS } from './solver/lbmConstants';
import { LBMEngine } from './solver/lbmEngine';
import { WindTunnelViewport } from './render/viewport';
import { PresetSelectorUI } from './ui/presetSelector';
import { ControlPanelUI } from './ui/controlPanel';
import { TelemetryHudUI } from './ui/telemetryHud';
import { ConvergenceChartUI } from './ui/convergenceChart';
import { runFullPhysicsValidationSuiteAsync } from './validation/testRunner';
import {
  computeABComparison,
  computeBuildingStormReport,
  computeRocketStability,
  exportRunReportToJSON,
  exportTelemetryToCSV,
  type BaselineSnapshot,
  type SimulationRunMetadata,
} from './solver/domainWorkflows';
import { captureViewportWithStamp, downloadFile } from './utils/exportUtils';

async function bootstrapWindTunnelApp(): Promise<void> {
  const state: WindTunnelState = {
    windSpeed: 25.0, // 25 m/s (90 km/h)
    fluid: { ...FLUID_PRESETS.air_20c },
    solverMode: 'interactive',
    groundPlaneEnabled: false,
    tunnel: {
      length: 6.0,
      width: 2.8,
      height: 2.4,
    },
    transform: {
      position: { x: 0, y: 0, z: 0 },
      rotationDeg: { x: 0, y: 0, z: 0 },
      scale: { x: 1, y: 1, z: 1 },
    },
    activePreset: 'sphere',
    gizmoMode: 'rotate',
    voxelVizMode: 'off',
    voxelSliceZ: 0.5,
    flowSliceEnabled: true,
    flowSliceField: 'vorticity',
    flowSliceAxis: 'z',
    flowSlicePos: 0.5,
    solverPaused: false,
    surfaceHeatmapMode: 'off',
    vortexTubesEnabled: false,
    vortexThreshold: 0.2,
    streamlinesEnabled: false,
    streamlineRakeY: 0,
    streamlineRakeZ: 0,
    probeEnabled: false,
    domainWorkflowMode: 'freestream',
    rocketStabilityEnabled: false,
    rocketXcgOffset: 0.0,
  };

  // Mount DOM containers
  const presetMount = document.getElementById('preset-selector-mount')!;
  const controlMount = document.getElementById('control-panel-mount')!;
  const hudMount = document.getElementById('telemetry-hud')!;
  const viewportMount = document.getElementById('viewport-canvas-container')!;
  const convChartMount = document.getElementById('convergence-chart-mount')!;

  const hud = new TelemetryHudUI(hudMount);
  const viewport = new WindTunnelViewport(viewportMount, state);
  const convergenceChart = new ConvergenceChartUI(convChartMount, {
    onRunBenchmarks: async () => {
      convergenceChart.showBenchmarkProgress('Preparing Wind Tunnels...', 0, 4, 0);
      try {
        const results = await runFullPhysicsValidationSuiteAsync((prog) => {
          convergenceChart.showBenchmarkProgress(prog.currentModel, prog.currentIndex, prog.totalModels, prog.percent);
        });
        convergenceChart.showBenchmarkResults(results);
      } catch (err) {
        console.error('Physics validation error:', err);
      }
    },
  });

  // Initialize WebGPU capability check first so interactive grid resolution & GPUDevice are ready
  const gpuReport = await gpuContext.initialize(state.tunnel);
  hud.updateGPU(gpuReport);
  eventBus.emit('gpu:initialized', gpuReport);

  const lbmEngine = new LBMEngine(gpuContext.getDevice());
  const geometryWorker = new GeometryWorkerClient();

  let currentGeometry = createPresetGeometry('sphere');
  let currentModelName = PRESET_MODELS.sphere.name;
  let currentMeshStats: MeshStats = {
    name: currentModelName,
    triangleCount: 0,
    vertexCount: 0,
    isWatertight: true,
    openEdgeCount: 0,
    boundingBoxSize: { x: 1, y: 1, z: 1 },
    characteristicLength: 1.0,
    frontalArea: Math.PI * 0.25,
    volume: (Math.PI / 6),
  };
  let currentTrueSurfaceAreaM2 = Math.PI;
  let latestVoxelResult: VoxelGridResult | null = null;
  let latestForceReadout: AerodynamicForceReadout | null = null;
  let baselineSnapshot: BaselineSnapshot | null = null;

  let activeGeometryJobId = 0;
  let geometryReadyPromise: Promise<unknown> = Promise.resolve();
  let transformDebounceTimer: ReturnType<typeof setTimeout> | null = null;

  // Phase 2 throttling flags (decouples 15 Hz 3D visualizers & 12.5 Hz DOM updates from 60 FPS LBM + WebGL)
  const VIZ_UPDATE_INTERVAL_MS = 66;
  const HUD_UPDATE_INTERVAL_MS = 80;
  let lastVizUpdateMs = 0;
  let lastHudUpdateMs = 0;
  let forceNextVizRefresh = true;
  let forceNextHudRefresh = true;

  const syncSurfaceHeatmapGather = (): void => {
    if (state.surfaceHeatmapMode !== 'off' && latestVoxelResult) {
      const uniqueCells = viewport.prepareSurfaceHeatmapMapping(latestVoxelResult);
      lbmEngine.setSurfaceGatherCells(uniqueCells);
    }
  };

  const isTransformEqual = (
    a: WindTunnelState['transform'],
    b: WindTunnelState['transform']
  ): boolean =>
    a.position.x === b.position.x &&
    a.position.y === b.position.y &&
    a.position.z === b.position.z &&
    a.rotationDeg.x === b.rotationDeg.x &&
    a.rotationDeg.y === b.rotationDeg.y &&
    a.rotationDeg.z === b.rotationDeg.z &&
    a.scale.x === b.scale.x &&
    a.scale.y === b.scale.y &&
    a.scale.z === b.scale.z;

  const computeLatticeViscosity = (reynolds: number, charLenM: number, dx: number, uLat: number) => {
    const lLat = Math.max(2.0, charLenM / dx);
    const safeRe = Math.max(50, reynolds);
    // nu_lat = U_lat * L_lat / Re (with Smagorinsky LES handling sub-grid scales at high Re)
    return Math.max(1e-6, Math.min(0.05, (uLat * lLat) / safeRe));
  };

  /**
   * Fast O(1) path for non-geometry UI updates (wind speed, fluid, slice offset, visualization toggles).
   * Skips mesh traversal, frontal-area rasterization, BVH construction, and 3D voxelization completely.
   */
  const refreshSimulationConfigOnly = (voxelVizChanged: boolean): void => {
    if (!latestVoxelResult) return;

    const aero = computeAerodynamicTelemetry({
      windSpeed: state.windSpeed,
      characteristicLength: currentMeshStats.characteristicLength,
      frontalArea: currentMeshStats.frontalArea,
      fluid: state.fluid,
      tunnel: state.tunnel,
    });

    const uLat = computeOptimalLatticeSpeed(state.windSpeed);
    const nuLat = computeLatticeViscosity(
      aero.reynoldsNumber,
      currentMeshStats.characteristicLength,
      latestVoxelResult.dx,
      uLat
    );

    lbmEngine.updateConfig({
      uInletLattice: uLat,
      nuLattice: nuLat,
      groundNoSlip: state.groundPlaneEnabled,
      sliceAxis: state.flowSliceAxis,
      sliceFraction: state.flowSlicePos,
      fieldMode: state.flowSliceField,
      windSpeedMps: state.windSpeed,
      fluid: state.fluid,
      trueSurfaceAreaM2: currentTrueSurfaceAreaM2,
      frontalAreaM2: currentMeshStats.frontalArea,
      characteristicLengthM: currentMeshStats.characteristicLength,
      boundingBoxSize: currentMeshStats.boundingBoxSize,
      tunnel: state.tunnel,
    });

    if (voxelVizChanged) {
      viewport.updateVoxelVisualization(latestVoxelResult, state.voxelVizMode, state.voxelSliceZ);
    }
    viewport.updateFlowSlicePose(
      state.tunnel,
      state.flowSliceAxis,
      state.flowSlicePos,
      state.flowSliceEnabled,
      latestVoxelResult
    );

    const voxelTel: VoxelTelemetry = {
      nx: latestVoxelResult.nx,
      ny: latestVoxelResult.ny,
      nz: latestVoxelResult.nz,
      solidCellCount: latestVoxelResult.solidCellCount,
      boundaryCellCount: latestVoxelResult.boundaryCellCount,
      fluidCellCount: latestVoxelResult.fluidCellCount,
      voxelizationTimeMs: latestVoxelResult.voxelizationTimeMs,
    };

    hud.updateMeshAndTelemetry(
      currentMeshStats,
      aero,
      state.solverMode,
      voxelTel,
      state.groundPlaneEnabled
    );
    eventBus.emit('telemetry:updated', aero);
  };

  /**
   * Async Web Worker path for heavy geometry operations (BVH, 3D sub-grid voxelization,
   * frontal area rasterization, silhouette mask, and transformed bounds/surface area).
   * Uses monotonic job IDs to discard superseded jobs cleanly.
   */
  const scheduleVoxelizerAndRefresh = async (resetFlow = false): Promise<void> => {
    const jobId = ++activeGeometryJobId;

    try {
      await geometryReadyPromise;
      if (jobId !== activeGeometryJobId) return;

      const report = gpuContext.getReport();
      const activeGridRes =
        state.solverMode === 'high_precision'
          ? report?.highPrecisionGrid
          : report?.interactiveGrid;

      const targetGrid = activeGridRes
        ? { nx: activeGridRes.nx, ny: activeGridRes.ny, nz: activeGridRes.nz }
        : { nx: 72, ny: 32, nz: 32 };

      const worldMatrix = viewport.getActiveWorldMatrix();
      const tunnelSnapshot = { ...state.tunnel };
      const scaleSnapshot = { ...state.transform.scale };
      const modelNameSnapshot = currentModelName;

      const processed = await geometryWorker.processMesh({
        name: modelNameSnapshot,
        worldMatrix,
        scale: scaleSnapshot,
        tunnel: tunnelSnapshot,
        grid: targetGrid,
      });

      if (jobId !== activeGeometryJobId) return;

      currentMeshStats = processed.meshStats;
      currentTrueSurfaceAreaM2 = processed.trueSurfaceAreaM2;
      latestVoxelResult = processed.voxel;

      viewport.setModelBVH(processed.bvh);
      viewport.updateProjectedSilhouetteFromMask(processed.frontalMask);

      const aero = computeAerodynamicTelemetry({
        windSpeed: state.windSpeed,
        characteristicLength: currentMeshStats.characteristicLength,
        frontalArea: currentMeshStats.frontalArea,
        fluid: state.fluid,
        tunnel: state.tunnel,
      });

      const uLat = computeOptimalLatticeSpeed(state.windSpeed);
      const nuLat = computeLatticeViscosity(
        aero.reynoldsNumber,
        currentMeshStats.characteristicLength,
        latestVoxelResult.dx,
        uLat
      );

      lbmEngine.setVoxelGrid(
        latestVoxelResult,
        {
          uInletLattice: uLat,
          nuLattice: nuLat,
          smagorinskyCs: LBM_CONSTANTS.DEFAULT_SMAGORINSKY_CS,
          groundNoSlip: state.groundPlaneEnabled,
          sliceAxis: state.flowSliceAxis,
          sliceFraction: state.flowSlicePos,
          fieldMode: state.flowSliceField,
          windSpeedMps: state.windSpeed,
          fluid: state.fluid,
          trueSurfaceAreaM2: currentTrueSurfaceAreaM2,
          frontalAreaM2: currentMeshStats.frontalArea,
          characteristicLengthM: currentMeshStats.characteristicLength,
          boundingBoxSize: currentMeshStats.boundingBoxSize,
          tunnel: state.tunnel,
        },
        resetFlow
      );

      syncSurfaceHeatmapGather();
      forceNextVizRefresh = true;
      forceNextHudRefresh = true;

      viewport.updateVoxelVisualization(latestVoxelResult, state.voxelVizMode, state.voxelSliceZ);
      viewport.updateFlowSlicePose(
        state.tunnel,
        state.flowSliceAxis,
        state.flowSlicePos,
        state.flowSliceEnabled,
        latestVoxelResult
      );

      const voxelTel: VoxelTelemetry = {
        nx: latestVoxelResult.nx,
        ny: latestVoxelResult.ny,
        nz: latestVoxelResult.nz,
        solidCellCount: latestVoxelResult.solidCellCount,
        boundaryCellCount: latestVoxelResult.boundaryCellCount,
        fluidCellCount: latestVoxelResult.fluidCellCount,
        voxelizationTimeMs: latestVoxelResult.voxelizationTimeMs,
      };

      hud.updateMeshAndTelemetry(
        currentMeshStats,
        aero,
        state.solverMode,
        voxelTel,
        state.groundPlaneEnabled
      );
      eventBus.emit('telemetry:updated', aero);
    } catch (err) {
      console.error('Geometry processing error:', err);
    }
  };

  const controlPanel = new ControlPanelUI(controlMount, state, {
    onStateChange: (newState) => {
      const tunnelChanged =
        newState.tunnel.length !== state.tunnel.length ||
        newState.tunnel.width !== state.tunnel.width ||
        newState.tunnel.height !== state.tunnel.height ||
        newState.groundPlaneEnabled !== state.groundPlaneEnabled;

      const solverModeChanged = newState.solverMode !== state.solverMode;
      const transformChanged = !isTransformEqual(newState.transform, state.transform);
      const voxelVizChanged =
        newState.voxelVizMode !== state.voxelVizMode ||
        newState.voxelSliceZ !== state.voxelSliceZ;
      const phase5Changed =
        newState.surfaceHeatmapMode !== state.surfaceHeatmapMode ||
        newState.vortexTubesEnabled !== state.vortexTubesEnabled ||
        newState.vortexThreshold !== state.vortexThreshold ||
        newState.streamlinesEnabled !== state.streamlinesEnabled ||
        newState.streamlineRakeY !== state.streamlineRakeY ||
        newState.streamlineRakeZ !== state.streamlineRakeZ ||
        newState.probeEnabled !== state.probeEnabled;

      Object.assign(state, newState);

      if (tunnelChanged) {
        viewport.rebuildTunnelEnclosure(state.tunnel, state.groundPlaneEnabled);
        gpuContext.recalculateGrids(state.tunnel);
        const report = gpuContext.getReport();
        if (report) hud.updateGPU(report);
      }

      viewport.setWindSpeed(state.windSpeed);
      if (transformChanged || tunnelChanged) {
        viewport.applyTransformToMesh(state.transform);
        state.transform = viewport.getCurrentTransform();
      }
      viewport.setSurfaceHeatmapMode(state.surfaceHeatmapMode);
      viewport.setVortexTubes(state.vortexTubesEnabled, state.vortexThreshold);
      viewport.setStreamlines(state.streamlinesEnabled, state.streamlineRakeY, state.streamlineRakeZ);
      viewport.setPointProbe(state.probeEnabled);

      if (phase5Changed) {
        if (state.surfaceHeatmapMode !== 'off') {
          syncSurfaceHeatmapGather();
        }
        forceNextVizRefresh = true;
      }
      forceNextHudRefresh = true;

      if (tunnelChanged || solverModeChanged) {
        if (transformDebounceTimer) {
          clearTimeout(transformDebounceTimer);
          transformDebounceTimer = null;
        }
        void scheduleVoxelizerAndRefresh(false);
      } else if (transformChanged) {
        // Debounce rapid scale/rotation slider inputs so viewport transforms stay 60 FPS
        if (transformDebounceTimer) {
          clearTimeout(transformDebounceTimer);
        }
        transformDebounceTimer = setTimeout(() => {
          transformDebounceTimer = null;
          void scheduleVoxelizerAndRefresh(false);
        }, 140);
      } else {
        refreshSimulationConfigOnly(voxelVizChanged);
      }
    },
    onResetFlow: () => {
      lbmEngine.resetFlow();
    },
    onSaveBaseline: () => {
      if (!latestForceReadout) return;
      const aero = computeAerodynamicTelemetry({
        windSpeed: state.windSpeed,
        characteristicLength: currentMeshStats.characteristicLength,
        frontalArea: currentMeshStats.frontalArea,
        fluid: state.fluid,
        tunnel: state.tunnel,
      });
      baselineSnapshot = {
        id: `run_a_${Date.now()}`,
        label: `Run A (${currentModelName})`,
        timestamp: new Date().toISOString(),
        specimenName: currentModelName,
        windSpeedMps: state.windSpeed,
        frontalAreaM2: currentMeshStats.frontalArea,
        reynolds: aero.reynoldsNumber,
        cd: latestForceReadout.meanCd,
        cl: latestForceReadout.meanCl,
        cm: latestForceReadout.pitchingMomentCm,
        dragForceN: latestForceReadout.dragForceNewtons,
        liftForceN: latestForceReadout.liftForceNewtons,
        centerOfPressureX: latestForceReadout.centerOfPressureX,
      };
      const delta = computeABComparison(baselineSnapshot, baselineSnapshot);
      controlPanel.setABComparison(delta);
    },
    onClearBaseline: () => {
      baselineSnapshot = null;
      controlPanel.setABComparison(null);
    },
    onExportCSV: () => {
      if (!latestForceReadout) return;
      const aero = computeAerodynamicTelemetry({
        windSpeed: state.windSpeed,
        characteristicLength: currentMeshStats.characteristicLength,
        frontalArea: currentMeshStats.frontalArea,
        fluid: state.fluid,
        tunnel: state.tunnel,
      });
      const qDyn = 0.5 * state.fluid.density * state.windSpeed * state.windSpeed;
      const qArea = qDyn * currentMeshStats.frontalArea;
      const csvContent = exportTelemetryToCSV(
        latestForceReadout.history.map((h) => ({
          step: h.step,
          timeSec: h.step * 0.001,
          cd: h.cd,
          cl: h.cl,
          cm: h.cm ?? latestForceReadout!.pitchingMomentCm,
          dragForceN: h.dragForceN ?? (h.cd * qArea),
          liftForceN: h.liftForceN ?? (h.cl * qArea),
          xcpMeters: h.xcp ?? latestForceReadout!.centerOfPressureX,
        })),
        {
          specimenName: currentModelName,
          windSpeedMps: state.windSpeed,
          reynolds: aero.reynoldsNumber,
          meshStats: currentMeshStats,
          meanCd: latestForceReadout.meanCd,
          meanCl: latestForceReadout.meanCl,
          meanCm: latestForceReadout.pitchingMomentCm,
          centerOfPressureX: latestForceReadout.centerOfPressureX,
          dragForceN: latestForceReadout.dragForceNewtons,
          liftForceN: latestForceReadout.liftForceNewtons,
        }
      );
      const cleanName = currentModelName.toLowerCase().replace(/[^a-z0-9]/g, '_');
      downloadFile(`aerosim_${cleanName}_telemetry.csv`, csvContent, 'text/csv');
    },
    onExportJSON: () => {
      if (!latestForceReadout) return;
      const aero = computeAerodynamicTelemetry({
        windSpeed: state.windSpeed,
        characteristicLength: currentMeshStats.characteristicLength,
        frontalArea: currentMeshStats.frontalArea,
        fluid: state.fluid,
        tunnel: state.tunnel,
      });
      const metadata: SimulationRunMetadata = {
        timestamp: new Date().toISOString(),
        specimenName: currentModelName,
        presetId: state.activePreset,
        solverMode: state.solverMode,
        groundPlaneEnabled: state.groundPlaneEnabled,
        windSpeedMps: state.windSpeed,
        fluid: state.fluid,
        tunnel: state.tunnel,
        meshStats: currentMeshStats,
        meanCd: latestForceReadout.meanCd,
        meanCl: latestForceReadout.meanCl,
        meanCm: latestForceReadout.pitchingMomentCm,
        centerOfPressureX: latestForceReadout.centerOfPressureX,
        dragForceN: latestForceReadout.dragForceNewtons,
        liftForceN: latestForceReadout.liftForceNewtons,
        reynolds: aero.reynoldsNumber,
        dynamicPressurePa: aero.dynamicPressurePa,
        blockageRatioPercent: aero.blockageRatioPercent,
        totalSteps:
          latestForceReadout.history.length > 0
            ? latestForceReadout.history[latestForceReadout.history.length - 1].step
            : 0,
        isConverged: latestForceReadout.isConverged,
      };
      const qDyn = 0.5 * state.fluid.density * state.windSpeed * state.windSpeed;
      const qArea = qDyn * currentMeshStats.frontalArea;
      const jsonContent = exportRunReportToJSON(
        metadata,
        latestForceReadout.history.map((h) => ({
          step: h.step,
          timeSec: h.step * 0.001,
          cd: h.cd,
          cl: h.cl,
          cm: h.cm ?? latestForceReadout!.pitchingMomentCm,
          dragForceN: h.dragForceN ?? (h.cd * qArea),
          liftForceN: h.liftForceN ?? (h.cl * qArea),
          xcpMeters: h.xcp ?? latestForceReadout!.centerOfPressureX,
        }))
      );
      const cleanName = currentModelName.toLowerCase().replace(/[^a-z0-9]/g, '_');
      downloadFile(`aerosim_${cleanName}_report.json`, jsonContent, 'application/json');
    },
    onSnapshotViewport: () => {
      if (!latestForceReadout) return;
      viewport.renderNow();
      const aero = computeAerodynamicTelemetry({
        windSpeed: state.windSpeed,
        characteristicLength: currentMeshStats.characteristicLength,
        frontalArea: currentMeshStats.frontalArea,
        fluid: state.fluid,
        tunnel: state.tunnel,
      });
      captureViewportWithStamp(viewport.getCanvas(), {
        specimenName: currentModelName,
        windSpeedMps: state.windSpeed,
        reynoldsNumber: aero.reynoldsNumber,
        meanCd: latestForceReadout.meanCd,
        meanCl: latestForceReadout.meanCl,
        dragForceN: latestForceReadout.dragForceNewtons,
        liftForceN: latestForceReadout.liftForceNewtons,
        mode: state.solverMode === 'high_precision' ? 'High-Precision Mode' : 'Interactive Mode',
      })
        .then((blob) => {
          const cleanName = currentModelName.toLowerCase().replace(/[^a-z0-9]/g, '_');
          downloadFile(`aerosim_${cleanName}_snapshot.png`, blob, 'image/png');
        })
        .catch((err) => {
          console.error('Failed to create viewport snapshot:', err);
        });
    },
  });

  const presetSelector = new PresetSelectorUI(presetMount, {
    onSelectPreset: (presetId: PresetModelId) => {
      if (transformDebounceTimer) {
        clearTimeout(transformDebounceTimer);
        transformDebounceTimer = null;
      }
      state.activePreset = presetId;
      const meta = PRESET_MODELS[presetId];
      currentModelName = meta.name;
      currentGeometry = createPresetGeometry(presetId);

      state.transform = {
        position: { x: 0, y: 0, z: 0 },
        rotationDeg: { x: 0, y: 0, z: 0 },
        scale: { x: 1, y: 1, z: 1 },
      };

      if (state.groundPlaneEnabled !== meta.defaultGroundPlane) {
        state.groundPlaneEnabled = meta.defaultGroundPlane;
        controlPanel.syncGroundPlaneToggle(state.groundPlaneEnabled);
        viewport.rebuildTunnelEnclosure(state.tunnel, state.groundPlaneEnabled);
      }

      viewport.setModelBVH(null);
      viewport.setModelGeometry(currentGeometry, state.transform);
      state.transform = viewport.getCurrentTransform();
      controlPanel.syncTransformInputs(state.transform);

      geometryReadyPromise = geometryWorker.setActiveGeometry(currentGeometry);
      void scheduleVoxelizerAndRefresh(true);
    },

    onUploadSTL: async (file: File) => {
      if (transformDebounceTimer) {
        clearTimeout(transformDebounceTimer);
        transformDebounceTimer = null;
      }
      // Invalidate any in-flight voxelization job from the previous model
      const uploadToken = ++activeGeometryJobId;
      try {
        const buffer = await file.arrayBuffer();
        if (uploadToken !== activeGeometryJobId) return;
        const parsePromise = geometryWorker.parseSTLBuffer(buffer);
        geometryReadyPromise = parsePromise;
        const { geometry, autoScaledFromMm } = await parsePromise;

        if (uploadToken !== activeGeometryJobId) {
          geometry.dispose();
          return;
        }

        state.activePreset = 'uploaded_stl';
        currentGeometry = geometry;
        currentModelName = autoScaledFromMm ? `${file.name} (mm→m)` : file.name;

        state.transform = {
          position: { x: 0, y: 0, z: 0 },
          rotationDeg: { x: 0, y: 0, z: 0 },
          scale: { x: 1, y: 1, z: 1 },
        };

        viewport.setModelBVH(null);
        viewport.setModelGeometry(currentGeometry, state.transform);
        state.transform = viewport.getCurrentTransform();
        controlPanel.syncTransformInputs(state.transform);
        void scheduleVoxelizerAndRefresh(true);
      } catch (err) {
        alert(`Failed to load STL file: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
  });

  // Interactive 3D gizmo drags: preview updates sidebar at 60 FPS; commit runs worker voxelization on release
  viewport.setOnTransformPreview((newTransform) => {
    state.transform = newTransform;
    controlPanel.syncTransformInputs(newTransform);
  });
  viewport.setOnTransformChange((newTransform) => {
    state.transform = newTransform;
    controlPanel.syncTransformInputs(newTransform);
    if (transformDebounceTimer) {
      clearTimeout(transformDebounceTimer);
      transformDebounceTimer = null;
    }
    void scheduleVoxelizerAndRefresh(false);
  });

  // Keyboard shortcuts for gizmo modes (W = translate, E = rotate, R = scale)
  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    if (e.key.toLowerCase() === 'w') {
      eventBus.emit('gizmo:mode', 'translate');
    } else if (e.key.toLowerCase() === 'e') {
      eventBus.emit('gizmo:mode', 'rotate');
    } else if (e.key.toLowerCase() === 'r') {
      eventBus.emit('gizmo:mode', 'scale');
    }
  });

  // Load initial Calibration Sphere specimen & voxelize off the main thread
  presetSelector.setActive('sphere');
  viewport.setModelGeometry(currentGeometry, state.transform);
  geometryReadyPromise = geometryWorker.setActiveGeometry(currentGeometry);
  void scheduleVoxelizerAndRefresh(true);

  // Start real-time 60 FPS WebGPU LBM simulation & slice update loop
  const substepsPerFrame = gpuContext.getDevice() ? 4 : 1;
  const tickSolverLoop = async () => {
    if (!state.solverPaused && latestVoxelResult) {
      const t0 = performance.now();
      const wantSurface = state.surfaceHeatmapMode !== 'off';
      const wantVortex = state.vortexTubesEnabled;
      const wantFullMacro = state.streamlinesEnabled || state.probeEnabled;
      const anyViz = wantSurface || wantVortex || wantFullMacro;
      const shouldRefreshViz =
        anyViz && (forceNextVizRefresh || t0 - lastVizUpdateMs >= VIZ_UPDATE_INTERVAL_MS);

      const sliceOut = await lbmEngine.stepAndExtractSlice(substepsPerFrame, {
        readMacroField: shouldRefreshViz && wantFullMacro,
        extractSurfaceGather: shouldRefreshViz && wantSurface,
        extractVortexCores: shouldRefreshViz && wantVortex,
        vortexThreshold: state.vortexThreshold,
      });

      const tNow = performance.now();
      const dtSec = Math.max(1e-4, (tNow - t0) / 1000);
      if (sliceOut) {
        viewport.updateFlowSlicePixels(sliceOut.width, sliceOut.height, sliceOut.rgba);

        if (shouldRefreshViz) {
          forceNextVizRefresh = false;
          lastVizUpdateMs = tNow;
        }

        const uLat = computeOptimalLatticeSpeed(state.windSpeed);
        if (sliceOut.surfaceGatherData) {
          viewport.updateSurfaceHeatmapFromGathered(sliceOut.surfaceGatherData, uLat);
        }
        if (sliceOut.vortexData) {
          viewport.updateVortexCoresFromGPU(latestVoxelResult, sliceOut.vortexData);
        }
        if (sliceOut.macroField) {
          viewport.updateMacroVisualizations({
            voxel: latestVoxelResult,
            ux: sliceOut.macroField.ux,
            uy: sliceOut.macroField.uy,
            uz: sliceOut.macroField.uz,
            rho: sliceOut.macroField.rho,
            uInletLattice: uLat,
            windSpeedMps: state.windSpeed,
            fluid: state.fluid,
            rakeY: state.streamlineRakeY,
            rakeZ: state.streamlineRakeZ,
            skipSurfaceHeatmap: Boolean(sliceOut.surfaceGatherData),
            skipVortexIso: Boolean(sliceOut.vortexData),
          });
        }

        if (sliceOut.forceReadout) {
          latestForceReadout = sliceOut.forceReadout;
        }

        const shouldRefreshHud =
          forceNextHudRefresh || tNow - lastHudUpdateMs >= HUD_UPDATE_INTERVAL_MS;
        if (shouldRefreshHud) {
          forceNextHudRefresh = false;
          lastHudUpdateMs = tNow;

          const totalCells = latestVoxelResult.nx * latestVoxelResult.ny * latestVoxelResult.nz;
          const mlups = (totalCells * substepsPerFrame) / (dtSec * 1e6);
          hud.updateSolverSteps(sliceOut.stepCount, mlups, sliceOut.forceReadout);
          convergenceChart.updatePlot(sliceOut.forceReadout);

          if (sliceOut.forceReadout) {
            const frc = sliceOut.forceReadout;
            const aero = computeAerodynamicTelemetry({
              windSpeed: state.windSpeed,
              characteristicLength: currentMeshStats.characteristicLength,
              frontalArea: currentMeshStats.frontalArea,
              fluid: state.fluid,
              tunnel: state.tunnel,
            });

            // 1. Rocket Aerodynamic Stability Analysis
            const xcgWorld = state.transform.position.x + state.rocketXcgOffset;
            const stabReport = computeRocketStability(
              frc.centerOfPressureX,
              xcgWorld,
              currentMeshStats.characteristicLength
            );
            controlPanel.setRocketStability(stabReport);
            viewport.updateRocketStabilityMarker({
              visible: state.rocketStabilityEnabled,
              xcp: stabReport.xcpMeters,
              xcg: stabReport.xcgMeters,
              diameter: currentMeshStats.characteristicLength,
            });

            // 2. Building Roof Suction & Storm Ratings
            const stormReport = computeBuildingStormReport(
              frc.liftForceNewtons,
              state.windSpeed,
              state.fluid.density
            );
            controlPanel.setBuildingStormReport(stormReport);

            // 3. A/B Comparison Live Update
            if (baselineSnapshot) {
              const liveSnapshot: BaselineSnapshot = {
                id: 'run_b_live',
                label: `Run B (${currentModelName})`,
                timestamp: new Date().toISOString(),
                specimenName: currentModelName,
                windSpeedMps: state.windSpeed,
                frontalAreaM2: currentMeshStats.frontalArea,
                reynolds: aero.reynoldsNumber,
                cd: frc.meanCd,
                cl: frc.meanCl,
                cm: frc.pitchingMomentCm,
                dragForceN: frc.dragForceNewtons,
                liftForceN: frc.liftForceNewtons,
                centerOfPressureX: frc.centerOfPressureX,
              };
              const delta = computeABComparison(baselineSnapshot, liveSnapshot);
              controlPanel.setABComparison(delta);
            }
          }
        }
      }
    }
    requestAnimationFrame(tickSolverLoop);
  };
  requestAnimationFrame(tickSolverLoop);
}

bootstrapWindTunnelApp();
