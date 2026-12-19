import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import type { FluidPreset, GizmoMode, ModelTransform, SliceAxis, TunnelDimensions, VoxelVizMode, WindTunnelState } from '../core/types';
import { eventBus } from '../core/eventBus';
import { VoxelDebugVisualizer } from './voxelDebugView';
import { FlowSlicePlaneRenderer } from './slicePlane';
import type { VoxelGridResult } from '../geometry/voxelizer';
import type { FrontalAreaMaskResult } from '../geometry/frontalArea';
import type { MeshBVH } from '../geometry/bvh';
import { SurfaceHeatmapRenderer, type SurfaceHeatmapMode } from './surfaceHeatmap';
import { VortexIsoVisualizer, type CompactVortexGPUData } from './vortexIso';
import { StreamlineRenderer } from './streamlines';
import { PointProbeTool } from './pointProbe';

export class WindTunnelViewport {
  private container: HTMLElement;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;
  private orbitControls: OrbitControls;
  private transformControls: TransformControls;

  private tunnelGroup: THREE.Group;
  private groundPlaneGroup: THREE.Group;
  private windVectorsGroup: THREE.Group;
  private silhouettePreviewGroup: THREE.Group;
  private voxelVisualizer: VoxelDebugVisualizer;
  private flowSliceRenderer: FlowSlicePlaneRenderer;

  private activeMesh: THREE.Mesh | null = null;
  private activeWireframe: THREE.LineSegments | null = null;
  private boundingBoxHelper: THREE.BoxHelper | null = null;

  private windParticles: THREE.Points | null = null;
  private windParticleVelocities: Float32Array = new Float32Array(0);
  private currentWindSpeed = 25;
  private currentTunnel: TunnelDimensions = { length: 6.0, width: 2.8, height: 2.4 };
  private groundPlaneEnabled = false;

  private onTransformCallback?: (transform: ModelTransform) => void;
  private onTransformPreviewCallback?: (transform: ModelTransform) => void;

  // Lightweight 2-triangle textured silhouette quad on outlet plane (replaces duplicating high-poly STL)
  private silhouetteMesh: THREE.Mesh | null = null;
  private silhouetteTexture: THREE.DataTexture | null = null;
  private silhouetteRgbaBuf: Uint8Array<ArrayBuffer> | null = null;
  private silhouetteTexSize = 0;

  // Phase 5: Advanced 3D Aerodynamic Visualizers
  private surfaceHeatmap: SurfaceHeatmapRenderer;
  private vortexIso: VortexIsoVisualizer;
  private streamlineRenderer: StreamlineRenderer;
  private pointProbe: PointProbeTool;
  private lastAnimTimeSec = performance.now() / 1000;

  // Phase 6: Reusable Rocket Stability Visualizer markers (Xcp and Xcg)
  private stabilityGroup: THREE.Group;
  private stabLine: THREE.Line | null = null;
  private stabLinePositions: Float32Array | null = null;
  private stabCgMesh: THREE.Mesh | null = null;
  private stabCpMesh: THREE.Mesh | null = null;

  constructor(container: HTMLElement, initialState: WindTunnelState) {
    this.container = container;
    this.currentWindSpeed = initialState.windSpeed;
    this.currentTunnel = { ...initialState.tunnel };
    this.groundPlaneEnabled = initialState.groundPlaneEnabled;

    // 1. Scene setup
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a0d14);
    this.scene.fog = new THREE.FogExp2(0x0a0d14, 0.04);

    // 2. Camera setup
    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    this.camera = new THREE.PerspectiveCamera(45, width / height, 0.05, 100);
    this.camera.position.set(-2.6, 1.9, 4.2);

    // 3. Renderer setup
    // preserveDrawingBuffer is false for zero-copy swapchain presentation; PNG export calls renderNow() synchronously before capture.
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.needsUpdate = true;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.appendChild(this.renderer.domElement);

    // 4. Orbit & Transform Controls
    this.orbitControls = new OrbitControls(this.camera, this.renderer.domElement);
    this.orbitControls.enableDamping = true;
    this.orbitControls.dampingFactor = 0.06;
    this.orbitControls.target.set(0, 0, 0);

    this.transformControls = new TransformControls(this.camera, this.renderer.domElement);
    this.transformControls.setSize(0.85);
    this.transformControls.setMode(initialState.gizmoMode);
    this.transformControls.addEventListener('dragging-changed', (event) => {
      this.orbitControls.enabled = !event.value;
      // Commit heavy voxelization & frontal-area update only when user releases the gizmo
      if (!event.value && this.activeMesh && this.onTransformCallback) {
        this.emitCurrentTransform();
      }
    });
    this.transformControls.addEventListener('objectChange', () => {
      if (this.activeMesh) {
        this.clampModelToGroundIfEnabled();
        this.boundingBoxHelper?.update();
        this.markShadowDirty();
        this.emitTransformPreview();
      }
    });

    const gizmoHelper = this.transformControls.getHelper();
    this.scene.add(gizmoHelper);

    // 5. Studio Wind Tunnel Lighting
    this.setupLighting();

    // 6. Scene Groups
    this.tunnelGroup = new THREE.Group();
    this.groundPlaneGroup = new THREE.Group();
    this.windVectorsGroup = new THREE.Group();
    this.silhouettePreviewGroup = new THREE.Group();
    this.stabilityGroup = new THREE.Group();

    this.scene.add(this.tunnelGroup);
    this.scene.add(this.groundPlaneGroup);
    this.scene.add(this.windVectorsGroup);
    this.scene.add(this.silhouettePreviewGroup);
    this.scene.add(this.stabilityGroup);

    this.voxelVisualizer = new VoxelDebugVisualizer(this.scene);
    this.voxelVisualizer.setMode(initialState.voxelVizMode);
    this.voxelVisualizer.setSliceZFraction(initialState.voxelSliceZ);

    this.flowSliceRenderer = new FlowSlicePlaneRenderer(this.scene, initialState.tunnel);
    this.flowSliceRenderer.setVisible(initialState.flowSliceEnabled);
    this.flowSliceRenderer.updatePose(
      initialState.tunnel,
      initialState.flowSliceAxis,
      initialState.flowSlicePos
    );

    // Initialize Phase 5 3D Visualizers
    this.surfaceHeatmap = new SurfaceHeatmapRenderer();
    this.surfaceHeatmap.setMode(initialState.surfaceHeatmapMode);

    this.vortexIso = new VortexIsoVisualizer(this.scene);
    this.vortexIso.setEnabled(initialState.vortexTubesEnabled);
    this.vortexIso.setThreshold(initialState.vortexThreshold);

    this.streamlineRenderer = new StreamlineRenderer(this.scene);
    this.streamlineRenderer.setEnabled(initialState.streamlinesEnabled);
    this.streamlineRenderer.setRakePosition(initialState.streamlineRakeY, initialState.streamlineRakeZ);

    this.pointProbe = new PointProbeTool(this.container, this.scene, this.camera);
    this.pointProbe.setEnabled(initialState.probeEnabled);

    this.rebuildTunnelEnclosure(this.currentTunnel, this.groundPlaneEnabled);
    this.initAmbientWindParticles();

    // 7. Resize listener
    window.addEventListener('resize', () => this.onResize());
    eventBus.on('camera:reset', () => this.resetCamera());
    eventBus.on('gizmo:mode', (mode) => this.setGizmoMode(mode));

    this.animate();
  }

  private setupLighting(): void {
    const hemiLight = new THREE.HemisphereLight(0xffffff, 0xcfd8dc, 1.15);
    this.scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.7);
    keyLight.position.set(-3, 5, 4);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.width = 2048;
    keyLight.shadow.mapSize.height = 2048;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x94a3b8, 0.65);
    rimLight.position.set(4, -2, -3);
    this.scene.add(rimLight);
  }

  /**
   * Rebuilds the 3D Wind Tunnel test section box, inlet honeycomb grid, outlet plane,
   * and optional atmospheric ground floor.
   */
  public rebuildTunnelEnclosure(tunnel: TunnelDimensions, groundPlaneEnabled: boolean): void {
    this.currentTunnel = { ...tunnel };
    this.groundPlaneEnabled = groundPlaneEnabled;

    this.clearGroup(this.tunnelGroup);
    this.clearGroup(this.groundPlaneGroup);
    this.clearGroup(this.windVectorsGroup);

    const { length: L, height: H, width: W } = tunnel;

    // 1. Glass Wind Tunnel Test Section Box
    const boxGeom = new THREE.BoxGeometry(L, H, W);
    const edgesGeom = new THREE.EdgesGeometry(boxGeom);
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0x64748b,
      transparent: true,
      opacity: 0.5,
    });
    const wireframeBox = new THREE.LineSegments(edgesGeom, edgeMat);
    this.tunnelGroup.add(wireframeBox);

    // Subtle translucent acrylic walls
    const glassMat = new THREE.MeshPhysicalMaterial({
      color: 0xcbd5e1,
      transparent: true,
      opacity: 0.05,
      roughness: 0.1,
      side: THREE.BackSide,
      depthWrite: false,
    });
    const glassMesh = new THREE.Mesh(boxGeom, glassMat);
    this.tunnelGroup.add(glassMesh);

    // 2. Inlet Plane (-X) with Honeycomb Grid & Flow Arrows
    const inletX = -L / 2;
    const inletGrid = this.createRectGrid(W, H, 10, 8, 0x0284c7, 0.35);
    inletGrid.rotation.y = Math.PI / 2;
    inletGrid.position.set(inletX, 0, 0);
    this.tunnelGroup.add(inletGrid);

    // 3. Outlet Plane (+X) with Exit Frame
    const outletX = L / 2;
    const outletGrid = this.createRectGrid(W, H, 6, 6, 0xea580c, 0.25);
    outletGrid.rotation.y = Math.PI / 2;
    outletGrid.position.set(outletX, 0, 0);
    this.tunnelGroup.add(outletGrid);

    // 4. Inlet Velocity Profile Arrows (+X direction)
    const arrowRows = 3;
    const arrowCols = 3;
    for (let r = 0; r < arrowRows; r++) {
      for (let c = 0; c < arrowCols; c++) {
        const yFrac = (r + 0.5) / arrowRows; // 0..1 from bottom to top
        const y = -H / 2 + yFrac * H;
        const z = -W / 2 + ((c + 0.5) / arrowCols) * W;

        // If groundPlaneEnabled, show logarithmic atmospheric boundary layer velocity profile!
        const profileScale = groundPlaneEnabled ? Math.min(1.15, 0.45 + 0.75 * Math.pow(yFrac, 0.35)) : 1.0;
        const arrowLen = 0.45 * profileScale;

        const dir = new THREE.Vector3(1, 0, 0);
        const origin = new THREE.Vector3(inletX + 0.05, y, z);
        const arrow = new THREE.ArrowHelper(dir, origin, arrowLen, 0x0284c7, 0.12, 0.07);
        this.windVectorsGroup.add(arrow);
      }
    }

    // 5. Floor Reference Grid or Ground-Mounted No-Slip Atmospheric Floor
    const floorY = -H / 2;
    if (groundPlaneEnabled) {
      // Solid no-slip ground plate for sheds, tiny homes, and cars
      const groundGeom = new THREE.PlaneGeometry(L, W);
      const groundMat = new THREE.MeshStandardMaterial({
        color: 0x1e293b,
        roughness: 0.9,
        metalness: 0.05,
      });
      const groundMesh = new THREE.Mesh(groundGeom, groundMat);
      groundMesh.rotation.x = -Math.PI / 2;
      groundMesh.position.y = floorY + 0.001;
      groundMesh.receiveShadow = true;
      this.groundPlaneGroup.add(groundMesh);

      const groundGrid = this.createRectGrid(L, W, 24, 12, 0x475569, 0.45);
      groundGrid.rotation.x = -Math.PI / 2;
      groundGrid.position.y = floorY + 0.003;
      this.groundPlaneGroup.add(groundGrid);
    } else {
      // Freestream slip-wall subtle reference grid
      const floorGrid = this.createRectGrid(L, W, 18, 9, 0x334155, 0.5);
      floorGrid.rotation.x = -Math.PI / 2;
      floorGrid.position.y = floorY + 0.001;
      this.groundPlaneGroup.add(floorGrid);
    }

    this.clampModelToGroundIfEnabled();
    if (this.silhouetteMesh) {
      this.silhouetteMesh.position.x = this.currentTunnel.length / 2 - 0.005;
    }
    this.markShadowDirty();
  }

  private createRectGrid(
    width: number,
    height: number,
    segW: number,
    segH: number,
    color: number,
    opacity: number
  ): THREE.LineSegments {
    const points: number[] = [];
    const hw = width / 2;
    const hh = height / 2;

    for (let i = 0; i <= segW; i++) {
      const x = -hw + (i / segW) * width;
      points.push(x, -hh, 0, x, hh, 0);
    }
    for (let j = 0; j <= segH; j++) {
      const y = -hh + (j / segH) * height;
      points.push(-hw, y, 0, hw, y, 0);
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
    const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
    return new THREE.LineSegments(geom, mat);
  }

  private initAmbientWindParticles(): void {
    const count = 260;
    const positions = new Float32Array(count * 3);
    this.windParticleVelocities = new Float32Array(count);

    const { length: L, height: H, width: W } = this.currentTunnel;
    for (let i = 0; i < count; i++) {
      positions[i * 3] = (Math.random() - 0.5) * L;
      positions[i * 3 + 1] = (Math.random() - 0.5) * H * 0.92;
      positions[i * 3 + 2] = (Math.random() - 0.5) * W * 0.92;
      this.windParticleVelocities[i] = 0.8 + Math.random() * 0.4;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.PointsMaterial({
      color: 0x0284c7,
      size: 0.035,
      transparent: true,
      opacity: 0.65,
    });

    this.windParticles = new THREE.Points(geom, mat);
    this.scene.add(this.windParticles);
  }

  /**
   * Loads a THREE.BufferGeometry into the Wind Tunnel stage and attaches the interactive transform gizmo.
   */
  public setModelGeometry(geometry: THREE.BufferGeometry, transform: ModelTransform): void {
    if (this.activeWireframe) {
      this.activeWireframe.geometry.dispose();
      (this.activeWireframe.material as THREE.Material).dispose();
      this.activeWireframe = null;
    }
    if (this.activeMesh) {
      this.transformControls.detach();
      this.scene.remove(this.activeMesh);
      this.activeMesh.geometry.dispose();
      (this.activeMesh.material as THREE.Material).dispose();
      this.activeMesh = null;
    }
    if (this.boundingBoxHelper) {
      this.scene.remove(this.boundingBoxHelper);
      this.boundingBoxHelper.dispose();
      this.boundingBoxHelper = null;
    }

    const material = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      metalness: 0.28,
      roughness: 0.35,
      flatShading: false,
    });

    this.activeMesh = new THREE.Mesh(geometry, material);
    this.activeMesh.castShadow = true;
    this.activeMesh.receiveShadow = true;

    // Subtle CAD edge overlay only for low/medium-poly meshes (avoids multi-second CPU hang and heavy line draws on huge STLs)
    const indexAttr = geometry.getIndex();
    const posAttr = geometry.getAttribute('position');
    const triCount = indexAttr
      ? Math.floor(indexAttr.count / 3)
      : posAttr
      ? Math.floor(posAttr.count / 3)
      : 0;
    if (triCount > 0 && triCount <= 25000) {
      const edges = new THREE.EdgesGeometry(geometry, 28);
      const lineMat = new THREE.LineBasicMaterial({
        color: 0x0f172a,
        transparent: true,
        opacity: 0.35,
      });
      this.activeWireframe = new THREE.LineSegments(edges, lineMat);
      this.activeMesh.add(this.activeWireframe);
    }

    this.applyTransformToMesh(transform);
    this.scene.add(this.activeMesh);

    this.boundingBoxHelper = new THREE.BoxHelper(this.activeMesh, 0x0284c7);
    this.scene.add(this.boundingBoxHelper);

    this.transformControls.attach(this.activeMesh);
    this.surfaceHeatmap.setMesh(this.activeMesh);
    this.pointProbe.setTargets(this.activeMesh, this.flowSliceRenderer.getMesh(), this.currentTunnel);
    this.markShadowDirty();
  }

  /**
   * Renders the projected frontal silhouette (A_ref) onto the downstream (+X) outlet plane
   * using a single 2-triangle DataTexture quad built from the exact frontal-area coverage mask
   * (zero duplicate high-poly mesh draws per frame).
   */
  public updateProjectedSilhouetteFromMask(maskResult: FrontalAreaMaskResult | null): void {
    if (!maskResult || maskResult.mask.length === 0) {
      if (this.silhouetteMesh) {
        this.silhouetteMesh.visible = false;
      }
      return;
    }

    const { mask, gridResolution: n, minY, maxY, minZ, maxZ } = maskResult;
    const spanY = maxY - minY;
    const spanZ = maxZ - minZ;
    if (spanY <= 1e-6 || spanZ <= 1e-6) {
      if (this.silhouetteMesh) this.silhouetteMesh.visible = false;
      return;
    }

    // Downsample 512x512 16-bit mask -> 256x256 RGBA8 texture (or match n if smaller) for crisp, tiny texture upload
    const stride = n >= 512 ? 2 : 1;
    const texSize = Math.floor(n / stride);
    const totalPixels = texSize * texSize;

    if (!this.silhouetteRgbaBuf || this.silhouetteTexSize !== texSize) {
      this.silhouetteRgbaBuf = new Uint8Array(totalPixels * 4);
      this.silhouetteTexture?.dispose();
      this.silhouetteTexture = new THREE.DataTexture(
        this.silhouetteRgbaBuf,
        texSize,
        texSize,
        THREE.RGBAFormat
      );
      this.silhouetteTexture.magFilter = THREE.LinearFilter;
      this.silhouetteTexture.minFilter = THREE.LinearFilter;
      this.silhouetteTexSize = texSize;

      if (this.silhouetteMesh) {
        const mat = this.silhouetteMesh.material as THREE.MeshBasicMaterial;
        mat.map = this.silhouetteTexture;
        mat.needsUpdate = true;
      }
    }

    const rgba = this.silhouetteRgbaBuf;
    const maxCoverage = 16 * stride * stride;
    for (let ty = 0; ty < texSize; ty++) {
      const syBase = ty * stride;
      for (let tz = 0; tz < texSize; tz++) {
        const szBase = tz * stride;
        let covered = 0;
        for (let dy = 0; dy < stride; dy++) {
          const rowOff = (syBase + dy) * n + szBase;
          for (let dz = 0; dz < stride; dz++) {
            let v = mask[rowOff + dz];
            if (v === 0) continue;
            if (v === 0xffff) {
              covered += 16;
              continue;
            }
            v = v - ((v >> 1) & 0x5555);
            v = (v & 0x3333) + ((v >> 2) & 0x3333);
            v = (v + (v >> 4)) & 0x0f0f;
            covered += (v + (v >> 8)) & 0x1f;
          }
        }
        const pIdx = (ty * texSize + tz) * 4;
        rgba[pIdx] = 249;     // #f97316 R
        rgba[pIdx + 1] = 115; // #f97316 G
        rgba[pIdx + 2] = 22;  // #f97316 B
        rgba[pIdx + 3] = Math.round((covered / maxCoverage) * 76); // ~0.30 max alpha
      }
    }
    this.silhouetteTexture!.needsUpdate = true;

    if (!this.silhouetteMesh) {
      const planeGeom = new THREE.PlaneGeometry(1, 1);
      const silMat = new THREE.MeshBasicMaterial({
        map: this.silhouetteTexture,
        transparent: true,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      this.silhouetteMesh = new THREE.Mesh(planeGeom, silMat);
      // Local +X -> World +Z, Local +Y -> World +Y, facing into tunnel (-X)
      this.silhouetteMesh.rotation.y = -Math.PI / 2;
      this.silhouettePreviewGroup.add(this.silhouetteMesh);
    }

    const outletX = this.currentTunnel.length / 2 - 0.005;
    this.silhouetteMesh.position.set(outletX, 0.5 * (minY + maxY), 0.5 * (minZ + maxZ));
    this.silhouetteMesh.scale.set(spanZ, spanY, 1);
    this.silhouetteMesh.visible = true;
  }

  public setModelBVH(bvh: MeshBVH | null): void {
    this.pointProbe.setBVH(bvh);
  }

  private markShadowDirty(): void {
    this.renderer.shadowMap.needsUpdate = true;
  }

  public applyTransformToMesh(transform: ModelTransform): void {
    if (!this.activeMesh) return;
    this.activeMesh.position.set(transform.position.x, transform.position.y, transform.position.z);
    this.activeMesh.rotation.set(
      THREE.MathUtils.degToRad(transform.rotationDeg.x),
      THREE.MathUtils.degToRad(transform.rotationDeg.y),
      THREE.MathUtils.degToRad(transform.rotationDeg.z)
    );
    this.activeMesh.scale.set(transform.scale.x, transform.scale.y, transform.scale.z);
    this.clampModelToGroundIfEnabled();
    this.activeMesh.updateMatrixWorld();
    this.boundingBoxHelper?.update();
    this.markShadowDirty();
  }

  private clampModelToGroundIfEnabled(): void {
    if (!this.activeMesh || !this.groundPlaneEnabled) return;
    this.activeMesh.updateMatrixWorld();
    const box = new THREE.Box3().setFromObject(this.activeMesh);
    const floorY = -this.currentTunnel.height / 2;
    if (Math.abs(box.min.y - floorY) > 0.002) {
      this.activeMesh.position.y += floorY - box.min.y;
      this.activeMesh.updateMatrixWorld();
    }
  }

  public getCurrentTransform(): ModelTransform {
    if (!this.activeMesh) {
      return {
        position: { x: 0, y: 0, z: 0 },
        rotationDeg: { x: 0, y: 0, z: 0 },
        scale: { x: 1, y: 1, z: 1 },
      };
    }
    return {
      position: {
        x: Number(this.activeMesh.position.x.toFixed(3)),
        y: Number(this.activeMesh.position.y.toFixed(3)),
        z: Number(this.activeMesh.position.z.toFixed(3)),
      },
      rotationDeg: {
        x: Number(THREE.MathUtils.radToDeg(this.activeMesh.rotation.x).toFixed(1)),
        y: Number(THREE.MathUtils.radToDeg(this.activeMesh.rotation.y).toFixed(1)),
        z: Number(THREE.MathUtils.radToDeg(this.activeMesh.rotation.z).toFixed(1)),
      },
      scale: {
        x: Number(this.activeMesh.scale.x.toFixed(3)),
        y: Number(this.activeMesh.scale.y.toFixed(3)),
        z: Number(this.activeMesh.scale.z.toFixed(3)),
      },
    };
  }

  public setOnTransformChange(cb: (transform: ModelTransform) => void): void {
    this.onTransformCallback = cb;
  }

  public setOnTransformPreview(cb: (transform: ModelTransform) => void): void {
    this.onTransformPreviewCallback = cb;
  }

  private emitCurrentTransform(): void {
    if (this.onTransformCallback) {
      this.onTransformCallback(this.getCurrentTransform());
    }
  }

  private emitTransformPreview(): void {
    if (this.onTransformPreviewCallback) {
      this.onTransformPreviewCallback(this.getCurrentTransform());
    }
  }

  public setWindSpeed(speed: number): void {
    this.currentWindSpeed = speed;
  }

  public setGizmoMode(mode: GizmoMode): void {
    this.transformControls.setMode(mode);
  }

  public resetCamera(): void {
    this.camera.position.set(-2.6, 1.9, 4.2);
    this.orbitControls.target.set(0, 0, 0);
    this.orbitControls.update();
  }

  public getActiveGeometry(): THREE.BufferGeometry | null {
    return this.activeMesh ? this.activeMesh.geometry : null;
  }

  public getActiveWorldMatrix(): THREE.Matrix4 | undefined {
    if (!this.activeMesh) return undefined;
    this.activeMesh.updateMatrixWorld();
    return this.activeMesh.matrixWorld;
  }

  public updateVoxelVisualization(
    result: VoxelGridResult,
    mode: VoxelVizMode,
    sliceZFraction: number
  ): void {
    this.voxelVisualizer.setMode(mode);
    this.voxelVisualizer.setSliceZFraction(sliceZFraction);
    this.voxelVisualizer.update(result);

    // Make the STL mesh slightly translucent when inspecting the 3D q-Shell so interior/boundary voxels stand out
    if (this.activeMesh) {
      const mat = this.activeMesh.material as THREE.MeshStandardMaterial;
      if (mode === 'shell_3d') {
        mat.transparent = true;
        mat.opacity = 0.28;
      } else {
        mat.transparent = false;
        mat.opacity = 1.0;
      }
      mat.needsUpdate = true;
    }
  }

  public updateFlowSlicePose(
    tunnel: TunnelDimensions,
    axis: SliceAxis,
    slicePos: number,
    enabled: boolean,
    voxel?: VoxelGridResult | null
  ): void {
    this.flowSliceRenderer.setVisible(enabled);
    this.flowSliceRenderer.updatePose(tunnel, axis, slicePos, voxel);
  }

  public updateFlowSlicePixels(width: number, height: number, rgba: Uint8Array): void {
    this.flowSliceRenderer.updateSlicePixels(width, height, rgba);
  }

  // Phase 5: Advanced 3D Aerodynamic Visualizations Controls
  public setSurfaceHeatmapMode(mode: SurfaceHeatmapMode): void {
    this.surfaceHeatmap.setMode(mode);
  }

  public prepareSurfaceHeatmapMapping(voxel: VoxelGridResult): Uint32Array {
    return this.surfaceHeatmap.prepareSurfaceMapping(voxel, this.getActiveWorldMatrix());
  }

  public updateSurfaceHeatmapFromGathered(uxRhoPairs: Float32Array, uInletLattice: number): void {
    if (this.surfaceHeatmap.getMode() !== 'off') {
      this.surfaceHeatmap.updateFromGatheredCells(uxRhoPairs, uInletLattice);
    }
  }

  public updateVortexCoresFromGPU(voxel: VoxelGridResult, gpuData: CompactVortexGPUData): void {
    if (this.vortexIso.isEnabled()) {
      this.vortexIso.updateFromCompactGPU(voxel, gpuData);
    }
  }

  public setVortexTubes(enabled: boolean, threshold: number): void {
    this.vortexIso.setEnabled(enabled);
    this.vortexIso.setThreshold(threshold);
  }

  public setStreamlines(enabled: boolean, rakeY: number, rakeZ: number): void {
    this.streamlineRenderer.setEnabled(enabled);
    this.streamlineRenderer.setRakePosition(rakeY, rakeZ);
  }

  public setPointProbe(enabled: boolean): void {
    this.pointProbe.setEnabled(enabled);
  }

  public updateMacroVisualizations(params: {
    voxel: VoxelGridResult;
    ux: Float32Array;
    uy: Float32Array;
    uz: Float32Array;
    rho: Float32Array;
    uInletLattice: number;
    windSpeedMps: number;
    fluid: FluidPreset;
    rakeY?: number;
    rakeZ?: number;
    skipSurfaceHeatmap?: boolean;
    skipVortexIso?: boolean;
  }): void {
    if (!params.skipSurfaceHeatmap && this.surfaceHeatmap.getMode() !== 'off') {
      this.surfaceHeatmap.updateFromField({
        voxel: params.voxel,
        rho: params.rho,
        ux: params.ux,
        uInletLattice: params.uInletLattice,
        worldMatrix: this.getActiveWorldMatrix(),
      });
    }

    if (!params.skipVortexIso && this.vortexIso.isEnabled()) {
      this.vortexIso.update({
        voxel: params.voxel,
        ux: params.ux,
        uy: params.uy,
        uz: params.uz,
      });
    }

    if (this.streamlineRenderer.isEnabled()) {
      this.streamlineRenderer.updateFlow({
        voxel: params.voxel,
        ux: params.ux,
        uy: params.uy,
        uz: params.uz,
        rakeY: params.rakeY ?? 0,
        rakeZ: params.rakeZ ?? 0,
        uInletLattice: params.uInletLattice,
        tunnel: this.currentTunnel,
      });
    }

    if (this.pointProbe.isEnabled()) {
      this.pointProbe.updateFlowField(params);
    }
  }

  /**
   * Phase 6: Visualizes Rocket Aerodynamic Stability by rendering:
   * 1. Center of Gravity (X_cg) as an amber sphere
   * 2. Center of Pressure (X_cp) as a cyan targeting ring along the model centerline
   * 3. A dashed connecting line displaying the static margin
   * Reuses geometries and materials to avoid per-frame GPU allocation leaks.
   */
  public updateRocketStabilityMarker(params: {
    visible: boolean;
    xcp: number;
    xcg: number;
    diameter: number;
  }): void {
    this.stabilityGroup.visible = params.visible;
    if (!params.visible) return;

    const posY = this.activeMesh ? this.activeMesh.position.y : 0;
    const posZ = this.activeMesh ? this.activeMesh.position.z : 0;

    if (!this.stabLine || !this.stabLinePositions || !this.stabCgMesh || !this.stabCpMesh) {
      this.stabLinePositions = new Float32Array(6);
      const lineGeo = new THREE.BufferGeometry();
      lineGeo.setAttribute('position', new THREE.BufferAttribute(this.stabLinePositions, 3));
      const lineMat = new THREE.LineDashedMaterial({
        color: 0x38bdf8,
        dashSize: 0.04,
        gapSize: 0.02,
      });
      this.stabLine = new THREE.Line(lineGeo, lineMat);
      this.stabilityGroup.add(this.stabLine);

      // Unit-radius amber CG sphere (scaled dynamically)
      const cgGeo = new THREE.SphereGeometry(1.0, 16, 16);
      const cgMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b });
      this.stabCgMesh = new THREE.Mesh(cgGeo, cgMat);
      this.stabilityGroup.add(this.stabCgMesh);

      // Unit-radius cyan CP targeting ring (scaled dynamically)
      const cpGeo = new THREE.TorusGeometry(1.0, 0.08, 12, 32);
      const cpMat = new THREE.MeshBasicMaterial({ color: 0x06b6d4 });
      this.stabCpMesh = new THREE.Mesh(cpGeo, cpMat);
      this.stabCpMesh.rotation.y = Math.PI / 2;
      this.stabilityGroup.add(this.stabCpMesh);
    }

    this.stabLinePositions[0] = params.xcg;
    this.stabLinePositions[1] = posY;
    this.stabLinePositions[2] = posZ;
    this.stabLinePositions[3] = params.xcp;
    this.stabLinePositions[4] = posY;
    this.stabLinePositions[5] = posZ;
    (this.stabLine.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    this.stabLine.computeLineDistances();

    const cgRadius = Math.max(0.025, params.diameter * 0.07);
    this.stabCgMesh.position.set(params.xcg, posY, posZ);
    this.stabCgMesh.scale.setScalar(cgRadius);

    const cpRadius = Math.max(0.05, params.diameter * 0.22);
    this.stabCpMesh.position.set(params.xcp, posY, posZ);
    this.stabCpMesh.scale.setScalar(cpRadius);
  }

  /**
   * Forces an immediate, synchronous frame render to the WebGL canvas,
   * guaranteeing the drawing buffer is populated before snapshot capture.
   */
  public renderNow(): void {
    this.renderer.render(this.scene, this.camera);
  }

  /**
   * Returns the underlying WebGL/Three.js canvas for high-resolution report snapshots.
   */
  public getCanvas(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  private clearGroup(group: THREE.Group): void {
    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
      child.traverse((obj) => {
        const meshLike = obj as THREE.Mesh;
        if (meshLike.geometry && meshLike.geometry !== this.activeMesh?.geometry) {
          meshLike.geometry.dispose();
        }
        if (meshLike.material) {
          if (Array.isArray(meshLike.material)) {
            meshLike.material.forEach((m) => m.dispose());
          } else {
            meshLike.material.dispose();
          }
        }
      });
    }
  }

  private onResize(): void {
    const width = this.container.clientWidth || window.innerWidth;
    const height = this.container.clientHeight || window.innerHeight;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  private animate = (): void => {
    requestAnimationFrame(this.animate);

    // Animate ambient wind particles along +X proportional to wind speed
    if (this.windParticles) {
      const posAttr = this.windParticles.geometry.getAttribute('position') as THREE.BufferAttribute;
      const halfL = this.currentTunnel.length / 2;
      const step = Math.min(0.18, Math.max(0.004, this.currentWindSpeed * 0.0018));

      for (let i = 0; i < posAttr.count; i++) {
        let x = posAttr.getX(i) + step * this.windParticleVelocities[i];
        if (x > halfL) {
          x = -halfL;
        }
        posAttr.setX(i, x);
      }
      posAttr.needsUpdate = true;
    }

    this.orbitControls.update();

    const nowSec = performance.now() / 1000;
    const dt = Math.min(0.1, Math.max(1e-4, nowSec - this.lastAnimTimeSec));
    this.lastAnimTimeSec = nowSec;

    if (this.streamlineRenderer.isEnabled()) {
      this.streamlineRenderer.animateParticles(dt);
    }

    this.renderer.render(this.scene, this.camera);
  };
}
