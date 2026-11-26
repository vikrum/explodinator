"use client";

import { OrbitControls, Outlines, useGLTF } from "@react-three/drei";
import { Canvas, createPortal, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { Component, Fragment, Suspense, useEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { useViewer, type PartInfo } from "@/lib/viewerStore";

/** parts.json written by ml/parts postprocess. */
export interface PartsJson {
  parts: {
    id: string | number;
    face_count?: number;
    area?: number;
    area_frac?: number;
    centroid?: number[];
    bbox_min?: number[];
    bbox_max?: number[];
    has_cap?: boolean;
  }[];
  object_centroid?: number[];
  object_radius?: number;
  bbox_min?: number[];
  bbox_max?: number[];
}

export interface ViewerApi {
  /** Current view as a small WebP data URL (for library thumbnails). */
  captureThumbnail: (w?: number, h?: number) => string | null;
  /** One composite image per part: [highlighted in context | part alone], WebP data URLs. */
  renderPartImages: (size?: number) => { id: string; image: string }[];
}

const EXPLODE_K = 1.2;
const PART_RE = /^part_\d+$/;
const HIGHLIGHT = new THREE.Color("#ff7a1a");

export function partId(id: string | number) {
  return typeof id === "number" ? `part_${String(id).padStart(2, "0")}` : id;
}

interface MatState {
  mat: THREE.Material & { emissive?: THREE.Color; emissiveIntensity?: number; color?: THREE.Color };
  emissive: THREE.Color | null;
  emissiveIntensity: number;
  opacity: number;
  color: THREE.Color | null;
}

interface PartRuntime {
  id: string;
  index: number;
  node: THREE.Object3D;
  base: THREE.Vector3; // assembled local position
  localOffset: THREE.Vector3; // local-space offset at t = 1
  worldCentroid: THREE.Vector3;
  worldBox: THREE.Box3;
  meshes: THREE.Mesh[];
  mats: MatState[];
  level: number; // applied highlight level (-1 = unknown)
  info: PartInfo;
}

interface Setup {
  parts: PartRuntime[];
  center: THREE.Vector3;
  radius: number;
}

function findPartNode(o: THREE.Object3D | null): THREE.Object3D | null {
  while (o) {
    if (PART_RE.test(o.name)) return o;
    o = o.parent;
  }
  return null;
}

/** Find part nodes, clone materials per mesh, compute explode directions. Mutates `root` (our own clone). */
function setupParts(root: THREE.Object3D, pj: PartsJson | null): Setup {
  root.updateMatrixWorld(true);
  const nodes: THREE.Object3D[] = [];
  root.traverse((o) => {
    if (PART_RE.test(o.name) && !findPartNode(o.parent)) nodes.push(o);
  });
  // No part_* nodes (e.g. a raw TRELLIS mesh): treat each top-level mesh as a part.
  if (!nodes.length) {
    root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) {
        o.name = `part_${String(nodes.length).padStart(2, "0")}`;
        nodes.push(o);
      }
    });
  }
  nodes.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));

  const byId = new Map((pj?.parts ?? []).map((p) => [partId(p.id), p]));
  const objBox = new THREE.Box3().setFromObject(root);
  const sphere = objBox.getBoundingSphere(new THREE.Sphere());
  const center = pj?.object_centroid?.length === 3 ? new THREE.Vector3().fromArray(pj.object_centroid) : sphere.center.clone();
  const radius = pj?.object_radius && pj.object_radius > 0 ? pj.object_radius : Math.max(sphere.radius, 1e-3);

  // Longest axis of the whole object: fallback direction for parts sitting at the centre.
  const size = objBox.getSize(new THREE.Vector3());
  const longest = new THREE.Vector3(
    size.x >= size.y && size.x >= size.z ? 1 : 0,
    size.y > size.x && size.y >= size.z ? 1 : 0,
    size.z > size.x && size.z > size.y ? 1 : 0,
  );
  let centralCount = 0;

  const parts = nodes.map((node, index): PartRuntime => {
    const id = node.name;
    const meta = byId.get(id);
    const worldBox = new THREE.Box3().setFromObject(node);
    const worldCentroid = meta?.centroid?.length === 3 ? new THREE.Vector3().fromArray(meta.centroid) : worldBox.getCenter(new THREE.Vector3());

    const v = worldCentroid.clone().sub(center);
    let dir: THREE.Vector3;
    if (v.length() < 0.05 * radius) {
      const sign = Math.abs(v.dot(longest)) > 1e-6 * radius ? Math.sign(v.dot(longest)) : centralCount++ % 2 === 0 ? 1 : -1;
      dir = longest.clone().multiplyScalar(sign);
    } else {
      dir = v.normalize();
    }
    // World-space offset at t=1 → node's parent space.
    const parent = node.parent ?? root;
    const wBase = node.getWorldPosition(new THREE.Vector3());
    const p0 = parent.worldToLocal(wBase.clone());
    const p1 = parent.worldToLocal(wBase.clone().addScaledVector(dir, EXPLODE_K * radius));
    const localOffset = p1.sub(p0);

    const meshes: THREE.Mesh[] = [];
    const mats: MatState[] = [];
    node.traverse((o) => {
      const m = o as THREE.Mesh;
      if (!m.isMesh) return;
      meshes.push(m);
      const clone = (mat: THREE.Material) => {
        const c = mat.clone() as MatState["mat"];
        if (c.transparent) c.depthWrite = false; // lenses etc: avoid sorting artifacts
        mats.push({
          mat: c,
          emissive: c.emissive ? c.emissive.clone() : null,
          emissiveIntensity: c.emissiveIntensity ?? 1,
          opacity: c.opacity,
          color: c.color ? c.color.clone() : null,
        });
        return c;
      };
      m.material = Array.isArray(m.material) ? m.material.map(clone) : clone(m.material);
      if ((m.material as THREE.Material).transparent) m.renderOrder = 1;
    });

    return {
      id, index, node, base: node.position.clone(), localOffset, worldCentroid, worldBox, meshes, mats, level: -1,
      info: { id, index, faceCount: meta?.face_count ?? null, areaFrac: meta?.area_frac ?? null },
    };
  });
  return { parts, center, radius };
}

/** level: 0 none, 1 hover, 2 selected, 3 naming-render highlight. */
function applyHighlight(p: PartRuntime, level: number) {
  if (p.level === level) return;
  p.level = level;
  const intensity = [0, 0.25, 0.55, 0.9][level] ?? 0;
  for (const s of p.mats) {
    const m = s.mat;
    if (m.emissive && s.emissive) {
      if (level === 0) {
        m.emissive.copy(s.emissive);
        m.emissiveIntensity = s.emissiveIntensity;
      } else {
        m.emissive.copy(HIGHLIGHT);
        m.emissiveIntensity = intensity;
      }
    } else if (m.color && s.color) {
      m.color.copy(s.color).lerp(HIGHLIGHT, level === 0 ? 0 : intensity * 0.6);
    }
    if (m.transparent) m.opacity = level === 0 ? s.opacity : Math.max(s.opacity, 0.35 + 0.15 * level);
  }
}

function setExplodeT(parts: PartRuntime[], t: number) {
  for (const p of parts) p.node.position.copy(p.base).addScaledVector(p.localOffset, t);
}

function Environment() {
  const get = useThree((s) => s.get);
  useEffect(() => {
    const { gl, scene } = get();
    const pmrem = new THREE.PMREMGenerator(gl);
    const tex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    const prev = scene.environment;
    scene.environment = tex;
    return () => {
      scene.environment = prev;
      tex.dispose();
      pmrem.dispose();
    };
  }, [get]);
  return null;
}

function Model({
  glbUrl, partsJson, apiRef, onParts,
}: {
  glbUrl: string;
  partsJson: PartsJson | null;
  apiRef?: RefObject<ViewerApi | null>;
  onParts?: (parts: PartInfo[]) => void;
}) {
  const gltf = useGLTF(glbUrl);
  const get = useThree((s) => s.get);
  const controls = useThree((s) => s.controls);
  const [root] = useState(() => gltf.scene.clone(true));
  const setup = useMemo(() => setupParts(root, partsJson), [root, partsJson]);
  const tCur = useRef(0);
  const selected = useViewer((s) => s.selected);

  // Imperative API for thumbnails and part-naming renders.
  useEffect(() => {
    if (!apiRef) return;
    const { gl, scene, camera } = get();
    apiRef.current = {
      captureThumbnail: (w = 640, h = 480) => {
        try {
          const src = gl.domElement;
          const c = document.createElement("canvas");
          c.width = w;
          c.height = h;
          const ctx = c.getContext("2d")!;
          ctx.fillStyle = "#f4f4f5";
          ctx.fillRect(0, 0, w, h);
          // centre crop (~70% of the canvas), scaled to cover the thumbnail
          const s = Math.max(w / (src.width * 0.7), h / (src.height * 0.7));
          const sw = w / s, sh = h / s;
          ctx.drawImage(src, (src.width - sw) / 2, (src.height - sh) / 2, sw, sh, 0, 0, w, h);
          return c.toDataURL("image/webp", 0.85);
        } catch {
          return null;
        }
      },
      renderPartImages: (size = 384) => renderPartImages(setup, scene, camera as THREE.PerspectiveCamera, get().controls as unknown as OrbitControlsImpl | null, gl, size),
    };
    return () => {
      apiRef.current = null;
    };
  }, [apiRef, setup, get]);

  // Frame the camera and publish the part list once.
  useEffect(() => {
    const { center, radius } = setup;
    const cam = get().camera as THREE.PerspectiveCamera;
    cam.near = radius / 100;
    cam.far = radius * 200;
    cam.position.copy(center).add(new THREE.Vector3(0.55, 0.45, 1).normalize().multiplyScalar(radius * 3.1));
    cam.updateProjectionMatrix();
    const oc = get().controls as unknown as OrbitControlsImpl | null;
    if (oc) {
      oc.target.copy(center);
      oc.minDistance = radius * 0.3;
      oc.maxDistance = radius * 20;
      oc.update();
    } else {
      cam.lookAt(center);
    }
    const infos = setup.parts.map((p) => p.info);
    useViewer.getState().setParts(infos);
    onParts?.(infos);
  }, [setup, get, controls, onParts]);

  useFrame((_, dt) => {
    const { explode, selected, hovered } = useViewer.getState();
    const tPrev = tCur.current;
    tCur.current = THREE.MathUtils.damp(tCur.current, explode, 8, dt);
    if (Math.abs(tCur.current - explode) < 1e-4) tCur.current = explode;
    if (tCur.current !== tPrev) {
      // Dolly with the explosion so exploded parts stay in frame, preserving whatever
      // zoom the user chose: scale the camera's distance by the growth in extent.
      const oc = get().controls as unknown as OrbitControlsImpl | null;
      if (oc) {
        const extent = (t: number) => 1 + EXPLODE_K * t;
        const cam = get().camera;
        const off = cam.position.clone().sub(oc.target).multiplyScalar(extent(tCur.current) / extent(tPrev));
        const d = THREE.MathUtils.clamp(off.length(), oc.minDistance, oc.maxDistance);
        cam.position.copy(oc.target).add(off.setLength(d));
        oc.update();
      }
    }
    setExplodeT(setup.parts, tCur.current);
    for (const p of setup.parts) applyHighlight(p, p.id === selected ? 2 : p.id === hovered ? 1 : 0);
  });


  const onOver = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    const n = findPartNode(e.object);
    if (n) useViewer.getState().hover(n.name);
    document.body.style.cursor = "pointer";
  };
  const onOut = (e: ThreeEvent<PointerEvent>) => {
    const n = findPartNode(e.object);
    if (n && useViewer.getState().hovered === n.name) useViewer.getState().hover(null);
    document.body.style.cursor = "";
  };
  const onClick = (e: ThreeEvent<MouseEvent>) => {
    if (e.delta > 4) return; // was an orbit drag
    e.stopPropagation();
    const n = findPartNode(e.object);
    if (n) useViewer.getState().select(n.name);
  };

  const selectedPart = setup.parts.find((p) => p.id === selected);
  return (
    <>
      <primitive object={root} onPointerOver={onOver} onPointerOut={onOut} onClick={onClick} />
      {/* drei quirk: the non-"screenspace" branch is the one that offsets in clip space, so thickness is ~pixels. */}
      {selectedPart?.meshes.map((m) =>
        <Fragment key={m.uuid}>{createPortal(<Outlines thickness={3} color="#ff7a1a" renderOrder={2} />, m)}</Fragment>,
      )}
    </>
  );
}

/** Offscreen renders for Claude part naming (uses a temporary second renderer: no flicker, correct colours). */
function renderPartImages(
  setup: Setup,
  scene: THREE.Scene,
  mainCam: THREE.PerspectiveCamera,
  controls: OrbitControlsImpl | null,
  gl: THREE.WebGLRenderer,
  size: number,
) {
  const { parts, center, radius } = setup;
  const r2 = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  r2.setPixelRatio(1);
  r2.setSize(size, size, false);
  r2.setClearColor("#ffffff", 1);
  r2.outputColorSpace = gl.outputColorSpace;
  r2.toneMapping = gl.toneMapping;
  r2.toneMappingExposure = gl.toneMappingExposure;
  const cam = new THREE.PerspectiveCamera(35, 1, radius / 100, radius * 200);
  const target = controls?.target ?? center;
  const viewDir = mainCam.position.clone().sub(target).normalize();
  if (!Number.isFinite(viewDir.x) || viewDir.lengthSq() < 0.5) viewDir.set(0.55, 0.45, 1).normalize();
  const comp = document.createElement("canvas");
  comp.width = size * 2;
  comp.height = size;
  const ctx = comp.getContext("2d")!;
  const savedPos = parts.map((p) => p.node.position.clone());
  const savedVis = parts.map((p) => p.node.visible);
  const savedBg = scene.background;
  scene.background = null;
  const hidden: THREE.Object3D[] = [];
  // Hide non-model helpers (e.g. selection outline meshes) during capture.
  const partMeshes = new Set<THREE.Object3D>(parts.flatMap((p) => p.meshes));
  scene.traverse((o) => {
    if (o.visible && (o as THREE.Mesh).isMesh && !partMeshes.has(o)) {
      o.visible = false;
      hidden.push(o);
    }
  });
  const frame = (box: THREE.Box3) => {
    const s = box.getBoundingSphere(new THREE.Sphere());
    const dist = (Math.max(s.radius, radius * 0.02) / Math.sin(THREE.MathUtils.degToRad(cam.fov / 2))) * 1.1;
    cam.position.copy(s.center).addScaledVector(viewDir, dist);
    cam.near = dist / 100;
    cam.far = dist * 10;
    cam.lookAt(s.center);
    cam.updateProjectionMatrix();
  };
  const out: { id: string; image: string }[] = [];
  try {
    setExplodeT(parts, 0.35);
    scene.updateMatrixWorld(true);
    const allBox = new THREE.Box3();
    for (const p of parts) allBox.expandByObject(p.node);
    for (const p of parts) {
      // Left: whole (slightly exploded) object, this part highlighted.
      for (const q of parts) {
        q.node.visible = true;
        applyHighlight(q, q === p ? 3 : 0);
      }
      frame(allBox);
      r2.render(scene, cam);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, comp.width, comp.height);
      ctx.drawImage(r2.domElement, 0, 0, size, size);
      // Right: the part alone, unhighlighted, framed tight.
      for (const q of parts) q.node.visible = q === p;
      applyHighlight(p, 0);
      frame(new THREE.Box3().setFromObject(p.node));
      r2.render(scene, cam);
      ctx.drawImage(r2.domElement, size, 0, size, size);
      ctx.strokeStyle = "#d4d4d8";
      ctx.beginPath();
      ctx.moveTo(size + 0.5, 0);
      ctx.lineTo(size + 0.5, size);
      ctx.stroke();
      out.push({ id: p.id, image: comp.toDataURL("image/webp", 0.85) });
    }
  } finally {
    parts.forEach((p, i) => {
      p.node.position.copy(savedPos[i]);
      p.node.visible = savedVis[i];
      p.level = -1; // force re-apply on next frame
    });
    for (const o of hidden) o.visible = true;
    scene.background = savedBg;
    r2.dispose();
    r2.forceContextLoss();
  }
  return out;
}

export default function ExplodedViewer({
  glbUrl, partsJsonUrl, apiRef, onParts, onError,
}: {
  glbUrl: string;
  partsJsonUrl: string | null;
  apiRef?: RefObject<ViewerApi | null>;
  onParts?: (parts: PartInfo[]) => void;
  onError?: (msg: string) => void;
}) {
  const [partsJson, setPartsJson] = useState<PartsJson | null | undefined>(partsJsonUrl ? undefined : null);
  const down = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    if (!partsJsonUrl) return;
    let alive = true;
    fetch(partsJsonUrl)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => alive && setPartsJson(j as PartsJson | null))
      .catch(() => alive && setPartsJson(null));
    return () => {
      alive = false;
    };
  }, [partsJsonUrl]);

  useEffect(() => () => useViewer.getState().reset(), []);

  return (
    <div
      className="relative h-full w-full"
      onPointerDown={(e) => (down.current = { x: e.clientX, y: e.clientY })}
    >
      <Canvas
        gl={{ preserveDrawingBuffer: true, antialias: true }}
        dpr={[1, 2]}
        camera={{ fov: 40, position: [0, 0, 3] }}
        onPointerMissed={(e) => {
          const d = down.current;
          if (d && Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4) return;
          useViewer.getState().select(null);
        }}
      >
        <color attach="background" args={["#f4f4f5"]} />
        <ambientLight intensity={0.35} />
        <directionalLight position={[3, 5, 4]} intensity={1.6} />
        <directionalLight position={[-4, 2, -3]} intensity={0.5} />
        <Environment />
        <OrbitControls makeDefault enableDamping dampingFactor={0.12} />
        <Suspense fallback={null}>
          {partsJson !== undefined && (
            <ErrorCatcher onError={onError}>
              <Model glbUrl={glbUrl} partsJson={partsJson} apiRef={apiRef} onParts={onParts} />
            </ErrorCatcher>
          )}
        </Suspense>
      </Canvas>
    </div>
  );
}

class ErrorCatcher extends Component<{ onError?: (m: string) => void; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch(err: unknown) {
    this.props.onError?.(`Could not load the 3D model: ${err instanceof Error ? err.message : String(err)}`);
  }
  render() {
    return this.state.failed ? null : this.props.children;
  }
}
