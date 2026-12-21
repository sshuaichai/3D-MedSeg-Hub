// Unified 13-Mode Ultra-Fast WebGL2 3D Rendering Engine for 3D MedSeg Hub
// Shared by Workspace 3D Viewer (viewer3d.js) and 3D Rendering Gallery (gallery3d.js).
// - ONE single compiled WebGL2 shader program (`medseg_rad60`) controlled purely by uniforms ->
//   ZERO shader recompiles on mode switch, < 1 ms instant switching, 60 FPS orbit.
// - Full compatibility with hardware VR clippingPlanes, DoubleSide cut interiors,
//   organ visibility/opacity, Nature/Radiology palettes, and dark (#000000) / light (#FFFFFF) backgrounds.

export const RENDER_MODES_3D = [
  { id: "cinematic",    label: "电影级",   title: "3D · 电影级",   badge: "电影级 PBR",   shaderMode: 0, group: "core", desc: "Radiology 电影级软阴影 + 次表面散射 + 清漆 PBR" },
  { id: "solid",        label: "实体",     title: "3D · 实体",     badge: "实体手术",     shaderMode: 0, group: "core", desc: "清晰缎面实体解剖，脏器与骨骼边界分明" },
  { id: "shell",        label: "透壳",     title: "3D · 透壳",     badge: "透壳解剖",     shaderMode: 0, group: "core", desc: "半透明外壳凸显内部血管与病灶" },
  { id: "vascular",     label: "血管骨",   title: "3D · 血管骨",   badge: "血管骨骼",     shaderMode: 0, group: "core", desc: "隔离显示骨骼、大血管与病灶" },
  { id: "wireframe",    label: "网格",     title: "3D · 网格",     badge: "三维线框",     shaderMode: 8, group: "core", desc: "纯三维透视拓扑线框网格" },
  { id: "xray",         label: "X光透视",  title: "3D · X光透视",  badge: "X光透视",      shaderMode: 1, group: "pro",  desc: "菲涅尔边缘发光透视（黑底荧光透视 / 白底临床胶片）" },
  { id: "clay",         label: "黏土雕塑", title: "3D · 黏土雕塑", badge: "黏土雕塑",     shaderMode: 2, group: "pro",  desc: "Blender/Nature 暖象牙哑光雕塑 + 凹槽明暗，专注纯三维形态" },
  { id: "toon",         label: "医学插画", title: "3D · 医学插画", badge: "医学插画",     shaderMode: 3, group: "pro",  desc: "Netter/NEJM 分层卡通着墨 + 锐利轮廓描边" },
  { id: "lesion_focus", label: "病灶聚焦", title: "3D · 病灶聚焦", badge: "病灶聚焦",     shaderMode: 4, group: "pro",  desc: "正常脏器淡化为幽灵玻璃，高亮凸显病灶/肿瘤与大血管" },
  { id: "metallic",     label: "金属光泽", title: "3D · 金属光泽", badge: "缎面金属",     shaderMode: 5, group: "pro",  desc: "高反射手术级缎面镀铬质感，强化表面起伏与血管分叉" },
  { id: "depth",        label: "深度热图", title: "3D · 深度热图", badge: "深度热图",     shaderMode: 6, group: "pro",  desc: "视图空间景深 Turbo 色谱，一眼分辨前后重叠层次" },
  { id: "curvature",    label: "法线曲率", title: "3D · 法线曲率", badge: "法线曲率",     shaderMode: 7, group: "pro",  desc: "屏幕空间曲率浮雕 + 法线珠光，凸显脑沟/骨裂/结节分叶" },
  { id: "surface_wire", label: "实面线框", title: "3D · 实面线框", badge: "实面线框",     shaderMode: 0, group: "pro",  desc: "实体 PBR 表面叠加细腻三角线框，兼顾形态与网格精度" },
];

export const RENDER_MODE_MAP = Object.fromEntries(RENDER_MODES_3D.map((m) => [m.id, m]));
export const RENDER_MODE_IDS = RENDER_MODES_3D.map((m) => m.id);

export const SSS_TISSUES = new Set([
  "liver", "heart", "kidney", "spleen", "aorta", "vein",
  "pancreas", "stomach", "gallbladder", "gland", "lesion", "enhance", "brain_shell",
  "renal_tumor", "cardiac_lv", "cardiac_rv", "cardiac_myo", "cardiac_la",
  "liver_s1", "liver_s2", "liver_s3", "liver_s4", "liver_s5", "liver_s6", "liver_s7", "liver_s8",
]);

export function isLightHexColor(hexColor) {
  const hex = typeof hexColor === "string" && /^#[0-9a-fA-F]{6}$/.test(hexColor.trim())
    ? hexColor.trim()
    : "#000000";
  const r = parseInt(hex.slice(1, 3), 16) / 255;
  const g = parseInt(hex.slice(3, 5), 16) / 255;
  const b = parseInt(hex.slice(5, 7), 16) / 255;
  return 0.299 * r + 0.587 * g + 0.114 * b > 0.62;
}

export function cycleRenderModeId(currentId, delta = 1) {
  const idx = RENDER_MODE_IDS.indexOf(currentId);
  const start = idx >= 0 ? idx : 0;
  const next = (start + delta + RENDER_MODE_IDS.length) % RENDER_MODE_IDS.length;
  return RENDER_MODE_IDS[next];
}

/**
 * Project the 8 corners of `bounds` onto the camera forward axis to compute tight
 * front-to-back view-space depth [near, far], ensuring full-spectrum Turbo colormap
 * even for thin anterior-posterior anatomy (e.g. ribcage/thorax).
 */
export function computeTightDepthRange(THREE, camera, bounds, fallbackRadius = 1.0) {
  if (!THREE || !camera || !bounds || bounds.isEmpty()) {
    return { near: 0.5, far: Math.max(1.5, fallbackRadius * 4.0) };
  }
  const camPos = camera.position;
  const fwd = new THREE.Vector3();
  camera.getWorldDirection(fwd);
  const min = bounds.min;
  const max = bounds.max;
  let dMin = Infinity;
  let dMax = -Infinity;
  const pt = new THREE.Vector3();
  for (let ix = 0; ix < 2; ix++) {
    for (let iy = 0; iy < 2; iy++) {
      for (let iz = 0; iz < 2; iz++) {
        pt.set(ix ? max.x : min.x, iy ? max.y : min.y, iz ? max.z : min.z);
        const proj = pt.sub(camPos).dot(fwd);
        if (proj < dMin) dMin = proj;
        if (proj > dMax) dMax = proj;
      }
    }
  }
  if (!Number.isFinite(dMin) || !Number.isFinite(dMax) || dMax - dMin < 1e-4) {
    return { near: 0.5, far: Math.max(1.5, fallbackRadius * 4.0) };
  }
  const span = dMax - dMin;
  // Shrink slightly inward (8%) so extreme corners don't compress organ contrast
  return {
    near: Math.max(0.05, dMin + span * 0.08),
    far: Math.max(0.15, dMax - span * 0.08),
  };
}

/**
 * Attach unified 13-mode WebGL2 shader uniforms & fragment hook to any MeshPhysicalMaterial.
 * All mode switching mutates `mat.userData.radUniforms` in O(1) without shader recompilation.
 */
export function attachUnified3DShader(THREE, mat, extras = {}, isTrans = false, ambientScale = 1.0) {
  const matKey = String(extras?.mat_key || "other");
  const isSSS = SSS_TISSUES.has(matKey);
  const rawRim = Number(extras?.rim_strength ?? 0.14);
  // Store BOTH opaque and translucent intrinsic rim/SSS strengths so switching presets
  // never permanently bakes initial-load transparency into the material!
  const baseRimOpaque = Math.min(rawRim * 0.60, 0.20);
  const baseRimTrans = Math.min(rawRim * 0.45, 0.65);
  const rimP = Number(extras?.rim_power ?? 3.2);
  const baseRimAlphaTrans = Math.min(Number(extras?.rim_alpha ?? 0.18) * 0.65, 0.34);
  const tint = Array.isArray(extras?.rim_tint) ? extras.rim_tint : [0.92, 0.96, 1.0];
  const baseSssOpaque = isSSS ? 0.16 : 0.0;

  const uniforms = {
    uRimColor:    { value: new THREE.Color(tint[0], tint[1], tint[2]) },
    uRimStrength: { value: isTrans ? baseRimTrans : baseRimOpaque },
    uRimPower:    { value: rimP },
    uRimAlpha:    { value: isTrans ? baseRimAlphaTrans : 0.0 },
    uSssStrength: { value: isTrans ? 0.0 : baseSssOpaque },
    uRenderMode:  { value: 0.0 },   // 0=PBR, 1=XRay, 2=Clay, 3=Toon, 4=LesionFocus, 5=Metallic, 6=Depth, 7=Curvature
    uBgIsLight:   { value: 0.0 },   // 0.0=dark bg, 1.0=light/white bg
    uDepthNear:   { value: 1.0 },
    uDepthFar:    { value: 6.0 },
    uFocusBoost:  { value: 0.0 },   // 1.0=highlighted lesion/vessel in lesion_focus, 0.0=ghost organ
    uOpacityScale:{ value: 1.0 },   // 0.05..1.0 linear slider multiplier applied AFTER full-strength Fresnel cap
  };

  mat.userData.radUniforms = uniforms;
  mat.userData.baseRimOpaque = baseRimOpaque;
  mat.userData.baseRimTrans = baseRimTrans;
  mat.userData.baseRimAlpha = baseRimAlphaTrans;
  mat.userData.baseSssStrength = baseSssOpaque;
  mat.envMapIntensity = 0.85 * Math.max(0.25, Math.min(1.8, ambientScale));

  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.fragmentShader =
      `
      uniform vec3 uRimColor;
      uniform float uRimStrength;
      uniform float uRimPower;
      uniform float uRimAlpha;
      uniform float uSssStrength;
      uniform float uRenderMode;
      uniform float uBgIsLight;
      uniform float uDepthNear;
      uniform float uDepthFar;
      uniform float uFocusBoost;
      uniform float uOpacityScale;

      vec3 _medsegTurbo(float x) {
        x = clamp(x, 0.0, 1.0);
        const vec4 kR = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
        const vec4 kG = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
        const vec4 kB = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
        const vec2 kR2 = vec2(-152.94239396, 59.28637943);
        const vec2 kG2 = vec2(4.27729857, 2.82956604);
        const vec2 kB2 = vec2(-89.90310912, 27.34824973);
        vec4 v4 = vec4(1.0, x, x * x, x * x * x);
        vec2 v2 = v4.zw * v4.z;
        return clamp(vec3(
          dot(v4, kR) + dot(v2, kR2),
          dot(v4, kG) + dot(v2, kG2),
          dot(v4, kB) + dot(v2, kB2)
        ), 0.0, 1.0);
      }
      ` + shader.fragmentShader;

    shader.fragmentShader = shader.fragmentShader.replace(
      "#include <emissivemap_fragment>",
      `
      #include <emissivemap_fragment>
      vec3 _fN = normalize(normal);
      if (!gl_FrontFacing) {
        _fN = -_fN;
        diffuseColor.rgb *= 0.78;
      }
      vec3 _fV = normalize(vViewPosition);
      float _fNdV = clamp(abs(dot(_fN, _fV)), 0.0, 1.0);
      float _fRim = pow(1.0 - _fNdV, uRimPower);
      if (uRenderMode < 0.5 || (uRenderMode > 3.5 && uRenderMode < 5.5)) {
        totalEmissiveRadiance += uRimColor * (uRimStrength * _fRim);
        if (uSssStrength > 0.001) {
          float _sssWrap = pow(1.0 - _fNdV, 1.8) * (0.35 + 0.65 * clamp(_fN.y * 0.5 + 0.5, 0.0, 1.0));
          totalEmissiveRadiance += diffuseColor.rgb * vec3(1.15, 0.42, 0.28) * (uSssStrength * _sssWrap);
        }
        diffuseColor.a = clamp(diffuseColor.a + uRimAlpha * pow(1.0 - _fNdV, 2.0), 0.0, 0.90);
      }
      `
    );

    shader.fragmentShader = shader.fragmentShader.replace(
      "#include <opaque_fragment>",
      `
      if (uRenderMode > 0.5) {
        vec3 _mN = normalize(normal);
        if (!gl_FrontFacing) _mN = -_mN;
        vec3 _mV = normalize(vViewPosition);
        float _mNdV = clamp(abs(dot(_mN, _mV)), 0.0, 1.0);
        float _mF = pow(1.0 - _mNdV, 1.85);
        vec3 _kDir = normalize(vec3(-0.45, 0.68, 0.58));
        vec3 _rDir = normalize(vec3(0.55, 0.28, -0.78));
        float _kDiff = clamp(dot(_mN, _kDir) * 0.5 + 0.5, 0.0, 1.0);
        float _rDiff = clamp(dot(_mN, _rDir), 0.0, 1.0);

        if (uRenderMode < 1.5) {
          // 1: X-Ray Fresnel Radiographic Glass (luminous fluoroscopy on dark bg / high-contrast clinical film on white bg)
          // For X-Ray, diffuseColor.a carries pure un-scaled baseOp; cap full-strength Fresnel FIRST, then multiply uOpacityScale!
          if (uBgIsLight > 0.5) {
            float _fFilm = pow(1.0 - _mNdV, 1.35);
            float _xAlpha = clamp((0.26 + 0.88 * _fFilm) * diffuseColor.a * 1.42, 0.0, 0.96) * uOpacityScale;
            vec3 _deepInk = mix(vec3(0.014, 0.048, 0.115), diffuseColor.rgb * 0.16, 0.30);
            vec3 _midFilm = vec3(0.14, 0.24, 0.36);
            outgoingLight = mix(_midFilm, _deepInk, clamp(0.32 + 0.82 * _fFilm, 0.0, 1.0));
            diffuseColor.a = _xAlpha;
          } else {
            float _xAlpha = clamp((0.12 + 0.92 * _mF) * diffuseColor.a * 1.35, 0.0, 0.95) * uOpacityScale;
            vec3 _glowCol = mix(vec3(0.28, 0.86, 1.0), diffuseColor.rgb * 1.45 + vec3(0.18, 0.32, 0.42), 0.46);
            outgoingLight = _glowCol * (0.28 + 1.35 * _mF + 0.25 * _kDiff);
            diffuseColor.a = _xAlpha;
          }
        } else if (uRenderMode < 2.5) {
          // 2: Blender / Nature Studio Clay (warm ivory sculpture + soft hemisphere & cavity shading)
          vec3 _clayBase = mix(vec3(0.84, 0.79, 0.72), vec3(0.76, 0.71, 0.65), uBgIsLight);
          vec3 _albedo = mix(_clayBase, diffuseColor.rgb * 0.92 + vec3(0.12), 0.14);
          float _hemi = 0.52 + 0.48 * clamp(_mN.y * 0.5 + 0.5, 0.0, 1.0);
          float _key = pow(_kDiff, 1.25);
          float _crevice = 0.74 + 0.26 * _mNdV;
          float _rim = pow(1.0 - _mNdV, 2.8) * (uBgIsLight > 0.5 ? 0.12 : 0.26);
          outgoingLight = _albedo * ((0.24 * _hemi + 0.76 * _key) * _crevice) + vec3(0.95, 0.92, 0.88) * _rim;
          if (!gl_FrontFacing) outgoingLight *= 0.72;
        } else if (uRenderMode < 3.5) {
          // 3: Netter / NEJM Medical Illustration (3-band cel shading + crisp Fresnel ink contour)
          float _q = _kDiff > 0.76 ? 1.00 : (_kDiff > 0.44 ? 0.72 : 0.44);
          vec3 _cel = diffuseColor.rgb * (0.22 + 0.86 * _q) + vec3(0.14) * step(0.86, _kDiff) * _mNdV;
          float _inkEdge = 1.0 - smoothstep(0.18, 0.33, _mNdV);
          vec3 _inkCol = uBgIsLight > 0.5 ? vec3(0.08, 0.10, 0.13) : vec3(0.04, 0.07, 0.11);
          outgoingLight = mix(_cel, _inkCol, _inkEdge * 0.86);
          if (uBgIsLight < 0.5) {
            outgoingLight += vec3(0.88, 0.94, 1.0) * (pow(1.0 - _mNdV, 4.2) * 0.24);
          }
        } else if (uRenderMode < 4.5) {
          // 4: Lesion / Vessel Focus Spotlight (ghost desaturated organs + vivid glossy targets)
          if (uFocusBoost < 0.5) {
            float _luma = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114));
            vec3 _ghost = mix(vec3(_luma), vec3(0.55, 0.66, 0.76), 0.42);
            outgoingLight = _ghost * (0.45 + 0.55 * _kDiff) + vec3(0.75, 0.88, 1.0) * (_mF * 0.35);
          } else {
            outgoingLight = outgoingLight * 1.12 + diffuseColor.rgb * (_mF * 0.22);
          }
        } else if (uRenderMode > 5.5 && uRenderMode < 6.5) {
          // 6: View-Space Depth / Turbo Colormap (Three.js vViewPosition = -mvPosition, so vViewPosition.z is positive depth!)
          float _zDist = max(0.01, vViewPosition.z);
          float _t = 1.0 - clamp((_zDist - uDepthNear) / max(uDepthFar - uDepthNear, 0.05), 0.0, 1.0);
          vec3 _turboSrgb = _medsegTurbo(0.06 + 0.88 * _t);
          vec3 _turboLin = pow(_turboSrgb, vec3(2.2));
          float _shade = 0.34 + 0.66 * pow(_kDiff, 1.15) + 0.16 * pow(1.0 - _mNdV, 2.2);
          outgoingLight = _turboLin * _shade;
          if (!gl_FrontFacing) outgoingLight *= 0.65;
        } else if (uRenderMode > 6.5 && uRenderMode < 7.5) {
          // 7: Signed Screen-Space Mean Curvature + Cavity Relief (deep indigo crevices, slate-teal flats, bright amber-gold convex ridges)
          vec3 _dNx = dFdx(_mN);
          vec3 _dNy = dFdy(_mN);
          float _signedCurv = clamp((_dNx.x + _dNy.y) * 4.5, -1.0, 1.0);
          float _ridge = smoothstep(0.08, 0.85, _signedCurv);
          float _valley = smoothstep(0.08, 0.85, -_signedCurv);
          vec3 _flatCol = mix(vec3(0.05, 0.22, 0.34), vec3(0.14, 0.44, 0.52), _kDiff);
          vec3 _ridgeCol = vec3(0.92, 0.68, 0.26);
          vec3 _valleyCol = vec3(0.015, 0.04, 0.11);
          vec3 _cCol = mix(_flatCol, _ridgeCol, _ridge * 0.82);
          _cCol = mix(_cCol, _valleyCol, _valley * 0.85);
          outgoingLight = _cCol * (0.45 + 0.75 * pow(_kDiff, 1.1)) + vec3(0.16, 0.38, 0.52) * pow(1.0 - _mNdV, 2.8);
          if (!gl_FrontFacing) outgoingLight *= 0.65;
        } else if (uRenderMode > 7.5) {
          // 8: Pure Architectural CAD Wireframe (translucent see-through holographic lattice -> unmistakable wireframe!)
          float _edgeW = clamp(0.20 + 0.78 * pow(1.0 - _mNdV, 1.45), 0.16, 0.92);
          if (uBgIsLight > 0.5) {
            outgoingLight = mix(vec3(0.02, 0.12, 0.26), diffuseColor.rgb * 0.38, 0.48);
            diffuseColor.a = clamp(_edgeW * diffuseColor.a * 0.62, 0.0, 0.76);
          } else {
            outgoingLight = mix(vec3(0.14, 0.78, 1.0), diffuseColor.rgb * 1.45, 0.44) * (0.55 + 0.65 * _edgeW);
            diffuseColor.a = clamp(_edgeW * diffuseColor.a * 0.55, 0.0, 0.72);
          }
        }
      }
      #include <opaque_fragment>
      `
    );
  };

  // Single unified cache key -> ZERO ANGLE shader recompiles across all 13 rendering modes!
  mat.customProgramCacheKey = () => "medseg_rad60_unified";
  mat.needsUpdate = true;
}

/**
 * Helper to ensure or toggle lightweight zero-VRAM wireframe overlay child for `surface_wire`.
 */
export function syncWireOverlay(THREE, obj, enabled, isLightBg, clippingPlanes) {
  let wire = obj.userData._wireOverlay || null;
  if (!enabled) {
    if (wire) wire.visible = false;
    return;
  }
  if (!wire) {
    const wMat = new THREE.MeshBasicMaterial({
      color: isLightBg ? 0x1e293b : 0xdbeafe,
      wireframe: true,
      transparent: true,
      opacity: isLightBg ? 0.24 : 0.22,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
      clippingPlanes: clippingPlanes || null,
    });
    wire = new THREE.Mesh(obj.geometry, wMat);
    wire.name = "__medseg_wire_overlay";
    wire.userData.isWireOverlay = true;
    wire.renderOrder = 4;
    obj.add(wire);
    obj.userData._wireOverlay = wire;
  } else {
    wire.visible = true;
    wire.material.color.setHex(isLightBg ? 0x1e293b : 0xdbeafe);
    wire.material.opacity = isLightBg ? 0.24 : 0.22;
    wire.material.clippingPlanes = clippingPlanes || null;
  }
}

/**
 * Compute per-mesh opacity, material PBR knobs, and shader uniforms for any of the 13 modes.
 */
export function applyUnifiedPresetToMesh(THREE, obj, opts) {
  const {
    preset = "cinematic",
    opacityScale = 1.0,
    hasClip = false,
    clippingPlanes = null,
    isLightBg = false,
    ambientScale = 1.0,
    depthNear = 1.0,
    depthFar = 5.0,
    hasAnyFocusTarget = false,
  } = opts || {};

  const meta = RENDER_MODE_MAP[preset] || RENDER_MODE_MAP.cinematic;
  const mat = obj.material;
  if (!mat) return { visible: false, effOp: 0 };

  const rawTier = String(obj.userData.tier || "").trim();
  const tier = rawTier || "organ";
  const isCtx = obj.userData.labelId === -2001;
  const opMap = obj.userData.opPresets || {};
  let baseOp = opMap[preset];

  if (preset === "vascular") {
    // Strictly isolate skeleton, vessels & lesions on tagged multi-organ scenes,
    // while preserving untagged gallery single-mask meshes (`!rawTier`) so they never vanish!
    const isVascBone = !rawTier || tier === "vessel" || tier === "lesion" || tier === "bone";
    baseOp = isCtx ? 0.0 : (isVascBone ? 1.0 : 0.0);
  } else if (baseOp === undefined || baseOp === null) {
    if (preset === "solid" || preset === "wireframe" || preset === "clay" || preset === "toon" || preset === "metallic" || preset === "surface_wire") {
      baseOp = isCtx ? 0.16 : 1.0;
    } else if (preset === "depth" || preset === "curvature") {
      baseOp = isCtx ? 0.14 : (obj.userData.isLungShell ? 0.14 : 1.0);
    } else if (preset === "shell") {
      baseOp = (tier === "vessel" || tier === "lesion") ? 1.0 : (isCtx ? 0.16 : 0.28);
    } else if (preset === "xray") {
      baseOp = isCtx ? 0.20 : ((tier === "vessel" || tier === "lesion") ? 0.95 : 0.58);
    } else if (preset === "lesion_focus") {
      const isTarget = tier === "lesion" || tier === "vessel";
      if (hasAnyFocusTarget) {
        baseOp = isTarget ? 1.0 : (isCtx ? 0.08 : 0.14);
      } else {
        baseOp = isCtx ? 0.12 : 0.88;
      }
    } else {
      baseOp = Number(obj.userData.baseOpacity ?? 1.0);
    }
  }

  if (obj.userData.singleBrainOnly && obj.userData.matKey === "brain_shell" && preset === "cinematic") {
    baseOp = 0.94;
  }
  if (baseOp <= 0.005) {
    obj.visible = false;
    syncWireOverlay(THREE, obj, false, isLightBg, clippingPlanes);
    return { visible: false, effOp: 0 };
  }

  obj.visible = true;
  const isWire = preset === "wireframe";
  const isXray = preset === "xray";
  const isClay = preset === "clay";
  const isMetal = preset === "metallic";
  const isFocus = preset === "lesion_focus";
  const isSurfWire = preset === "surface_wire";
  const isTarget = tier === "lesion" || tier === "vessel" || !hasAnyFocusTarget;

  // Holographic see-through CAD wireframe (depthWrite=false + Fresnel lattice fade) avoids solid-fill noise on 500k+ tris!
  // For X-Ray, pass pure un-scaled baseOp into mat.opacity and apply opacityScale linearly via uOpacityScale in GLSL.
  const effOp = isWire
    ? Math.max(0.05, Math.min(1.0, opacityScale))
    : (isXray ? Math.max(0.0, Math.min(1.0, Number(baseOp))) : Math.max(0.01, Math.min(1.0, Number(baseOp) * opacityScale)));
  const wantTrans = isXray || isWire || effOp < 0.99;
  const wantSide = ((wantTrans && !isWire) || hasClip) ? THREE.DoubleSide : THREE.FrontSide;
  const wantDepthWrite = (isXray || isWire) ? false : !wantTrans;

  let dirty = false;
  if (mat.wireframe !== isWire) {
    mat.wireframe = isWire;
    dirty = true;
  }
  if (mat.transparent !== wantTrans) {
    mat.transparent = wantTrans;
    dirty = true;
  }
  if (mat.depthWrite !== wantDepthWrite) {
    mat.depthWrite = wantDepthWrite;
    dirty = true;
  }
  if (mat.side !== wantSide) {
    mat.side = wantSide;
    dirty = true;
  }
  mat.opacity = effOp;

  if (isMetal) {
    mat.metalness = 0.72;
    mat.roughness = 0.18;
    if ("clearcoat" in mat) mat.clearcoat = 0.92;
    mat.envMapIntensity = 1.65 * ambientScale;
  } else if (isClay) {
    mat.metalness = 0.0;
    mat.roughness = 0.90;
    if ("clearcoat" in mat) mat.clearcoat = 0.0;
    mat.envMapIntensity = 0.35 * ambientScale;
  } else if (isFocus && isTarget) {
    mat.metalness = 0.06;
    mat.roughness = 0.24;
    if ("clearcoat" in mat) mat.clearcoat = 0.65;
    mat.envMapIntensity = 1.10 * ambientScale;
  } else if (preset === "vascular") {
    mat.metalness = tier === "bone" ? 0.02 : 0.08;
    mat.roughness = tier === "bone" ? 0.44 : 0.24;
    if ("clearcoat" in mat) mat.clearcoat = tier === "bone" ? 0.16 : 0.58;
    mat.envMapIntensity = 1.05 * ambientScale;
  } else {
    mat.metalness = Number(obj.userData.baseMetalness ?? 0.0);
    mat.roughness = isWire ? 0.52 : Number(obj.userData.baseRoughness ?? 0.38);
    if ("clearcoat" in mat) mat.clearcoat = isWire ? 0.0 : Number(obj.userData.baseClearcoat ?? 0.28);
    mat.envMapIntensity = 0.85 * ambientScale;
  }

  const u = mat.userData?.radUniforms;
  if (u) {
    u.uRenderMode.value = Number(meta.shaderMode || 0);
    u.uBgIsLight.value = isLightBg ? 1.0 : 0.0;
    u.uDepthNear.value = depthNear;
    u.uDepthFar.value = depthFar;
    u.uFocusBoost.value = (isFocus && isTarget) ? 1.0 : 0.0;
    u.uOpacityScale.value = Math.max(0.01, Math.min(1.0, Number(opacityScale) || 1.0));
    const isPhysTrans = !isWire && effOp < 0.99;
    u.uRimStrength.value = isWire ? 0.0 : Number(isPhysTrans ? (mat.userData.baseRimTrans ?? 0.24) : (mat.userData.baseRimOpaque ?? 0.14));
    u.uRimAlpha.value = (isWire || isClay) ? 0.0 : (isPhysTrans ? Math.max(Number(mat.userData.baseRimAlpha ?? 0.0), 0.18) : 0.0);
    u.uSssStrength.value = ((preset === "cinematic" || preset === "vascular") && !isPhysTrans) ? Number(mat.userData.baseSssStrength ?? 0.0) : 0.0;
  }

  if (dirty) mat.needsUpdate = true;
  obj.castShadow = !isWire && !isXray && !wantTrans && effOp > 0.65 && meta.shaderMode !== 6;
  obj.renderOrder = isXray ? 3 : (wantTrans ? (obj.userData.matKey === "context_brain" ? 3 : 2) : 0);
  syncWireOverlay(THREE, obj, isSurfWire, isLightBg, clippingPlanes);

  return { visible: true, effOp };
}
