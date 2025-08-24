import * as React from "react";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

// =====================
// Utilities (math helpers)
// =====================
/**
 * Euler angles (XYZ intrinsic) to a 3x3 rotation matrix.
 * ZYX intrinsic corresponds to XYZ extrinsic.
 * @param rxDeg - Rotation around X axis in degrees.
 * @param ryDeg - Rotation around Y axis in degrees.
 * @param rzDeg - Rotation around Z axis in degrees.
 * @returns 3x3 rotation matrix.
 */
function eulerXYZToMat3(rxDeg: number, ryDeg: number, rzDeg: number) {
  const rx = (rxDeg * Math.PI) / 180.0;
  const ry = (ryDeg * Math.PI) / 180.0;
  const rz = (rzDeg * Math.PI) / 180.0;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  // R = Rz * Ry * Rx  (ZYX intrinsic == XYZ extrinsic)
  const Rz = [
    [cz, -sz, 0],
    [sz,  cz, 0],
    [ 0,   0, 1],
  ];
  const Ry = [
    [ cy, 0, sy],
    [  0, 1,  0],
    [-sy, 0, cy],
  ];
  const Rx = [
    [1,  0,  0],
    [0, cx, -sx],
    [0, sx,  cx],
  ];
  const mul3 = (A:number[][], B:number[][]) => {
    const C = Array.from({length:3},()=>Array(3).fill(0));
    for(let i=0;i<3;i++) for(let j=0;j<3;j++) for(let k=0;k<3;k++) C[i][j]+=A[i][k]*B[k][j];
    return C;
  };
  return mul3(mul3(Rz,Ry),Rx);
}

/**
 * Multiplies two 3x3 matrices.
 * @param A - The first 3x3 matrix.
 * @param B - The second 3x3 matrix.
 * @returns The resulting 3x3 matrix.
 */
function mul3(A:number[][], B:number[][]) {
  const C = Array.from({length:3},()=>Array(3).fill(0));
  for(let i=0;i<3;i++) for(let j=0;j<3;j++) for(let k=0;k<3;k++) C[i][j]+=A[i][k]*B[k][j];
  return C;
}

/**
 * Transposes a 3x3 matrix.
 * @param A - The 3x3 matrix to transpose.
 * @returns The transposed 3x3 matrix.
 */
function transpose3(A:number[][]){
  return [ [A[0][0],A[1][0],A[2][0]], [A[0][1],A[1][1],A[2][1]], [A[0][2],A[1][2],A[2][2]] ];
}

/**
 * Inverts a 2x2 matrix.
 * @param a - The 2x2 matrix to invert.
 * @returns The inverted 2x2 matrix.
 */
function inv2(a:number[][]){
  const det = a[0][0]*a[1][1]-a[0][1]*a[1][0];
  
  // Add regularization for numerical stability
  const epsilon = 1e-6;
  const regularized = [
    [a[0][0] + epsilon, a[0][1]], 
    [a[1][0], a[1][1] + epsilon]
  ];
  const regDet = regularized[0][0]*regularized[1][1]-regularized[0][1]*regularized[1][0];
  
  if (Math.abs(regDet) < 1e-10) {
    console.warn("Singular matrix in inv2, determinant:", regDet);
    // Use pseudo-inverse approach
    const trace = regularized[0][0] + regularized[1][1];
    const scale = 1.0 / Math.max(trace, 1e-6);
    return [[scale, 0], [0, scale]];
  }
  
  const invDet = 1.0 / regDet;
  return [
    [ regularized[1][1]*invDet, -regularized[0][1]*invDet ], 
    [ -regularized[1][0]*invDet, regularized[0][0]*invDet ]
  ];
}

/**
 * Projects a 3D Gaussian's covariance to a 2D projected covariance in pixel space.
 * @param sigmaXYZ - Standard deviations of the 3D Gaussian.
 * @param rotWorld - Rotation matrix of the 3D Gaussian in world space.
 * @param camWorldInv - The camera's view matrix (world to camera transform).
 * @param muWorld - The mean of the 3D Gaussian in world coordinates.
 * @param fx - Camera focal length in X.
 * @param fy - Camera focal length in Y.
 * @param cx - Camera principal point in X.
 * @param cy - Camera principal point in Y.
 * @returns An object containing the mean in camera coordinates (muCam), 2D covariance (Sigma2D), and 2D precision matrix (P).
 */
function projectCovTo2D(
  sigmaXYZ: [number,number,number],
  rotWorld: number[][],
  camWorldInv: THREE.Matrix4, // view matrix: world -> camera
  muWorld: THREE.Vector3,
  fx:number, fy:number, cx:number, cy:number
){
  // Debug input values
  console.log("projectCovTo2D inputs:", {
    sigmaXYZ,
    muWorld: [muWorld.x, muWorld.y, muWorld.z],
    focal: [fx, fy]
  });

  // World->Camera transforms
  const muCam = muWorld.clone().applyMatrix4(camWorldInv);
  const Rcam = new THREE.Matrix3().setFromMatrix4(camWorldInv);
  
  // Check for NaN in camera transform
  if (!isFinite(muCam.x) || !isFinite(muCam.y) || !isFinite(muCam.z)) {
    console.error("NaN in camera position:", muCam);
    return { muCam, Sigma2D: [[1,0],[0,1]], P: [[1,0],[0,1]] };
  }
  
  // Sigma_world
  const D = [
    [sigmaXYZ[0]*sigmaXYZ[0],0,0],
    [0,sigmaXYZ[1]*sigmaXYZ[1],0],
    [0,0,sigmaXYZ[2]*sigmaXYZ[2]],
  ];
  const R = rotWorld;
  const Sigma_world = mul3(mul3(R,D),transpose3(R));
  
  // Check for NaN in world covariance
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      if (!isFinite(Sigma_world[i][j])) {
        console.error("NaN in Sigma_world:", Sigma_world);
        return { muCam, Sigma2D: [[1,0],[0,1]], P: [[1,0],[0,1]] };
      }
    }
  }
  
  // Sigma_cam = Rcam * Sigma_world * Rcam^T
  const Rc = [
    [Rcam.elements[0],Rcam.elements[1],Rcam.elements[2]],
    [Rcam.elements[3],Rcam.elements[4],Rcam.elements[5]],
    [Rcam.elements[6],Rcam.elements[7],Rcam.elements[8]],
  ];
  const Sigma_cam = mul3(mul3(Rc,Sigma_world),transpose3(Rc));
  
  console.log("Sigma_cam:", Sigma_cam);
  
  const X = muCam.x, Y = muCam.y, Z = muCam.z;
  
  // Prevent division by zero in Jacobian
  const safeZ = Math.max(Math.abs(Z), 0.1);
  const invZ = 1.0 / safeZ;
  const invZ2 = invZ * invZ;
  
  // Jacobian J (2x3)
  const J = [
    [fx*invZ, 0, -fx*X*invZ2],
    [0, fy*invZ, -fy*Y*invZ2],
  ];
  
  console.log("Jacobian J:", J);
  
  // Check Jacobian for extreme values
  for (let i = 0; i < 2; i++) {
    for (let j = 0; j < 3; j++) {
      if (!isFinite(J[i][j]) || Math.abs(J[i][j]) > 1e6) {
        console.error("Extreme Jacobian value:", J);
        return { muCam, Sigma2D: [[1e-6,0],[0,1e-6]], P: [[1e6,0],[0,1e6]] };
      }
    }
  }
  
  // Sigma2D = J * Sigma_cam * J^T   (2x2) - with overflow protection
  const JS = [
    [ J[0][0]*Sigma_cam[0][0] + J[0][1]*Sigma_cam[1][0] + J[0][2]*Sigma_cam[2][0],
      J[0][0]*Sigma_cam[0][1] + J[0][1]*Sigma_cam[1][1] + J[0][2]*Sigma_cam[2][1],
      J[0][0]*Sigma_cam[0][2] + J[0][1]*Sigma_cam[1][2] + J[0][2]*Sigma_cam[2][2] ],
    [ J[1][0]*Sigma_cam[0][0] + J[1][1]*Sigma_cam[1][0] + J[1][2]*Sigma_cam[2][0],
      J[1][0]*Sigma_cam[0][1] + J[1][1]*Sigma_cam[1][1] + J[1][2]*Sigma_cam[2][1],
      J[1][0]*Sigma_cam[0][2] + J[1][1]*Sigma_cam[1][2] + J[1][2]*Sigma_cam[2][2] ],
  ];
  
  // Check for overflow in intermediate result
  for (let i = 0; i < 2; i++) {
    for (let j = 0; j < 3; j++) {
      if (!isFinite(JS[i][j])) {
        console.error("NaN in JS intermediate:", JS);
        return { muCam, Sigma2D: [[1e-6,0],[0,1e-6]], P: [[1e6,0],[0,1e6]] };
      }
    }
  }
  
  const Sigma2D = [
    [ JS[0][0]*J[0][0] + JS[0][1]*J[0][1] + JS[0][2]*J[0][2],
      JS[0][0]*J[1][0] + JS[0][1]*J[1][1] + JS[0][2]*J[1][2] ],
    [ JS[1][0]*J[0][0] + JS[1][1]*J[0][1] + JS[1][2]*J[0][2],
      JS[1][0]*J[1][0] + JS[1][1]*J[1][1] + JS[1][2]*J[1][2] ],
  ];
  
  // Final overflow check
  for (let i = 0; i < 2; i++) {
    for (let j = 0; j < 2; j++) {
      if (!isFinite(Sigma2D[i][j])) {
        console.error("NaN in final Sigma2D:", Sigma2D);
        return { muCam, Sigma2D: [[1e-6,0],[0,1e-6]], P: [[1e6,0],[0,1e6]] };
      }
    }
  }
  
  console.log("Sigma2D before inversion:", Sigma2D);
  
  const P = inv2(Sigma2D); // precision (inverse covariance)
  return { muCam, Sigma2D, P };
}

// Fixed Gaussian shader with safer math
const fixedFrag = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

uniform vec2 uMuPx;
uniform mat3 uPrec;
uniform float uOccupancy;
uniform vec3 uC0;

void main(){
  vec2 uv = gl_FragCoord.xy;
  vec2 d = uv - uMuPx;
  
  // Safer precision matrix multiplication
  float p00 = uPrec[0][0];
  float p01 = uPrec[0][1];
  float p10 = uPrec[1][0];
  float p11 = uPrec[1][1];
  
  // Check for invalid precision matrix
  if(abs(p00) > 1000.0 || abs(p11) > 1000.0) {
    // Fallback to simple circular gaussian
    float dist = length(d);
    if(dist > 100.0) discard;
    float w = exp(-0.01 * dist * dist);
    gl_FragColor = vec4(1.0, 0.0, 0.0, w * 0.5);
    return;
  }
  
  // Compute Mahalanobis distance safely
  vec2 Pd = vec2(p00 * d.x + p01 * d.y, p10 * d.x + p11 * d.y);
  float s = dot(d, Pd);
  
  // Clamp to reasonable range
  s = min(s, 100.0);
  
  if(s > 36.0) discard; // 6-sigma cutoff
  
  float w = exp(-0.5 * s);
  vec3 col = uC0;
  float alpha = clamp(uOccupancy * w, 0.0, 1.0);
  
  gl_FragColor = vec4(col, alpha);
}
`;

// =====================
// Shaders (mat3 precision uniform) – outputs color with alpha for blending
// =====================
const frag = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

uniform vec2 uMuPx;       // mean in pixels
uniform mat3 uPrec;       // precision matrix packed as mat3 (top-left 2x2 used)
uniform float uOccupancy;    // overall alpha scale

// SH coefficients (degree 0 & 1) per RGB
uniform vec3 uC0;   // multiplies Y00
uniform vec3 uC1x;  // multiplies Y11 (x)
uniform vec3 uC1y;  // multiplies Y1-1 (y)
uniform vec3 uC1z;  // multiplies Y10 (z)
uniform vec3 uViewDir; // camera->mean direction in camera coords (unit)
uniform float uTime; // time for testing

// evaluate degree 0 & 1 real SH color for constant view dir
vec3 evalSH01(vec3 vdir){
  float Y00 = 0.282095;
  float k = 0.488603;
  float x=vdir.x, y=vdir.y, z=vdir.z;
  float Y1m1 = k*y; // m=-1
  float Y10  = k*z; // m=0
  float Y11  = k*x; // m=+1
  return uC0*Y00 + uC1x*Y11 + uC1y*Y1m1 + uC1z*Y10;
}

void main(){
  vec2 uv = gl_FragCoord.xy; // pixel coords
  vec2 d = uv - uMuPx;
  vec2 Pd = (uPrec * vec3(d, 0.0)).xy;
  float s = dot(d, Pd);
  
  if(s > 36.0){ // 6-sigma bound
    discard; // fully transparent
  }
  
  float w = exp(-0.5 * s);
  
  // Mix base color with subtle SH effects
  vec3 vdir = normalize(uViewDir);
  vec3 baseCol = uC0;
  vec3 shEffect = uC1x * (0.488603 * vdir.x) + uC1y * (0.488603 * vdir.y) + uC1z * (0.488603 * vdir.z);
  vec3 col = clamp(baseCol + shEffect * 0.3, vec3(0.0), vec3(1.0));
  
  float alpha = clamp(uOccupancy * w, 0.0, 1.0);
  
  gl_FragColor = vec4(col, alpha);
}
`;

const vert = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
attribute vec3 position; // fullscreen quad
void main(){
  gl_Position = vec4(position, 1.0);
}
`;

// =====================
// Infinite Grid (shader)
// =====================
const gridVert = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
attribute vec3 position;
void main(){
  gl_Position = vec4(position, 1.0);
}
`;

const gridFrag = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

// Manual fwidth approximation using resolution
float fwidth_manual(float v, vec2 resolution) {
    return 2.0 / min(resolution.x, resolution.y);
}

uniform vec2 uResolution;
uniform mat4 uInvProj;
uniform mat4 uCamWorld;
uniform float uCellSize;
uniform float uMajorStep;
uniform vec3 uMinorColor;
uniform vec3 uMajorColor;
uniform float uMinorAlpha;
uniform float uMajorAlpha;
uniform float uEps; // small bias to avoid t=0 when camera is on the plane
uniform float uMinorScale; // thickness scaler (1=~1px)
uniform float uMajorScale; // thickness scaler (1=~1px)

void main(){
  // Reconstruct world ray from pixel
  vec2 ndc = (gl_FragCoord.xy / uResolution) * 2.0 - 1.0;
  vec4 pClip = vec4(ndc, 1.0, 1.0);
  vec4 pView = uInvProj * pClip;
  vec3 dirV = normalize(pView.xyz / max(pView.w, 1e-6));

  vec3 camPos = (uCamWorld * vec4(0.0,0.0,0.0,1.0)).xyz;
  mat3 camRot = mat3(uCamWorld);
  vec3 dirW = normalize(camRot * dirV);

  float cell = uCellSize;
  float fw = fwidth_manual(0.0, uResolution);
  float alpha = 0.0;
  vec3 color = uMajorColor;

  // Try intersecting with three planes: XZ (y=0), XY (z=0), YZ (x=0)
  
  // XZ plane (y=0)
  if(abs(dirW.y) > 1e-6) {
    float t = (-camPos.y + (dirW.y > 0.0 ? uEps : -uEps)) / dirW.y;
    if(t > 0.0) {
      vec3 P = camPos + t * dirW;
      vec2 g = P.xz / cell;
      vec2 gm = g / uMajorStep;
      float gmx = abs(fract(gm.x) - 0.5) / max(fw * uMajorScale, 1e-6);
      float gmz = abs(fract(gm.y) - 0.5) / max(fw * uMajorScale, 1e-6);
      float lineMajor = 1.0 - min(min(gmx, gmz), 1.0);
      alpha = max(alpha, lineMajor * uMajorAlpha);
    }
  }

  // XY plane (z=0)
  if(abs(dirW.z) > 1e-6) {
    float t = (-camPos.z + (dirW.z > 0.0 ? uEps : -uEps)) / dirW.z;
    if(t > 0.0) {
      vec3 P = camPos + t * dirW;
      vec2 g = P.xy / cell;
      vec2 gm = g / uMajorStep;
      float gmx = abs(fract(gm.x) - 0.5) / max(fw * uMajorScale, 1e-6);
      float gmy = abs(fract(gm.y) - 0.5) / max(fw * uMajorScale, 1e-6);
      float lineMajor = 1.0 - min(min(gmx, gmy), 1.0);
      alpha = max(alpha, lineMajor * uMajorAlpha);
    }
  }

  // YZ plane (x=0)
  if(abs(dirW.x) > 1e-6) {
    float t = (-camPos.x + (dirW.x > 0.0 ? uEps : -uEps)) / dirW.x;
    if(t > 0.0) {
      vec3 P = camPos + t * dirW;
      vec2 g = P.yz / cell;
      vec2 gm = g / uMajorStep;
      float gmy = abs(fract(gm.x) - 0.5) / max(fw * uMajorScale, 1e-6);
      float gmz = abs(fract(gm.y) - 0.5) / max(fw * uMajorScale, 1e-6);
      float lineMajor = 1.0 - min(min(gmy, gmz), 1.0);
      alpha = max(alpha, lineMajor * uMajorAlpha);
    }
  }

  if(alpha <= 1e-3) discard;
  gl_FragColor = vec4(color, alpha);
}
`;

// =====================
// SH Presets for SH degree ≤ 1 (RGB separately)
// =====================
const SH_PRESETS = {
  dramatic: {
    c0:  { r: 0.6, g: 0.3, b: 0.2 },
    c1x: { r: 0.05, g: 0.85, b: 0.05 },
    c1y: { r: 0.05, g: 0.05, b: 0.85 },
    c1z: { r: 0.85, g: 0.05, b: 0.05 },
  },
  soft: {
    c0:  { r: 0.32, g: 0.32, b: 0.32 },
    c1x: { r: 0.20, g: 0.55, b: 0.20 },
    c1y: { r: 0.20, g: 0.20, b: 0.55 },
    c1z: { r: 0.55, g: 0.20, b: 0.20 },
  },
  neutral: {
    c0:  { r: 0.50, g: 0.50, b: 0.50 },
    c1x: { r: 0.00, g: 0.00, b: 0.00 },
    c1y: { r: 0.00, g: 0.00, b: 0.00 },
    c1z: { r: 0.00, g: 0.00, b: 0.00 },
  },
} as const;

// =====================
// React Component
// =====================
export default function SingleGaussianSplatDemo(){
  const mountRef = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const roRef = useRef<ResizeObserver | null>(null);
  const gridRef = useRef<any | null>(null);

  // ===== Layout & panels =====
  const [hasB, setHasB] = useState(false); // Add Gaussian checkbox (adds Gaussian B on the LEFT panel)
  const [rmbTarget, setRmbTarget] = useState<0|1>(0); // which gaussian responds to RMB drag
  const rmbTargetRef = useRef<0|1>(0); useEffect(()=>{ rmbTargetRef.current = rmbTarget; }, [rmbTarget]);

  // ===== Gaussian A (Right panel) =====
  const [muA, setMuA]  = useState({x: -0.5, y: -0.3, z: -1.0});
  const [sigA, setSigA] = useState({sx: 0.8, sy: 0.6, sz: 0.4});
  const [rotA, setRotA] = useState({rx: 0, ry: 0, rz: 0});
  const [occA, setOccA] = useState(0.9);
  const [c0A, setC0A]  = useState({ r: 1.0, g: 0.4, b: 0.0 });
  const [c1xA,setC1xA] = useState({ r: 0.1, g: 0.05, b: 0.0 });
  const [c1yA,setC1yA] = useState({ r: 0.05, g: 0.02, b: 0.0 });
  const [c1zA,setC1zA] = useState({ r: 0.15, g: 0.05, b: 0.0 });

  // ===== Gaussian B (Left panel; created when hasB=true) =====
  const [muB, setMuB]  = useState({x: 0.4, y: 0.2, z: 2.0});
  const [sigBB, setSigB] = useState({sx: 0.4, sy: 0.4, sz: 0.2});
  const [rotB, setRotB] = useState({rx: 0, ry: 0, rz: 0});
  const [occB, setOccB] = useState(0.6);
  const [c0B, setC0B]  = useState({ r: 0.2, g: 0.3, b: 0.5 });
  const [c1xB,setC1xB] = useState({ r: 0.0, g: 0.02, b: 0.1 });
  const [c1yB,setC1yB] = useState({ r: 0.0, g: 0.05, b: 0.15 });
  const [c1zB,setC1zB] = useState({ r: 0.0, g: 0.02, b: 0.1 });

  // === SH preset appliers ===
  const applyPresetA = (p: {c0:any,c1x:any,c1y:any,c1z:any}) => {
    setC0A(p.c0); setC1xA(p.c1x); setC1yA(p.c1y); setC1zA(p.c1z);
  };
  const applyPresetB = (p: {c0:any,c1x:any,c1y:any,c1z:any}) => {
    setC0B(p.c0); setC1xB(p.c1x); setC1yB(p.c1y); setC1zB(p.c1z);
  };

  // Background
  const [bg, setBg] = useState({r: 1, g: 1, b: 1});

  // Grid controls state
  const [gridEnabled, setGridEnabled] = useState(true);
  const [gridCell, setGridCell] = useState(0.5);
  const [gridMajorStep, setGridMajorStep] = useState(2.0);
  const [gridMinorPx, setGridMinorPx] = useState(3.0);
  const [gridMajorPx, setGridMajorPx] = useState(4.5);
  const [gridMinorAlpha, setGridMinorAlpha] = useState(0.95);
  const [gridMajorAlpha, setGridMajorAlpha] = useState(0.3);

  // --- live refs (renderer reads latest without re-creating scene) ---
  const muARef = useRef(muA);   useEffect(()=>{ muARef.current = muA; }, [muA]);
  const sigARef= useRef(sigA);  useEffect(()=>{ sigARef.current= sigA; }, [sigA]);
  const rotARef= useRef(rotA);  useEffect(()=>{ rotARef.current= rotA; }, [rotA]);
  const occARef= useRef(occA);  useEffect(()=>{ occARef.current= occA; }, [occA]);
  const c0ARef = useRef(c0A);   useEffect(()=>{ c0ARef.current = c0A; }, [c0A]);
  const c1xARef= useRef(c1xA);  useEffect(()=>{ c1xARef.current= c1xA; }, [c1xA]);
  const c1yARef= useRef(c1yA);  useEffect(()=>{ c1yARef.current= c1yA; }, [c1yA]);
  const c1zARef= useRef(c1zA);  useEffect(()=>{ c1zARef.current= c1zA; }, [c1zA]);

  const muBRef = useRef(muB);   useEffect(()=>{ muBRef.current = muB; }, [muB]);
  const sigBRef= useRef(sigBB); useEffect(()=>{ sigBRef.current= sigBB; }, [sigBB]);
  const rotBRef= useRef(rotB);  useEffect(()=>{ rotBRef.current= rotB; }, [rotB]);
  const occBRef= useRef(occB);  useEffect(()=>{ occBRef.current= occB; }, [occB]);
  const c0BRef = useRef(c0B);   useEffect(()=>{ c0BRef.current = c0B; }, [c0B]);
  const c1xBRef= useRef(c1xB);  useEffect(()=>{ c1xBRef.current= c1xB; }, [c1xB]);
  const c1yBRef= useRef(c1yB);  useEffect(()=>{ c1yBRef.current= c1yB; }, [c1yB]);
  const c1zBRef= useRef(c1zB);  useEffect(()=>{ c1zBRef.current= c1zB; }, [c1zB]);

  const bgRef  = useRef(bg);    useEffect(()=>{ bgRef.current  = bg;  }, [bg]);
  const hasBRef= useRef(hasB);  useEffect(()=>{ hasBRef.current= hasB; }, [hasB]);

  useEffect(()=>{
    console.log('🚀 Main useEffect started');
    if(!mountRef.current) {
      console.log('❌ mountRef.current is null');
      return;
    }
    console.log('✅ mountRef found, creating renderer...');

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'default',
      failIfMajorPerformanceCaveat: false,
      preserveDrawingBuffer: false
    });
    const container = mountRef.current!;
    rendererRef.current = renderer;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    
    // Firefox WebGL 호환성 확인
    const gl = renderer.getContext();
    console.log('WebGL Vendor:', gl.getParameter(gl.VENDOR));
    console.log('WebGL Renderer:', gl.getParameter(gl.RENDERER));
    renderer.setSize(container.clientWidth, container.clientHeight);
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();

    const camera = new THREE.PerspectiveCamera(50, container.clientWidth/container.clientHeight, 0.01, 20000);
    cameraRef.current = camera;
    camera.position.set(0,1.2,3.5);
    camera.lookAt(0,0,0);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    // === Infinite axes lines (X=red, Y=green, Z=blue) ===
    const AX_OPACITY = 1.0;
    const L = 10000; // effectively "infinite"
    function makeAxisLine(a:THREE.Vector3, b:THREE.Vector3, color:number){
      const length = a.distanceTo(b);
      const radius = 0.01; // thick axis
      
      const geometry = new THREE.CylinderGeometry(radius, radius, length, 8);
      const material = new THREE.MeshBasicMaterial({ 
        color, 
        depthTest: false, 
        depthWrite: false,
        transparent: false
      });
      
      const cylinder = new THREE.Mesh(geometry, material);
      
      // Position and orient the cylinder
      const center = new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5);
      cylinder.position.copy(center);
      
      // Orient cylinder to point from a to b
      const direction = new THREE.Vector3().subVectors(b, a).normalize();
      
      // Create rotation matrix to align cylinder with direction
      const axis = new THREE.Vector3(0, 1, 0); // cylinder default direction
      const quaternion = new THREE.Quaternion();
      
      if (Math.abs(direction.dot(axis)) > 0.999) {
        // Direction is parallel to Y-axis, no rotation needed
        if (direction.y < 0) {
          quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
        }
      } else {
        // Create rotation from Y-axis to direction
        quaternion.setFromUnitVectors(axis, direction);
      }
      
      cylinder.setRotationFromQuaternion(quaternion);
      
      cylinder.renderOrder = 1000; // draw over everything
      scene.add(cylinder);
      return cylinder;
    }
    const xLine = makeAxisLine(new THREE.Vector3(-L,0,0), new THREE.Vector3(+L,0,0), 0xff0000);
    const yLine = makeAxisLine(new THREE.Vector3(0,-L,0), new THREE.Vector3(0,+L,0), 0x00ff00);
    const zLine = makeAxisLine(new THREE.Vector3(0,0,-L), new THREE.Vector3(0,0,+L), 0x0000ff);
    camera.far = Math.max(camera.far, L*1.1);
    camera.updateProjectionMatrix();

    // Axes labels
    function makeTextSprite(text: string, color: string, pos: THREE.Vector3){
      const canvas = document.createElement('canvas');
      canvas.width = 256; canvas.height = 128;
      const ctx = canvas.getContext('2d')!;
      ctx.clearRect(0,0,canvas.width,canvas.height);
      ctx.fillStyle = color;
      ctx.font = '64px sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, canvas.width/2, canvas.height/2);
      const tex = new THREE.CanvasTexture(canvas);
      const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false });
      const spr = new THREE.Sprite(mat);
      spr.position.copy(pos);
      spr.scale.set(0.4, 0.2, 1);
      spr.renderOrder = 3;
      scene.add(spr);
      return spr;
    }
    const labels: THREE.Sprite[] = [
      makeTextSprite('X', '#ff4040', new THREE.Vector3(1.7, 0, 0)),
      makeTextSprite('Y', '#40ff40', new THREE.Vector3(0, 1.7, 0)),
      makeTextSprite('Z', '#4080ff', new THREE.Vector3(0, 0, 1.7)),
    ];

    // === Fullscreen quad (single shared geometry) ===
    const quadGeo = new THREE.BufferGeometry();
    const vertices = new Float32Array([ -1,-1,0,  3,-1,0,  -1,3,0 ]);
    quadGeo.setAttribute('position', new THREE.BufferAttribute(vertices,3));

    // === Infinite grid (fullscreen shader under splats) ===
    function makeGrid(){
      const uniforms:any = {
        uResolution: { value: new THREE.Vector2(container.clientWidth, container.clientHeight) },
        uInvProj:    { value: new THREE.Matrix4() },
        uCamWorld:   { value: new THREE.Matrix4() },
        uCellSize:   { value: 0.05 },    // world units per minor cell
        uMajorStep:  { value: 5.0 },     // every 10 minor cells -> major line
        // Darker lines for white background
        uMinorColor: { value: new THREE.Color(0.35, 0.35, 0.35) },
        uMajorColor: { value: new THREE.Color(0.05, 0.05, 0.05) },
        uMinorAlpha: { value: 0.95 },
        uMajorAlpha: { value: 1.0 },
        uEps:        { value: 0.001 },
        uMinorScale: { value: 3.0 },    // thicker minor lines (~1.6px)
        uMajorScale: { value: 4.5 },    // thicker major lines (~2.2px)
      };
      const mat = new THREE.RawShaderMaterial({
        vertexShader: gridVert,
        fragmentShader: gridFrag,
        uniforms,
        depthWrite:false,
        depthTest:false,
        transparent:true,
        blending: THREE.NormalBlending
      });
      const mesh = new THREE.Mesh(quadGeo, mat);
      mesh.renderOrder = 0; // draw first (background overlay)
      scene.add(mesh);
      return { uniforms, mesh };
    }
    const grid = makeGrid();
    grid.mesh.visible = gridEnabled;
    gridRef.current = grid;

    function makeSplatMaterial(){
      const uniforms = {
        uMuPx:       {value: new THREE.Vector2(0,0)},
        uPrec:       {value: new THREE.Matrix3()},
        uOccupancy:  {value: 1.0},
        uC0:         {value: new THREE.Color(1,1,1)},
        uC1x:        {value: new THREE.Vector3(0,0,0)},
        uC1y:        {value: new THREE.Vector3(0,0,0)},
        uC1z:        {value: new THREE.Vector3(0,0,0)},
        uViewDir:    {value: new THREE.Vector3(0,0,1)},
        uTime:       {value: 0.0},
      } as any;
      const mat = new THREE.RawShaderMaterial({
        vertexShader: vert,
        fragmentShader: frag, // Use our modified Gaussian shader
        uniforms,
        depthWrite: false,
        depthTest: false,
        transparent: true, // enable alpha blending for Gaussian gradation
        blending: THREE.NormalBlending,
        side: THREE.DoubleSide
      });
      
      // Debug shader compilation
      mat.onBeforeCompile = (shader) => {
        console.log('Gaussian shader compiled successfully');
      };
      
      // Remove static overrides - let updateUniformsFor handle it
      
      const mesh = new THREE.Mesh(quadGeo, mat);
      mesh.renderOrder = 2000; // render after everything else
      mesh.visible = true;
      scene.add(mesh);
      
      console.log('=== GAUSSIAN MESH DEBUG ===');
      console.log('Mesh created:', mesh);
      console.log('Geometry vertices:', quadGeo.attributes.position.count);
      console.log('Material:', mat);
      console.log('Mesh visible:', mesh.visible);
      console.log('Scene children count:', scene.children.length);
      console.log('Mesh added to scene');
      
      return { uniforms, mesh };
    }

    const splatA = makeSplatMaterial();
    const splatB = makeSplatMaterial();
    splatB.mesh.visible = false; // hidden until hasB

    const gaussianWorld = new THREE.Vector3();

    function updateUniformsFor(
      which: 'A'|'B',
      uniforms: any,
      muRef: React.MutableRefObject<{x:number,y:number,z:number}>,
      sigRef: React.MutableRefObject<{sx:number,sy:number,sz:number}>,
      rotRef: React.MutableRefObject<{rx:number,ry:number,rz:number}>,
      occRef: React.MutableRefObject<number>,
      c0Ref:  React.MutableRefObject<{r:number,g:number,b:number}>,
      c1xRef: React.MutableRefObject<{r:number,g:number,b:number}>,
      c1yRef: React.MutableRefObject<{r:number,g:number,b:number}>,
      c1zRef: React.MutableRefObject<{r:number,g:number,b:number}>,
    ){
      const sz = renderer.getSize(new THREE.Vector2());
      const w = sz.x, h = sz.y;
      const fy = 0.5*h / Math.tan((camera.fov*Math.PI/180)/2);
      const fx = fy * (w/h);
      const cx = w/2, cy = h/2;

      const mu = muRef.current; const sig = sigRef.current; const rot = rotRef.current;
      const occ = occRef.current; const c0 = c0Ref.current; const c1x = c1xRef.current; const c1y = c1yRef.current; const c1z = c1zRef.current;

      gaussianWorld.set(mu.x, mu.y, mu.z);
      const R = eulerXYZToMat3(rot.rx, rot.ry, rot.rz);
      const res = projectCovTo2D([sig.sx, sig.sy, sig.sz], R, camera.matrixWorldInverse, gaussianWorld, fx, fy, cx, cy);

      const X = res.muCam.x, Y = res.muCam.y, Z = res.muCam.z;
      const muPx = new THREE.Vector2(fx*X/Z + cx, fy*Y/Z + cy);
      uniforms.uMuPx.value.copy(muPx);

      const P = res.P;
      uniforms.uPrec.value.set(
        P[0][0], P[1][0], 0,
        P[0][1], P[1][1], 0,
        0,       0,       1
      );

      // Debug intermediate steps 
      if (Math.random() < 0.2) {
        console.log(`Gaussian ${which} - Debug Steps:`, {
          sigma: [sig.sx, sig.sy, sig.sz],
          worldPos: [mu.x, mu.y, mu.z],
          camPos: [X, Y, Z],
          pixelPos: [muPx.x, muPx.y],
          focal: [fx, fy],
          Sigma2D: res.Sigma2D,
          Sigma2D_det: res.Sigma2D[0][0] * res.Sigma2D[1][1] - res.Sigma2D[0][1] * res.Sigma2D[1][0],
          precision: [[P[0][0], P[0][1]], [P[1][0], P[1][1]]]
        });
      }

      uniforms.uC0.value.set(c0.r, c0.g, c0.b);
      uniforms.uC1x.value.set(c1x.r, c1x.g, c1x.b);
      uniforms.uC1y.value.set(c1y.r, c1y.g, c1y.b);
      uniforms.uC1z.value.set(c1z.r, c1z.g, c1z.b);

      // Note: uViewDir is now updated in the render loop, not here
      
      // Use real occupancy value - no artificial scaling
      uniforms.uOccupancy.value = occ;
    }

    // === RMB rotate handler ===
    let rmbDown = false; let lastX = 0, lastY = 0; const ROT_SENS = 0.35;
    const el = renderer.domElement; const preventCtx = (e:MouseEvent)=>e.preventDefault(); el.addEventListener('contextmenu', preventCtx);

    const onDown = (e:PointerEvent) => {
      if(e.button === 2 || (e.buttons & 2)){
        rmbDown = true; lastX = e.clientX; lastY = e.clientY; controls.enabled = false; try{ el.setPointerCapture(e.pointerId);}catch{}
      }
    };
    const onUp = (e:PointerEvent) => { rmbDown = false; controls.enabled = true; try{ el.releasePointerCapture(e.pointerId);}catch{} };
    const wrap = (a:number)=>((a+180)%360+360)%360-180;
    const onMove = (e:PointerEvent) => {
      if(!rmbDown && !(e.buttons & 2)) return;
      const dx = e.clientX - lastX; const dy = e.clientY - lastY; lastX = e.clientX; lastY = e.clientY;
      const idx = rmbTargetRef.current;
      if(idx===0){
        // update A
        const prev = rotARef.current;
        const next = { rx: wrap(prev.rx + dy*ROT_SENS), ry: wrap(prev.ry + dx*ROT_SENS), rz: e.shiftKey? wrap(prev.rz + dx*ROT_SENS): prev.rz };
        rotARef.current = next; // renderer
        // sliders (React state)
        (window.requestAnimationFrame||setTimeout)(()=>{ setRotA(next); });
      }else{
        const prev = rotBRef.current;
        const next = { rx: wrap(prev.rx + dy*ROT_SENS), ry: wrap(prev.ry + dx*ROT_SENS), rz: e.shiftKey? wrap(prev.rz + dx*ROT_SENS): prev.rz };
        rotBRef.current = next; (window.requestAnimationFrame||setTimeout)(()=>{ setRotB(next); });
      }
    };

    el.addEventListener('pointerdown', onDown);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
    window.addEventListener('pointermove', onMove);

    // === Resize
    function onResize(){
      const rect = container.getBoundingClientRect();
      const w = Math.max(1, Math.floor(rect.width));
      const h = Math.max(1, Math.floor(rect.height));
      renderer.setSize(w,h,false);
      camera.aspect = w/h; camera.updateProjectionMatrix();
    }
    const ro = new ResizeObserver(onResize); ro.observe(container); onResize();
    roRef.current = ro;

    // === Render loop
    let frameCount = 0;
    renderer.setAnimationLoop(()=>{
      frameCount++;
      if (frameCount === 1) {
        console.log("🎬 Render loop started!");
      }
      
      controls.update();
      // update grid uniforms (resolution, camera matrices)
      const screenSize = renderer.getSize(new THREE.Vector2());
      grid.uniforms.uResolution.value.set(screenSize.x, screenSize.y);
      grid.uniforms.uInvProj.value.copy(camera.projectionMatrixInverse);
      grid.uniforms.uCamWorld.value.copy(camera.matrixWorld);
      renderer.setClearColor(new THREE.Color(bgRef.current.r,bgRef.current.g,bgRef.current.b));

      // Update view direction for SH every frame
      const updateViewDirection = (uniforms: any, muRef: React.MutableRefObject<{x:number,y:number,z:number}>, label: string) => {
        // Calculate proper view direction from camera to gaussian
        const gaussianWorld = new THREE.Vector3(muRef.current.x, muRef.current.y, muRef.current.z);
        const gaussianCam = gaussianWorld.clone().applyMatrix4(camera.matrixWorldInverse);
        const vdir = gaussianCam.clone().normalize();
        uniforms.uViewDir.value.copy(vdir);
        
        // Debug output
        console.log(`${label} uViewDir:`, vdir.x.toFixed(3), vdir.y.toFixed(3), vdir.z.toFixed(3));
        console.log(`${label} Gaussian pos:`, muRef.current.x, muRef.current.y, muRef.current.z);
        console.log(`${label} Camera pos:`, camera.position.x.toFixed(2), camera.position.y.toFixed(2), camera.position.z.toFixed(2));
        console.log(`${label} uMuPx:`, uniforms.uMuPx.value.x.toFixed(1), uniforms.uMuPx.value.y.toFixed(1));
      };

      // Update view direction first, then other uniforms
      updateViewDirection(splatA.uniforms, muARef, 'A');
      updateUniformsFor('A', splatA.uniforms, muARef, sigARef, rotARef, occARef, c0ARef, c1xARef, c1yARef, c1zARef);
      console.log('A mesh visible:', splatA.mesh.visible, 'in scene:', scene.children.includes(splatA.mesh));

      // Update/show B if enabled
      if(hasBRef.current){
        splatB.mesh.visible = true;
        updateViewDirection(splatB.uniforms, muBRef, 'B');
        updateUniformsFor('B', splatB.uniforms, muBRef, sigBRef, rotBRef, occBRef, c0BRef, c1xBRef, c1yBRef, c1zBRef);
      } else {
        splatB.mesh.visible = false;
      }

      renderer.render(scene, camera);
    });

    return ()=>{
      renderer.setAnimationLoop(null);
      ro.disconnect();
      roRef.current = null;
      el.removeEventListener('contextmenu', preventCtx);
      el.removeEventListener('pointerdown', onDown);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      window.removeEventListener('pointermove', onMove);

      labels.forEach(s=>{ const mat = s.material as THREE.SpriteMaterial; if(mat.map) mat.map.dispose(); mat.dispose(); scene.remove(s); });

      // dispose infinite axes
      (xLine.material as THREE.Material).dispose(); (xLine.geometry as THREE.BufferGeometry).dispose();
      (yLine.material as THREE.Material).dispose(); (yLine.geometry as THREE.BufferGeometry).dispose();
      (zLine.material as THREE.Material).dispose(); (zLine.geometry as THREE.BufferGeometry).dispose();

      // dispose grid
      (grid.mesh.material as THREE.Material).dispose();

      splatA.mesh.geometry.dispose(); (splatA.mesh.material as THREE.Material).dispose();
      (splatB.mesh.material as THREE.Material).dispose();
      renderer.dispose();
      container.removeChild(renderer.domElement);
    };
  }, []);

  // === Re-parent renderer canvas when layout changes (e.g., add gaussian toggled) ===
  useEffect(()=>{
    const renderer = rendererRef.current; const camera = cameraRef.current; const container = mountRef.current;
    if(!renderer || !camera || !container) return;
    const canvas = renderer.domElement;
    if(canvas.parentElement !== container){
      try{ if(canvas.parentElement) canvas.parentElement.removeChild(canvas); }catch{}
      container.appendChild(canvas);
      const adjust = () => {
        const rect = container.getBoundingClientRect();
        const w = Math.max(1, Math.floor(rect.width));
        const h = Math.max(1, Math.floor(rect.height));
        renderer.setSize(w,h,false);
        camera.aspect = w/h; camera.updateProjectionMatrix();
      };
      if(roRef.current){ roRef.current.disconnect(); }
      const ro = new ResizeObserver(adjust); ro.observe(container); roRef.current = ro;
      adjust();
    }
  }, [hasB]);

  // === Grid uniforms reactive bindings ===
  useEffect(()=>{ const g = gridRef.current; if(!g) return; g.mesh.visible = gridEnabled; }, [gridEnabled]);
  useEffect(()=>{ const g = gridRef.current; if(!g) return; g.uniforms.uCellSize.value = gridCell; }, [gridCell]);
  useEffect(()=>{ const g = gridRef.current; if(!g) return; g.uniforms.uMajorStep.value = gridMajorStep; }, [gridMajorStep]);
  useEffect(()=>{ const g = gridRef.current; if(!g) return; g.uniforms.uMinorScale.value = gridMinorPx; }, [gridMinorPx]);
  useEffect(()=>{ const g = gridRef.current; if(!g) return; g.uniforms.uMajorScale.value = gridMajorPx; }, [gridMajorPx]);
  useEffect(()=>{ const g = gridRef.current; if(!g) return; g.uniforms.uMinorAlpha.value = gridMinorAlpha; }, [gridMinorAlpha]);
  useEffect(()=>{ const g = gridRef.current; if(!g) return; g.uniforms.uMajorAlpha.value = gridMajorAlpha; }, [gridMajorAlpha]);

  // ===== UI helpers =====
  const Range = ({label, value, setValue, min, max, step}:{label:string, value:number, setValue:(n:number)=>void, min:number, max:number, step?:number}) => {
    const id = `range-${label.replace(/[^a-zA-Z0-9]/g, '-').toLowerCase()}`;
    return (
      <div className="mb-2">
        <div className="flex justify-between text-xs text-gray-300"><span>{label}</span><span>{value.toFixed(3)}</span></div>
        <input id={id} name={id} type="range" min={min} max={max} step={step??((max-min)/200)} value={value} onChange={e=>setValue(parseFloat(e.target.value))} className="w-full" />
      </div>
    );
  };

  const ColorRange = ({label, obj, setObj}:{label:string, obj:{r:number,g:number,b:number}, setObj:(o:any)=>void}) => (
    <div className="mb-3 p-2 rounded-xl bg-neutral-800/50">
      <div className="text-xs text-gray-300 mb-1">{label}</div>
      <Range label="R" value={obj.r} setValue={v=>setObj({...obj, r:v})} min={-1} max={1} />
      <Range label="G" value={obj.g} setValue={v=>setObj({...obj, g:v})} min={-1} max={1} />
      <Range label="B" value={obj.b} setValue={v=>setObj({...obj, b:v})} min={-1} max={1} />
    </div>
  );

  // --- Minimal runtime tests (extended) ---
  function runTests(){
    try{
      // rotation orthonormality
      const R = eulerXYZToMat3(10,20,30); const RtR = mul3(R, transpose3(R)); const eps = 1e-3;
      const okOrtho = Math.abs(RtR[0][0]-1)<eps && Math.abs(RtR[1][1]-1)<eps && Math.abs(RtR[2][2]-1)<eps;
      // inv2 sanity
      const I2 = [[1,0],[0,1]]; const invI2 = inv2(I2 as any); const okInv = Math.abs(invI2[0][0]-1)<1e-6 && Math.abs(invI2[1][1]-1)<1e-6;
      console.assert(okOrtho, "R should be orthonormal"); console.assert(okInv, "inv2(I) should be I");
      console.log("✅ Tests passed: ", { okOrtho, okInv });
    }catch(err){ console.error("❌ Test error", err); }
  }

  const Layout = hasB ? (
    <div className="w-full h-[720px] grid grid-cols-12 gap-4">
      {/* LEFT panel for Gaussian B */}
      <div className="col-span-3 h-full overflow-y-auto p-4 bg-neutral-900 rounded-2xl text-gray-100">
        <h2 className="text-lg font-semibold mb-3">Gaussian B Controls</h2>
        <label className="flex items-center gap-2 mb-3 text-xs"><input id="rmb-target-b" name="rmb-target-b" type="checkbox" checked={rmbTarget===1} onChange={()=>setRmbTarget(1)} /> RMB target</label>
        <div className="mb-3">
          <div className="text-sm font-semibold mb-2">Mean (world)</div>
          <Range label="mu.x" value={muB.x} setValue={v=>setMuB({...muB,x:v})} min={-1.5} max={1.5} />
          <Range label="mu.y" value={muB.y} setValue={v=>setMuB({...muB,y:v})} min={-1.0} max={1.0} />
          <Range label="mu.z" value={muB.z} setValue={v=>setMuB({...muB,z:v})} min={-3.0} max={1.0} />
        </div>
        <div className="mb-3">
          <div className="text-sm font-semibold mb-2">Covariance (std dev)</div>
          <Range label="sigma.x" value={sigBB.sx} setValue={v=>setSigB({...sigBB,sx:v})} min={0.01} max={0.7} />
          <Range label="sigma.y" value={sigBB.sy} setValue={v=>setSigB({...sigBB,sy:v})} min={0.01} max={0.7} />
          <Range label="sigma.z" value={sigBB.sz} setValue={v=>setSigB({...sigBB,sz:v})} min={0.01} max={0.7} />
        </div>
        <div className="mb-3">
          <div className="text-sm font-semibold mb-2">Rotation (deg)</div>
          <Range label="rot.x" value={rotB.rx} setValue={v=>setRotB({...rotB,rx:v})} min={-180} max={180} />
          <Range label="rot.y" value={rotB.ry} setValue={v=>setRotB({...rotB,ry:v})} min={-180} max={180} />
          <Range label="rot.z" value={rotB.rz} setValue={v=>setRotB({...rotB,rz:v})} min={-180} max={180} />
        </div>
        <div className="mb-3">
          <div className="text-sm font-semibold mb-2">Occupancy</div>
          <Range label="occupancy" value={occB} setValue={setOccB} min={0.0} max={3.0} />
        </div>
        <div className="mb-3">
          <div className="text-sm font-semibold mb-2">Spherical Harmonics (≤1)</div>
          <ColorRange label="C0 (Y00)" obj={c0B} setObj={setC0B} />
          <ColorRange label="C1x (Y11·x)" obj={c1xB} setObj={setC1xB} />
          <ColorRange label="C1y (Y1-1·y)" obj={c1yB} setObj={setC1yB} />
          <ColorRange label="C1z (Y10·z)" obj={c1zB} setObj={setC1zB} />
          <div className="flex flex-wrap gap-2 mt-2">
            <button onClick={() => applyPresetB(SH_PRESETS.soft)} className="px-3 py-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-xs">Soft XYZ</button>
            <button onClick={() => applyPresetB(SH_PRESETS.neutral)} className="px-3 py-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-xs">Neutral</button>
          </div>
        </div>
      </div>

      {/* VIEWPORT */}
      <div ref={mountRef} className="col-span-6 h-full rounded-2xl overflow-hidden ring-1 ring-white/10" />

      {/* RIGHT panel for Gaussian A */}
      <div className="col-span-3 h-full overflow-y-auto p-4 bg-neutral-900 rounded-2xl text-gray-100">
        <h2 className="text-lg font-semibold mb-3">Gaussian A Controls</h2>
        <label className="flex items-center gap-2 mb-3 text-xs"><input id="add-gaussian-a" name="add-gaussian-a" type="checkbox" checked={hasB} onChange={e=>setHasB(e.target.checked)} /> add gaussian</label>
        <label className="flex items-center gap-2 mb-3 text-xs"><input id="rmb-target-a" name="rmb-target-a" type="checkbox" checked={rmbTarget===0} onChange={()=>setRmbTarget(0)} /> RMB target</label>
        <div className="mb-3">
          <div className="text-sm font-semibold mb-2">Mean (world)</div>
          <Range label="mu.x" value={muA.x} setValue={v=>setMuA({...muA,x:v})} min={-1.5} max={1.5} />
          <Range label="mu.y" value={muA.y} setValue={v=>setMuA({...muA,y:v})} min={-1.0} max={1.0} />
          <Range label="mu.z" value={muA.z} setValue={v=>setMuA({...muA,z:v})} min={-3.0} max={1.0} />
        </div>
        <div className="mb-3">
          <div className="text-sm font-semibold mb-2">Covariance (std dev)</div>
          <Range label="sigma.x" value={sigA.sx} setValue={v=>setSigA({...sigA,sx:v})} min={0.01} max={0.7} />
          <Range label="sigma.y" value={sigA.sy} setValue={v=>setSigA({...sigA,sy:v})} min={0.01} max={0.7} />
          <Range label="sigma.z" value={sigA.sz} setValue={v=>setSigA({...sigA,sz:v})} min={0.01} max={0.7} />
        </div>
        <div className="mb-3">
          <div className="text-sm font-semibold mb-2">Rotation (deg)</div>
          <Range label="rot.x" value={rotA.rx} setValue={v=>setRotA({...rotA,rx:v})} min={-180} max={180} />
          <Range label="rot.y" value={rotA.ry} setValue={v=>setRotA({...rotA,ry:v})} min={-180} max={180} />
          <Range label="rot.z" value={rotA.rz} setValue={v=>setRotA({...rotA,rz:v})} min={-180} max={180} />
          <div className="text-xs text-gray-400 mt-1">우클릭 드래그: yaw/pitch (dx→ry, dy→rx), <span className="font-mono">Shift</span>+우클릭: roll (dx→rz). 체크된 패널만 우클릭 드래그가 적용됩니다.</div>
        </div>
        <div className="mb-3">
          <div className="text-sm font-semibold mb-2">Occupancy</div>
          <Range label="occupancy" value={occA} setValue={setOccA} min={0.0} max={3.0} />
        </div>
        <div className="mb-3">
          <div className="text-sm font-semibold mb-2">Spherical Harmonics (≤1)</div>
          <ColorRange label="C0 (Y00)" obj={c0A} setObj={setC0A} />
          <ColorRange label="C1x (Y11·x)" obj={c1xA} setObj={setC1xA} />
          <ColorRange label="C1y (Y1-1·y)" obj={c1yA} setObj={setC1yA} />
          <ColorRange label="C1z (Y10·z)" obj={c1zA} setObj={setC1zA} />
          <div className="flex flex-wrap gap-2 mt-2">
            <button onClick={() => applyPresetA(SH_PRESETS.soft)} className="px-3 py-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-xs">Soft XYZ</button>
            <button onClick={() => applyPresetA(SH_PRESETS.neutral)} className="px-3 py-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-xs">Neutral</button>
          </div>
        </div>
        <div className="mb-4">
          <div className="text-sm font-semibold mb-2">Background</div>
          <Range label="bg.r" value={bg.r} setValue={v=>setBg({...bg,r:v})} min={0} max={1} />
          <Range label="bg.g" value={bg.g} setValue={v=>setBg({...bg,g:v})} min={0} max={1} />
          <Range label="bg.b" value={bg.b} setValue={v=>setBg({...bg,b:v})} min={0} max={1} />
        </div>
        <div className="mb-4">
          <div className="text-sm font-semibold mb-2">Grid</div>
          <label className="flex items-center gap-2 mb-2 text-xs"><input id="show-grid" name="show-grid" type="checkbox" checked={gridEnabled} onChange={e=>setGridEnabled(e.target.checked)} /> show grid</label>
          <Range label="cell size" value={gridCell} setValue={setGridCell} min={0.01} max={0.2} />
          <Range label="major step" value={gridMajorStep} setValue={setGridMajorStep} min={2} max={20} />
          <Range label="minor thickness (px)" value={gridMinorPx} setValue={setGridMinorPx} min={0.5} max={6} />
          <Range label="major thickness (px)" value={gridMajorPx} setValue={setGridMajorPx} min={1} max={8} />
          <Range label="minor alpha" value={gridMinorAlpha} setValue={setGridMinorAlpha} min={0} max={1} />
          <Range label="major alpha" value={gridMajorAlpha} setValue={setGridMajorAlpha} min={0} max={1} />
        </div>
        <button onClick={runTests} className="px-3 py-2 rounded-xl bg-white/10 hover:bg-white/20">Run sanity tests (console)</button>
      </div>
    </div>
  ) : (
    <div className="w-full h-[720px] grid grid-cols-12 gap-4">
      {/* VIEWPORT */}
      <div ref={mountRef} className="col-span-8 h-full rounded-2xl overflow-hidden ring-1 ring-white/10" />
      {/* RIGHT panel for Gaussian A only */}
      <div className="col-span-4 h-full overflow-y-auto p-4 bg-neutral-900 rounded-2xl text-gray-100">
        <h2 className="text-lg font-semibold mb-3">Single Gaussian Splat – Controls</h2>
        <label className="flex items-center gap-2 mb-3 text-xs"><input id="add-gaussian-single" name="add-gaussian-single" type="checkbox" checked={hasB} onChange={e=>setHasB(e.target.checked)} /> add gaussian</label>
        <div className="mb-4">
          <div className="text-sm font-semibold mb-2">Mean (world)</div>
          <Range label="mu.x" value={muA.x} setValue={v=>setMuA({...muA,x:v})} min={-1.5} max={1.5} />
          <Range label="mu.y" value={muA.y} setValue={v=>setMuA({...muA,y:v})} min={-1.0} max={1.0} />
          <Range label="mu.z" value={muA.z} setValue={v=>setMuA({...muA,z:v})} min={-3.0} max={1.0} />
        </div>
        <div className="mb-4">
          <div className="text-sm font-semibold mb-2">Covariance (std dev)</div>
          <Range label="sigma.x" value={sigA.sx} setValue={v=>setSigA({...sigA,sx:v})} min={0.01} max={0.7} />
          <Range label="sigma.y" value={sigA.sy} setValue={v=>setSigA({...sigA,sy:v})} min={0.01} max={0.7} />
          <Range label="sigma.z" value={sigA.sz} setValue={v=>setSigA({...sigA,sz:v})} min={0.01} max={0.7} />
        </div>
        <div className="mb-4">
          <div className="text-sm font-semibold mb-2">Rotation (deg)</div>
          <Range label="rot.x" value={rotA.rx} setValue={v=>setRotA({...rotA,rx:v})} min={-180} max={180} />
          <Range label="rot.y" value={rotA.ry} setValue={v=>setRotA({...rotA,ry:v})} min={-180} max={180} />
          <Range label="rot.z" value={rotA.rz} setValue={v=>setRotA({...rotA,rz:v})} min={-180} max={180} />
          <div className="text-xs text-gray-400 mt-1">우클릭 드래그: yaw/pitch (dx→ry, dy→rx), <span className="font-mono">Shift</span>+우클릭: roll (dx→rz).</div>
        </div>
        <div className="mb-4">
          <div className="text-sm font-semibold mb-2">Occupancy</div>
          <Range label="occupancy" value={occA} setValue={setOccA} min={0.0} max={3.0} />
        </div>
        <div className="mb-4">
          <div className="text-sm font-semibold mb-2">Spherical Harmonics (≤1)</div>
          <ColorRange label="C0 (Y00)" obj={c0A} setObj={setC0A} />
          <ColorRange label="C1x (Y11·x)" obj={c1xA} setObj={setC1xA} />
          <ColorRange label="C1y (Y1-1·y)" obj={c1yA} setObj={setC1yA} />
          <ColorRange label="C1z (Y10·z)" obj={c1zA} setObj={setC1zA} />
          <div className="flex flex-wrap gap-2 mt-2">
            <button onClick={() => applyPresetA(SH_PRESETS.soft)} className="px-3 py-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-xs">Soft XYZ</button>
            <button onClick={() => applyPresetA(SH_PRESETS.neutral)} className="px-3 py-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-xs">Neutral</button>
          </div>
        </div>
        <div className="mb-4">
          <div className="text-sm font-semibold mb-2">Background</div>
          <Range label="bg.r" value={bg.r} setValue={v=>setBg({...bg,r:v})} min={0} max={1} />
          <Range label="bg.g" value={bg.g} setValue={v=>setBg({...bg,g:v})} min={0} max={1} />
          <Range label="bg.b" value={bg.b} setValue={v=>setBg({...bg,b:v})} min={0} max={1} />
        </div>
        <div className="mb-4">
          <div className="text-sm font-semibold mb-2">Grid</div>
          <label className="flex items-center gap-2 mb-2 text-xs"><input id="show-grid" name="show-grid" type="checkbox" checked={gridEnabled} onChange={e=>setGridEnabled(e.target.checked)} /> show grid</label>
          <Range label="cell size" value={gridCell} setValue={setGridCell} min={0.01} max={0.2} />
          <Range label="major step" value={gridMajorStep} setValue={setGridMajorStep} min={2} max={20} />
          <Range label="minor thickness (px)" value={gridMinorPx} setValue={setGridMinorPx} min={0.5} max={6} />
          <Range label="major thickness (px)" value={gridMajorPx} setValue={setGridMajorPx} min={1} max={8} />
          <Range label="minor alpha" value={gridMinorAlpha} setValue={setGridMinorAlpha} min={0} max={1} />
          <Range label="major alpha" value={gridMajorAlpha} setValue={setGridMajorAlpha} min={0} max={1} />
        </div>
        <button onClick={runTests} className="px-3 py-2 rounded-xl bg-white/10 hover:bg-white/20">Run sanity tests (console)</button>
      </div>
    </div>
  );

  return Layout;
}
