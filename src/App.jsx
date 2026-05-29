import React, { useState, useMemo, useEffect } from 'react';

// ---------- Math helpers ----------
const ISO = Math.sqrt(3) / 2;
const EPS = 0.02;

const vs = (v, s) => v.map(x => x * s);
const va = (a, b) => a.map((x, i) => x + b[i]);
const vd = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const vmag = v => Math.sqrt(vd(v, v));

// Jacobi eigendecomposition for a 3x3 symmetric matrix.
// Returns { values, vectors } sorted by eigenvalue descending.
function jacobiEigen(M) {
  const n = 3;
  const A = M.map(row => [...row]);
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const tol = 1e-12;
  const maxIter = 100;

  for (let iter = 0; iter < maxIter; iter++) {
    let p = 0, q = 1, m = Math.abs(A[0][1]);
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++)
        if (Math.abs(A[i][j]) > m) { m = Math.abs(A[i][j]); p = i; q = j; }
    if (m < tol) break;

    let t;
    if (Math.abs(A[q][q] - A[p][p]) < 1e-12) {
      t = A[p][q] >= 0 ? 1 : -1;
    } else {
      const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      t = Math.sign(theta) / (Math.abs(theta) + Math.sqrt(1 + theta * theta));
    }
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    const App = A[p][p], Aqq = A[q][q], Apq = A[p][q];
    A[p][p] = c * c * App - 2 * s * c * Apq + s * s * Aqq;
    A[q][q] = s * s * App + 2 * s * c * Apq + c * c * Aqq;
    A[p][q] = 0; A[q][p] = 0;
    for (let i = 0; i < n; i++) {
      if (i !== p && i !== q) {
        const Aip = A[i][p], Aiq = A[i][q];
        A[i][p] = c * Aip - s * Aiq; A[p][i] = A[i][p];
        A[i][q] = s * Aip + c * Aiq; A[q][i] = A[i][q];
      }
    }
    for (let i = 0; i < n; i++) {
      const Vip = V[i][p], Viq = V[i][q];
      V[i][p] = c * Vip - s * Viq;
      V[i][q] = s * Vip + c * Viq;
    }
  }

  const values = [A[0][0], A[1][1], A[2][2]];
  const vectors = [
    [V[0][0], V[1][0], V[2][0]],
    [V[0][1], V[1][1], V[2][1]],
    [V[0][2], V[1][2], V[2][2]]
  ];
  const idx = [0, 1, 2].sort((a, b) => values[b] - values[a]);
  return {
    values: idx.map(i => values[i]),
    vectors: idx.map(i => vectors[i])
  };
}

// Isometric projection: 3D (a,b,c) -> 2D screen coords.
function project([a, b, c], scale = 72, cx = 200, cy = 230) {
  return [
    cx + scale * ISO * (a - b),
    cy + scale * ((a + b) / 2 - c)
  ];
}

const isKer = lam => Math.abs(lam) < EPS;

// ---------- Presets ----------
const PRESETS = {
  diagonal: {
    label: 'Diagonal',
    K: [[1.5, 0, 0], [0, 1, 0], [0, 0, 0.5]],
    desc: 'Diagonal matrix. Eigenvectors are the coordinate axes; eigenvalues are the diagonal entries — full rank, no kernel.'
  },
  duplicates: {
    label: 'Two duplicate points',
    K: [[1, 1, 0], [1, 1, 0], [0, 0, 1]],
    desc: 'Rows 1 and 2 identical — the signature of two training points with identical Jacobian rows. Rank 2, kernel along (u₁ − u₂)/√2.'
  },
  rank1: {
    label: 'Outer product (rank 1)',
    K: [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
    desc: 'K = jj⊤ with j = (1,1,1). Rank 1, kernel is the entire plane perpendicular to (1,1,1).'
  },
  nearSingular: {
    label: 'Nearly singular',
    K: [[1, 0.95, 0], [0.95, 1, 0], [0, 0, 0.1]],
    desc: 'Two near-duplicate rows. Smallest eigenvalue tiny but nonzero — operationally frozen on any realistic training horizon.'
  }
};

// ---------- Color tokens ----------
const C = {
  c1: '#1F5F7B',
  c2: '#B25426',
  c3: '#7A6418',
  ker: '#6F6C66',
  g: '#4A2E68',
  text: '#1E1C18',
  textMuted: '#8E8B83'
};

// ---------- Sub-components ----------
function MatrixCell({ value, onChange, isMirror }) {
  const [local, setLocal] = useState(value.toFixed(2));

  useEffect(() => {
    setLocal(value.toFixed(2));
  }, [value]);

  if (isMirror) {
    return (
      <div className="font-mono text-sm text-stone-400 text-center py-1.5 px-2 tabular-nums">
        {value.toFixed(2)}
      </div>
    );
  }

  return (
    <input
      type="text"
      inputMode="decimal"
      value={local}
      onChange={e => {
        setLocal(e.target.value);
        const parsed = parseFloat(e.target.value);
        if (!isNaN(parsed)) onChange(parsed);
      }}
      onBlur={() => setLocal(value.toFixed(2))}
      className="font-mono text-sm text-center w-full py-1.5 px-2 tabular-nums bg-stone-50 border border-stone-300 rounded focus:border-stone-700 focus:outline-none transition-colors"
    />
  );
}

function Viz({ V, lambdas, g }) {
  const O = project([0, 0, 0]);
  const rangeIdx = [], kerIdx = [];
  for (let i = 0; i < 3; i++) (isKer(lambdas[i]) ? kerIdx : rangeIdx).push(i);

  const colors = [C.c1, C.c2, C.c3];

  // g decomposition
  let gPar = [0, 0, 0], gPerp = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const proj = vd(g, V[i]);
    const comp = vs(V[i], proj);
    if (isKer(lambdas[i])) gPerp = va(gPerp, comp);
    else gPar = va(gPar, comp);
  }
  const gParMag = vmag(gPar), gPerpMag = vmag(gPerp);
  const gTip = project(g);
  const gParTip = project(gPar);
  const gPerpTip = project(gPerp);
  const drawDecomp = gParMag > 0.04 && gPerpMag > 0.04;

  // Kernel subspace geometry
  let kerShape = null;
  if (kerIdx.length === 1) {
    const v = V[kerIdx[0]];
    const r = 1.55;
    kerShape = (
      <>
        <line
          x1={project(vs(v, r))[0]} y1={project(vs(v, r))[1]}
          x2={project(vs(v, -r))[0]} y2={project(vs(v, -r))[1]}
          stroke={C.ker} strokeWidth="1.8" strokeDasharray="6 4" opacity="0.75"
        />
        <text
          x={project(vs(v, r))[0] + 8} y={project(vs(v, r))[1] + 4}
          fontFamily="ui-monospace, monospace" fontSize="11"
          fill={C.ker} fontStyle="italic"
        >
          ker(K_SS)
        </text>
      </>
    );
  } else if (kerIdx.length === 2) {
    const v1 = V[kerIdx[0]], v2 = V[kerIdx[1]];
    const r = 1.35;
    const corners = [
      va(vs(v1, r), vs(v2, r)),
      va(vs(v1, r), vs(v2, -r)),
      va(vs(v1, -r), vs(v2, -r)),
      va(vs(v1, -r), vs(v2, r))
    ];
    const pts = corners.map(c => project(c).join(',')).join(' ');
    const labelPt = project(va(vs(v1, r * 0.85), vs(v2, -r * 0.4)));
    kerShape = (
      <>
        <polygon points={pts} fill={C.ker} fillOpacity="0.14" stroke={C.ker} strokeWidth="0.8" strokeDasharray="5 4" opacity="0.85" />
        <text x={labelPt[0] + 4} y={labelPt[1] - 4} fontFamily="ui-monospace, monospace" fontSize="11" fill={C.ker} fontStyle="italic">
          ker(K_SS)
        </text>
      </>
    );
  } else if (kerIdx.length === 3) {
    kerShape = (
      <text x="200" y="22" textAnchor="middle" fontFamily="Georgia, serif" fontStyle="italic" fontSize="13" fill={C.ker}>
        ker(K_SS) = entire output space
      </text>
    );
  }

  // Eigenvector arrows
  const eigArrows = [];
  for (let i = 0; i < 3; i++) {
    const v = V[i];
    const lam = lambdas[i];
    const color = colors[i];
    if (isKer(lam)) {
      const tip = project(vs(v, 0.32));
      eigArrows.push(
        <g key={`eig-${i}`}>
          <line x1={O[0]} y1={O[1]} x2={tip[0]} y2={tip[1]} stroke={color} strokeWidth="1" strokeDasharray="2 2" opacity="0.55" />
          <text x={tip[0] + 6} y={tip[1] - 3} fontFamily="ui-monospace, monospace" fontSize="10.5" fill={color} opacity="0.7">v{i + 1}</text>
        </g>
      );
    } else {
      const len = Math.sqrt(Math.abs(lam));
      const sign = lam < 0 ? -1 : 1;
      const tip = project(vs(v, len * sign));
      eigArrows.push(
        <g key={`eig-${i}`}>
          <line
            x1={O[0]} y1={O[1]} x2={tip[0]} y2={tip[1]}
            stroke={color} strokeWidth="2.3"
            markerEnd={`url(#arrow-${i})`}
          />
          <text x={tip[0] + 6} y={tip[1] - 4} fontFamily="ui-monospace, monospace" fontSize="11.5" fill={color} fontWeight="500">
            v{i + 1}{lam < 0 ? ' (λ<0)' : ''}
          </text>
        </g>
      );
    }
  }

  const gDashed = gPerpMag > 0.04 && gParMag < 0.04;

  return (
    <svg viewBox="0 0 400 400" preserveAspectRatio="xMidYMid meet" className="w-full h-auto" role="img" aria-label="Three-dimensional output space showing eigenvectors and g vector decomposition">
      <defs>
        {[0, 1, 2].map(i => (
          <marker key={i} id={`arrow-${i}`} viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M2 1L8 5L2 9" fill="none" stroke={colors[i]} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          </marker>
        ))}
        <marker id="arrow-g" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M2 1L8 5L2 9" fill="none" stroke={C.g} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </marker>
        <marker id="arrow-axis" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M2 1L8 5L2 9" fill="none" stroke={C.textMuted} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </marker>
      </defs>

      {/* Coordinate axes */}
      {[0, 1, 2].map(i => {
        const dir = [0, 0, 0]; dir[i] = 1.7;
        const p = project(dir);
        const offX = i === 0 ? 7 : (i === 1 ? -7 : 0);
        const offY = i === 2 ? -6 : 12;
        const anchor = i === 1 ? 'end' : (i === 2 ? 'middle' : 'start');
        return (
          <g key={`axis-${i}`}>
            <line x1={O[0]} y1={O[1]} x2={p[0]} y2={p[1]} stroke={C.textMuted} strokeWidth="0.5" strokeDasharray="2 3" opacity="0.55" markerEnd="url(#arrow-axis)" />
            <text x={p[0] + offX} y={p[1] + offY} fontFamily="ui-monospace, monospace" fontSize="10.5" fill={C.textMuted} textAnchor={anchor} opacity="0.85">u{i + 1}</text>
          </g>
        );
      })}

      {/* Kernel subspace */}
      {kerShape}

      {/* Eigenvectors */}
      {eigArrows}

      {/* g decomposition */}
      {drawDecomp && (
        <>
          <line x1={gParTip[0]} y1={gParTip[1]} x2={gTip[0]} y2={gTip[1]} stroke={C.g} strokeWidth="0.6" strokeDasharray="3 3" opacity="0.45" />
          <line x1={gPerpTip[0]} y1={gPerpTip[1]} x2={gTip[0]} y2={gTip[1]} stroke={C.g} strokeWidth="0.6" strokeDasharray="3 3" opacity="0.45" />
          <line x1={O[0]} y1={O[1]} x2={gParTip[0]} y2={gParTip[1]} stroke={C.g} strokeWidth="1.8" opacity="0.85" markerEnd="url(#arrow-g)" />
          <text x={gParTip[0] + 6} y={gParTip[1] + 13} fontFamily="ui-monospace, monospace" fontSize="10.5" fill={C.g} fontWeight="500">−g∥</text>
          <line x1={O[0]} y1={O[1]} x2={gPerpTip[0]} y2={gPerpTip[1]} stroke={C.g} strokeWidth="1.8" strokeDasharray="4 3" opacity="0.85" markerEnd="url(#arrow-g)" />
          <text x={gPerpTip[0] + 6} y={gPerpTip[1] + 13} fontFamily="ui-monospace, monospace" fontSize="10.5" fill={C.g} fontStyle="italic">−g⊥ wasted</text>
        </>
      )}

      {/* g vector */}
      <line x1={O[0]} y1={O[1]} x2={gTip[0]} y2={gTip[1]} stroke={C.g} strokeWidth="2.6" strokeDasharray={gDashed ? '5 3' : undefined} markerEnd="url(#arrow-g)" />
      <text x={gTip[0] + 8} y={gTip[1] - 4} fontFamily="ui-monospace, monospace" fontSize="12.5" fill={C.g} fontWeight="600">−g</text>

      <circle cx={O[0]} cy={O[1]} r="2.6" fill={C.text} />
    </svg>
  );
}

// ---------- Main component ----------
export default function App() {
  const [K, setK] = useState([[1, 1, 0], [1, 1, 0], [0, 0, 1]]);
  const [gMode, setGMode] = useState('smallest');
  const [activePreset, setActivePreset] = useState('duplicates');

  const { values: lambdas, vectors: V } = useMemo(() => jacobiEigen(K), [K]);

  const g = useMemo(() => {
    if (gMode === 'mixed') return [0.75, -0.45, 0.9];
    if (gMode === 'smallest') return vs(V[2], 1.25);
    if (gMode === 'largest') return vs(V[0], 1.25);
    return [0, 0, 0];
  }, [gMode, V]);

  const updateEntry = (i, j, val) => {
    const next = K.map(row => [...row]);
    next[i][j] = val;
    if (i !== j) next[j][i] = val;
    setK(next);
    setActivePreset(null);
  };

  const applyPreset = name => {
    setK(PRESETS[name].K.map(row => [...row]));
    setActivePreset(name);
  };

  const rank = lambdas.filter(l => !isKer(l)).length;
  const kerDim = 3 - rank;
  const hasNegative = lambdas.some(l => l < -EPS);

  const statusText = kerDim === 0
    ? <>rank(K_SS) = 3, dim(ker) = 0. Every output direction is reachable; training residual decays to zero in every direction.</>
    : kerDim === 1
      ? <>rank(K_SS) = 2, dim(ker) = 1. One direction in output space is permanently frozen — any residual along it persists forever.</>
      : kerDim === 2
        ? <>rank(K_SS) = 1, dim(ker) = 2. Only one direction can move; the entire orthogonal plane is unreachable.</>
        : <>rank(K_SS) = 0, dim(ker) = 3. No gradient signal anywhere — model is dynamically inert.</>;

  const fmt = x => (Math.abs(x) < 0.005 ? ' 0.00' : (x >= 0 ? ' ' : '') + x.toFixed(2));

  return (
    <div className="min-h-screen bg-stone-50 text-stone-900 font-serif">
      <div className="max-w-2xl mx-auto px-4 py-8 sm:px-6 sm:py-12">
        <h1 className="text-2xl sm:text-3xl font-medium tracking-tight leading-tight mb-2">
          The kernel of <code className="font-mono text-[0.92em]">K<sub>SS</sub></code>, made visible
        </h1>
        <p className="text-stone-600 italic mb-8 text-base leading-relaxed">
          Three training points, scalar output, squared loss — so output space is just ℝ³ and the eigendecomposition is something you can actually look at. Edit the matrix and everything else follows from it.
        </p>

        {/* Matrix input */}
        <section className="mb-6">
          <div className="text-[10.5px] font-semibold uppercase tracking-widest text-stone-500 mb-3 font-sans">
            K<sub>SS</sub> — symmetric, edit any cell
          </div>
          <div className="bg-stone-100 border border-stone-200 rounded-sm p-4 sm:p-5">
            <div className="grid grid-cols-3 gap-2 max-w-sm mx-auto">
              {[0, 1, 2].map(i =>
                [0, 1, 2].map(j => (
                  <MatrixCell
                    key={`${i}-${j}`}
                    value={K[i][j]}
                    onChange={val => updateEntry(i, j, val)}
                    isMirror={j > i}
                  />
                ))
              )}
            </div>
            <div className="text-[11px] text-stone-500 italic text-center mt-3 font-sans">
              Upper-triangle entries mirror the lower triangle.
            </div>
          </div>
        </section>

        {/* Presets */}
        <section className="mb-6">
          <div className="text-[10.5px] font-semibold uppercase tracking-widest text-stone-500 mb-2 font-sans">
            Presets
          </div>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(PRESETS).map(([key, p]) => (
              <button
                key={key}
                onClick={() => applyPreset(key)}
                className={`px-3.5 py-2 rounded-full border text-[13px] font-medium font-sans transition-colors ${
                  activePreset === key
                    ? 'bg-stone-900 text-stone-50 border-stone-900'
                    : 'bg-transparent text-stone-600 border-stone-300 hover:border-stone-500 hover:text-stone-900'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
          {activePreset && (
            <p className="text-stone-600 italic text-sm mt-3 leading-relaxed">
              {PRESETS[activePreset].desc}
            </p>
          )}
        </section>

        {/* Visualization */}
        <div className="bg-stone-100 border border-stone-200 rounded-sm my-6 py-2">
          <Viz V={V} lambdas={lambdas} g={g} />
        </div>

        {/* g direction */}
        <section className="mb-6">
          <div className="text-[10.5px] font-semibold uppercase tracking-widest text-stone-500 mb-2 font-sans">
            Direction of −g
          </div>
          <div className="flex flex-wrap gap-1.5">
            {[
              ['mixed', 'Generic mix'],
              ['smallest', 'Along smallest λ'],
              ['largest', 'Along largest λ']
            ].map(([key, label]) => (
              <button
                key={key}
                onClick={() => setGMode(key)}
                className={`px-3.5 py-2 rounded-full border text-[13px] font-medium font-sans transition-colors ${
                  gMode === key
                    ? 'bg-[#4A2E68] text-white border-[#4A2E68]'
                    : 'bg-transparent text-stone-600 border-stone-300 hover:border-stone-500 hover:text-stone-900'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </section>

        {/* Numerics */}
        <section className="bg-stone-100 border border-stone-200 rounded-sm p-5 sm:p-6">
          <div className="grid grid-cols-1 sm:grid-cols-[auto_1fr] gap-6 sm:gap-8 items-start font-mono text-[12.5px] leading-relaxed">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-widest text-stone-500 mb-2 font-sans">
                Reconstructed K<sub>SS</sub>
              </div>
              <div className="inline-grid grid-cols-3 gap-x-4 gap-y-1 tabular-nums">
                {K.flat().map((v, i) => (
                  <div key={i} className="text-right min-w-[44px]">
                    {Math.abs(v) < 0.005 ? '0.00' : v.toFixed(2)}
                  </div>
                ))}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-widest text-stone-500 mb-2 font-sans">
                Eigenpairs
              </div>
              {lambdas.map((lam, i) => {
                const color = [C.c1, C.c2, C.c3][i];
                return (
                  <div key={i} className="grid grid-cols-[minmax(86px,auto)_1fr] gap-2.5 items-baseline tabular-nums">
                    <span style={{ color, fontWeight: 500 }}>
                      λ{i + 1} = {lam.toFixed(2)}
                    </span>
                    <span>
                      v{i + 1} = ({V[i].map(fmt).join(',')})
                      {isKer(lam) && (
                        <span className="font-serif italic text-stone-500 ml-2 text-[12.5px]">∈ ker</span>
                      )}
                      {lam < -EPS && (
                        <span className="font-serif italic text-red-700 ml-2 text-[12.5px]">λ &lt; 0</span>
                      )}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-4 pt-4 border-t border-stone-200 font-serif italic text-[15px] text-stone-600 leading-relaxed">
            <span className="font-mono not-italic text-[13.5px] text-stone-900 font-medium">
              {statusText}
            </span>
          </div>

          {hasNegative && (
            <div className="mt-3 text-[13px] text-red-700 italic font-serif">
              Note: K<sub>SS</sub> has a negative eigenvalue, so this matrix isn't a valid NTK (which must be PSD). The decomposition still works algebraically, but gradient flow along those directions would amplify residual rather than decay it.
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
