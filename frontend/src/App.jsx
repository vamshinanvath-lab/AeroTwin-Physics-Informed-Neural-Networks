import { useEffect, useMemo, useState } from 'react'
import * as THREE from 'three'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Environment } from '@react-three/drei'
import './App.css'

function getTemperatureColor(value) {
  const stops = [
    { position: 0.0, color: new THREE.Color('#1645d8') },
    { position: 0.25, color: new THREE.Color('#00bce5') },
    { position: 0.5, color: new THREE.Color('#36c878') },
    { position: 0.75, color: new THREE.Color('#ffe34d') },
    { position: 1.0, color: new THREE.Color('#e83232') },
  ]

  const scaled = Math.max(0, Math.min(1, value))

  for (let i = 0; i < stops.length - 1; i++) {
    const current = stops[i]
    const next = stops[i + 1]

    if (scaled <= next.position) {
      const localValue =
        (scaled - current.position) /
        (next.position - current.position)

      return current.color.clone().lerp(next.color, localValue)
    }
  }

  return stops[stops.length - 1].color.clone()
}

function TurbineBlade({ data }) {
  const geometry = useMemo(() => {
    if (!data?.vertices || !data?.faces || !data?.temperatures) {
      return null
    }

    const vertices = data.vertices
    const faces = data.faces
    const temperatures = data.temperatures

    if (
      vertices.length !== temperatures.length ||
      faces.length !== data.face_count
    ) {
      throw new Error('CAD mesh and temperature data do not match.')
    }

    const positions = []
    const colors = []

    const minimum = Math.min(...temperatures)
    const maximum = Math.max(...temperatures)
    const temperatureRange = maximum - minimum

    // Center and scale the actual CAD model for the Three.js scene.
    const boundsMin = [Infinity, Infinity, Infinity]
    const boundsMax = [-Infinity, -Infinity, -Infinity]

    for (const vertex of vertices) {
      for (let axis = 0; axis < 3; axis++) {
        boundsMin[axis] = Math.min(boundsMin[axis], vertex[axis])
        boundsMax[axis] = Math.max(boundsMax[axis], vertex[axis])
      }
    }

    const center = boundsMin.map(
      (value, axis) => (value + boundsMax[axis]) / 2
    )

    const maxExtent = Math.max(
      ...boundsMax.map((value, axis) => value - boundsMin[axis])
    )

    const scale = 6.5 / maxExtent

    for (let i = 0; i < vertices.length; i++) {
      const vertex = vertices[i]

      positions.push(
        (vertex[0] - center[0]) * scale,
        (vertex[1] - center[1]) * scale,
        (vertex[2] - center[2]) * scale
      )

      const normalized =
        temperatureRange > 1e-12
          ? (temperatures[i] - minimum) / temperatureRange
          : 0.5

      const color = getTemperatureColor(normalized)

      colors.push(color.r, color.g, color.b)
    }

    const indices = faces.flat()

    const result = new THREE.BufferGeometry()

    result.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(positions, 3)
    )

    result.setAttribute(
      'color',
      new THREE.Float32BufferAttribute(colors, 3)
    )

    result.setIndex(indices)
    result.computeVertexNormals()
    result.computeBoundingSphere()

    return result
  }, [data])

  useEffect(() => {
    return () => geometry?.dispose()
  }, [geometry])

  if (!geometry) return null

  return (
    <mesh geometry={geometry} castShadow receiveShadow>
      <meshStandardMaterial
        color="#ffffff"
        vertexColors
        metalness={0.3}
        roughness={0.45}
        side={THREE.DoubleSide}
      />
    </mesh>
  )
}

function Scene({ data }) {
  return (
    <Canvas
      camera={{ position: [3.8, 2.8, 4.5], fov: 40 }}
      shadows
    >
      <color attach="background" args={['#101923']} />

      <ambientLight intensity={0.8} />

      <directionalLight
        position={[5, 7, 5]}
        intensity={2.2}
        castShadow
      />

      <pointLight position={[-4, 2, -3]} intensity={1.2} />

      <TurbineBlade data={data} />

      <gridHelper
        args={[8, 20, '#344454', '#253341']}
        position={[0, -2.3, 0]}
      />

      <OrbitControls
        enableDamping
        dampingFactor={0.08}
        minDistance={2}
        maxDistance={10}
      />

      <Environment preset="studio" />
    </Canvas>
  )
}

function App() {
  const [temperatureData, setTemperatureData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    fetch('/aerotwin_temperature_field.json')
      .then((response) => {
        if (!response.ok) {
          throw new Error('AeroTwin temperature data could not be loaded.')
        }

        return response.json()
      })
      .then((data) => {
        if (
          !Array.isArray(data.vertices) ||
          !Array.isArray(data.faces) ||
          !Array.isArray(data.temperatures) ||
          data.vertices.length !== data.temperatures.length ||
          data.vertices.length !== data.vertex_count ||
          data.faces.length !== data.face_count
        ) {
          throw new Error('Invalid CAD geometry or temperature data.')
        }

        setTemperatureData(data)
      })
      .catch((err) => setError(err.message))
  }, [])

  const temperatures = temperatureData?.temperatures

  return (
    <main className="dashboard">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">A</div>
          <div>
            <h1>AeroTwin</h1>
            <span>PHYSICS-INFORMED DIGITAL TWIN</span>
          </div>
        </div>

        <div className="project-status">
          <span className="status-dot" />
          {temperatures ? 'PINN Data Loaded' : 'Loading PINN Data'}
        </div>
      </header>

      <section className="page-heading">
        <div>
          <p className="eyebrow">INDUSTRIAL DIGITAL TWIN</p>
          <h2>Turbine Blade Thermal Visualization</h2>
          <p className="subtitle">
            Geometry-aware PyTorch PINN temperature distribution
          </p>
        </div>

        <div className="model-tag">AEROTWIN-TB01 · THERMAL DEMO</div>
      </section>

      <section className="workspace">
        <div className="viewer">
          <div className="viewer-label">
            <span>3D TEMPERATURE HEATMAP</span>
            <span>Drag to rotate · Scroll to zoom</span>
          </div>

          <div className="canvas-container">
            {temperatureData && <Scene data={temperatureData} />}

            {!temperatureData && !error && (
              <p>Loading AeroTwin CAD geometry...</p>
            )}
          </div>

          <div className="viewer-footer">
            <span>Coordinate system: X · Y · Z</span>
            <span>
              {temperatures ? 'PyTorch PINN prediction' : 'Loading'}
            </span>
          </div>
        </div>

        <aside className="side-panel">
          <div className="panel-section">
            <p className="eyebrow">MODEL INFORMATION</p>
            <h3>AeroTwin-TB01</h3>
            <p className="panel-description">
              Actual CAD blade geometry with temperature predictions
              generated by the trained geometry-aware PyTorch PINN.
            </p>
          </div>

          <div className="panel-divider" />

          <div className="model-property">
            <span>Geometry</span>
            <strong>CAD / STL</strong>
          </div>

          <div className="model-property">
            <span>Visualization</span>
            <strong>Three.js</strong>
          </div>

          <div className="model-property">
            <span>PINN model</span>
            <strong>PyTorch</strong>
          </div>

          <div className="model-property">
            <span>Vertices</span>
            <strong>{temperatureData?.vertex_count ?? 'Loading'}</strong>
          </div>

          <div className="model-property">
            <span>Faces</span>
            <strong>{temperatureData?.face_count ?? 'Loading'}</strong>
          </div>

          <div className="model-property">
            <span>Simulation time</span>
            <strong>
              {temperatureData
                ? `${temperatureData.simulation_time_seconds} s`
                : '--'}
            </strong>
          </div>

          <div className="panel-divider" />

          <div className="panel-section">
            <p className="eyebrow">RELATIVE TEMPERATURE SCALE</p>

            <div
              style={{
                height: '14px',
                borderRadius: '8px',
                background:
                  'linear-gradient(to right, #1645d8, #00bce5, #36c878, #ffe34d, #e83232)',
                margin: '12px 0',
              }}
            />

            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                fontSize: '12px',
              }}
            >
              <span>Lower</span>
              <span>Higher</span>
            </div>
          </div>

          <div className="model-property">
            <span>Minimum prediction</span>
            <strong>
              {temperatureData?.temperature_min?.toFixed(2) ?? '--'} K
            </strong>
          </div>

          <div className="model-property">
            <span>Maximum prediction</span>
            <strong>
              {temperatureData?.temperature_max?.toFixed(2) ?? '--'} K
            </strong>
          </div>

          <div className="panel-note">
            <strong>Synthetic demonstration</strong>
            <p>
              Uses a manufactured heat-equation solution and illustrative
              thermal properties. Not validated against real turbine
              operating conditions, CFD, or sensor measurements.
            </p>
          </div>

          {error && (
            <p style={{ color: '#ff7777', fontSize: '12px' }}>
              {error}
            </p>
          )}
        </aside>
      </section>

      <footer className="dashboard-footer">
        AeroTwin:PINNs · Geometry-Aware Thermal Demonstration · 2026
      </footer>
    </main>
  )
}

export default App
