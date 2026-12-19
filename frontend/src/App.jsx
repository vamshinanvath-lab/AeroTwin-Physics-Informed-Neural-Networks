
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

function TurbineBlade({ temperatures }) {
  const geometry = useMemo(() => {
    const vertices = []
    const indices = []
    const colors = []

    const sections = 36
    const pointsPerSection = 48

    for (let i = 0; i <= sections; i++) {
      const t = i / sections

      const y = -2.2 + t * 4.4
      const chord = 0.85 - t * 0.42
      const thickness = 0.17 * (1 - t * 0.65)
      const twist = t * 0.45

      for (let j = 0; j < pointsPerSection; j++) {
        const angle = (j / pointsPerSection) * Math.PI * 2

        const x = chord * Math.cos(angle)
        const z = thickness * Math.sin(angle)

        const rotatedX =
          x * Math.cos(twist) - z * Math.sin(twist)

        const rotatedZ =
          x * Math.sin(twist) + z * Math.cos(twist)

        vertices.push(rotatedX, y, rotatedZ)

        if (temperatures && temperatures.length === 1776) {
          const min = Math.min(...temperatures)
          const max = Math.max(...temperatures)

          const normalized =
            max - min > 1e-12
              ? (temperatures[i * pointsPerSection + j] - min) /
                (max - min)
              : 0.5

          const color = getTemperatureColor(normalized)

          colors.push(color.r, color.g, color.b)
        }
      }
    }

    for (let i = 0; i < sections; i++) {
      for (let j = 0; j < pointsPerSection; j++) {
        const a = i * pointsPerSection + j
        const b = i * pointsPerSection + (j + 1) % pointsPerSection
        const c = (i + 1) * pointsPerSection + j
        const d =
          (i + 1) * pointsPerSection +
          (j + 1) % pointsPerSection

        indices.push(a, c, b)
        indices.push(b, c, d)
      }
    }

    const result = new THREE.BufferGeometry()

    result.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(vertices, 3),
    )

    if (colors.length === vertices.length) {
      result.setAttribute(
        'color',
        new THREE.Float32BufferAttribute(colors, 3),
      )
    }

    result.setIndex(indices)
    result.computeVertexNormals()

    return result
  }, [temperatures])

  return (
    <mesh geometry={geometry} castShadow receiveShadow>
      <meshStandardMaterial
        color={temperatures ? '#ffffff' : '#9ba9b8'}
        vertexColors={Boolean(temperatures)}
        metalness={0.35}
        roughness={0.4}
        side={THREE.DoubleSide}
      />
    </mesh>
  )
}

function Scene({ temperatures }) {
  return (
    <Canvas
      camera={{ position: [4.5, 2.5, 5.5], fov: 45 }}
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

      <TurbineBlade temperatures={temperatures} />

      <gridHelper
        args={[10, 20, '#344454', '#253341']}
        position={[0, -2.25, 0]}
      />

      <OrbitControls
        enableDamping
        dampingFactor={0.08}
        minDistance={3}
        maxDistance={12}
      />

      <Environment preset="studio" />
    </Canvas>
  )
}

function App() {
  const [temperatureData, setTemperatureData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    fetch('/temperature_field.json')
      .then((response) => {
        if (!response.ok) {
          throw new Error('Temperature data file could not be loaded.')
        }

        return response.json()
      })
      .then((data) => {
        if (
          !Array.isArray(data.temperatures) ||
          data.temperatures.length !== 1776
        ) {
          throw new Error('Temperature data does not match blade geometry.')
        }

        setTemperatureData(data)
      })
      .catch((err) => {
        setError(err.message)
      })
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
            PINN-predicted temperature distribution on the 3D blade
          </p>
        </div>

        <div className="model-tag">3D MODEL · THERMAL DEMO</div>
      </section>

      <section className="workspace">
        <div className="viewer">
          <div className="viewer-label">
            <span>TEMPERATURE HEATMAP</span>
            <span>Drag to rotate · Scroll to zoom</span>
          </div>

          <div className="canvas-container">
            <Scene temperatures={temperatures} />
          </div>

          <div className="viewer-footer">
            <span>Coordinate system: X · Y · Z</span>
            <span>
              {temperatures ? 'PINN prediction' : 'Loading temperature data'}
            </span>
          </div>
        </div>

        <aside className="side-panel">
          <div className="panel-section">
            <p className="eyebrow">MODEL INFORMATION</p>
            <h3>Turbine Blade</h3>
            <p className="panel-description">
              Procedural geometry with temperature values predicted by
              the trained DeepXDE PINN.
            </p>
          </div>

          <div className="panel-divider" />

          <div className="model-property">
            <span>Geometry</span>
            <strong>Procedural</strong>
          </div>

          <div className="model-property">
            <span>Visualization</span>
            <strong>Three.js</strong>
          </div>

          <div className="model-property">
            <span>PINN model</span>
            <strong>Weighted</strong>
          </div>

          <div className="model-property">
            <span>Vertices</span>
            <strong>{temperatureData?.vertex_count ?? 'Loading'}</strong>
          </div>

          <div className="model-property">
            <span>Simulation time</span>
            <strong>{temperatureData?.simulation_time ?? '--'}</strong>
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
              {temperatureData?.temperature_min?.toFixed(4) ?? '--'}
            </strong>
          </div>

          <div className="model-property">
            <span>Maximum prediction</span>
            <strong>
              {temperatureData?.temperature_max?.toFixed(4) ?? '--'}
            </strong>
          </div>

          <div className="panel-note">
            <strong>Demonstration limitation</strong>
            <p>
              Normalized coordinates and assumed thermal properties are
              used. This is not a validated physical turbine simulation.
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
        AeroTwin:PINNs · PINN Thermal Demonstration · 2026
      </footer>
    </main>
  )
}

export default App
