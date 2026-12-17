
import { useMemo } from 'react'
import * as THREE from 'three'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Environment } from '@react-three/drei'
import './App.css'

function TurbineBlade() {
  const geometry = useMemo(() => {
    const vertices = []
    const indices = []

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

        const rotatedX = x * Math.cos(twist) - z * Math.sin(twist)
        const rotatedZ = x * Math.sin(twist) + z * Math.cos(twist)

        vertices.push(rotatedX, y, rotatedZ)
      }
    }

    for (let i = 0; i < sections; i++) {
      for (let j = 0; j < pointsPerSection; j++) {
        const a = i * pointsPerSection + j
        const b = i * pointsPerSection + (j + 1) % pointsPerSection
        const c = (i + 1) * pointsPerSection + j
        const d =
          (i + 1) * pointsPerSection + (j + 1) % pointsPerSection

        indices.push(a, c, b)
        indices.push(b, c, d)
      }
    }

    const result = new THREE.BufferGeometry()
    result.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(vertices, 3),
    )
    result.setIndex(indices)
    result.computeVertexNormals()

    return result
  }, [])

  return (
    <mesh geometry={geometry} castShadow receiveShadow>
      <meshStandardMaterial
        color="#9ba9b8"
        metalness={0.82}
        roughness={0.28}
        side={THREE.DoubleSide}
      />
    </mesh>
  )
}

function Scene() {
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

      <TurbineBlade />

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
          Prototype Environment
        </div>
      </header>

      <section className="page-heading">
        <div>
          <p className="eyebrow">INDUSTRIAL DIGITAL TWIN</p>
          <h2>Turbine Blade Visualization</h2>
          <p className="subtitle">
            3D geometry preview for thermal simulation integration
          </p>
        </div>

        <div className="model-tag">3D MODEL · PLACEHOLDER</div>
      </section>

      <section className="workspace">
        <div className="viewer">
          <div className="viewer-label">
            <span>GEOMETRY VIEWER</span>
            <span>Drag to rotate · Scroll to zoom</span>
          </div>

          <div className="canvas-container">
            <Scene />
          </div>

          <div className="viewer-footer">
            <span>Coordinate system: X · Y · Z</span>
            <span>Procedural geometry</span>
          </div>
        </div>

        <aside className="side-panel">
          <div className="panel-section">
            <p className="eyebrow">MODEL INFORMATION</p>
            <h3>Turbine Blade</h3>
            <p className="panel-description">
              Initial geometric prototype for the AeroTwin thermal PINN
              project.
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
            <span>Rendering</span>
            <strong>WebGL</strong>
          </div>

          <div className="model-property">
            <span>Simulation</span>
            <strong className="pending">Pending</strong>
          </div>

          <div className="panel-note">
            <strong>Next integration</strong>
            <p>
              Import turbine CAD geometry and connect PINN temperature
              predictions for thermal visualization.
            </p>
          </div>
        </aside>
      </section>

      <footer className="dashboard-footer">
        AeroTwin:PINNs · Development Prototype · 2026
      </footer>
    </main>
  )
}

export default App
