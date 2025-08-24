import React from 'react'
import ReactDOM from 'react-dom/client'
import App from '../App.tsx'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <div style={{ padding: '20px', backgroundColor: '#0a0a0a', minHeight: '100vh' }}>
      <h1 style={{ 
        textAlign: 'center', 
        marginBottom: '20px', 
        fontSize: '2rem', 
        fontWeight: 'bold',
        color: 'white'
      }}>
        Interactive 3D Gaussian Splatting Demo
      </h1>
      <App />
    </div>
  </React.StrictMode>,
)