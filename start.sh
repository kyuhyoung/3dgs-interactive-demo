#!/bin/bash

# 3D Gaussian Splatting Demo Start Script
echo "Starting 3D Gaussian Splatting Interactive Demo..."

# Check if Node.js is available
if ! command -v node &> /dev/null; then
    echo "Node.js not found. Loading NVM..."
    export NVM_DIR="$HOME/.nvm"
    [ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"
fi

# Install dependencies if node_modules doesn't exist
if [ ! -d "node_modules" ]; then
    echo "Installing dependencies..."
    npm install
fi

# Start development server
echo "Starting development server..."
npm run dev