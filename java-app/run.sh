#!/bin/bash
# Start the MyOura Java UI (JDK 17+). Backend must be running: python main.py api
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
command -v java >/dev/null || { echo "Java 17+ not found. Install a JDK (e.g. Temurin 21)."; exit 1; }
exec java java-app/src/MyOuraServer.java
