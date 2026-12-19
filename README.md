# Immich Machine Learning für NVIDIA DGX Spark (GB10)

[![Build](https://github.com/Alex10000121/immich-ml-dgx-spark/actions/workflows/build.yml/badge.svg)](https://github.com/Alex10000121/immich-ml-dgx-spark/actions/workflows/build.yml)
![Plattform](https://img.shields.io/badge/platform-linux%2Farm64-blue)
![CUDA](https://img.shields.io/badge/CUDA-13-76b900)

GPU-beschleunigtes **Immich Machine Learning** für die **NVIDIA DGX Spark**
(GB10, Blackwell, Compute Capability 12.1, ARM64, CUDA 13). Das offizielle
Immich-CUDA-Image gibt es nur für x86_64. Dieses Projekt baut ein ARM64-Image
aus dem unveränderten Immich-Quellcode des jeweiligen Release-Tags und tauscht
nur die ONNX-Runtime-Komponente aus.

> Inoffizielles Community-Projekt. Es steht in keiner Verbindung zum
> Immich-Projekt oder zu NVIDIA.

## Inhalt

- [Features](#features)
- [Komponenten](#komponenten)
- [Schnellstart](#schnellstart)
- [Konfiguration](#konfiguration)
- [Verifikation](#verifikation)
- [Image selbst bauen](#image-selbst-bauen)
- [Automatischer Build (GitHub Actions)](#automatischer-build-github-actions)
- [Update auf ein neues Immich-Release](#update-auf-ein-neues-immich-release)
- [Bekannte Hinweise](#bekannte-hinweise)
- [Quellen](#quellen)

## Features

- Native **linux/arm64**-Builds mit CUDA 13 und cuDNN 9
- **ONNX Runtime GPU** als offizielles aarch64-Wheel, kein Source-Build
- Immich-Code und Python-Abhängigkeiten stammen unverändert aus dem Release-Tag
  (`uv sync --frozen` mit der `uv.lock` des Tags)
- **Kein stiller CPU-Fallback:** Der Container bricht beim Start ab, wenn der
  `CUDAExecutionProvider` fehlt
- Build und Veröffentlichung nach GHCR per GitHub Actions auf einem nativen
  ARM-Runner

## Komponenten

| Komponente | Quelle |
|---|---|
| Immich-Code | Release-Tag von [immich-app/immich](https://github.com/immich-app/immich), beim Build geklont |
| Basisimage | `nvidia/cuda:13.x-cudnn-runtime-ubuntu24.04` (ARM64), siehe `Dockerfile` |
| ONNX Runtime | `onnxruntime-gpu`, in der `Dockerfile` festgelegt (aarch64-Wheel) |
| Python | 3.12 (Ubuntu 24.04) |
| Image | `ghcr.io/alex10000121/immich-ml-spark` mit den Tags `:<VERSION>` und `:latest` |

Das offizielle Immich-Image verwendet CUDA 12 und GPU-Wheels nur für x86_64.
Dieses Projekt ersetzt ausschliesslich das CUDA-Extra der Abhängigkeiten durch
die ARM64-Variante von ONNX Runtime.

Version eines Images anzeigen:

```bash
docker run --rm --entrypoint printenv \
  ghcr.io/alex10000121/immich-ml-spark:latest IMMICH_SOURCE_REF IMMICH_SOURCE_COMMIT

docker run --rm --entrypoint python \
  ghcr.io/alex10000121/immich-ml-spark:latest \
  -c "import onnxruntime as o; print(o.__version__)"
```

## Schnellstart

Voraussetzungen auf der Spark: Docker mit NVIDIA Container Toolkit.

```bash
docker pull ghcr.io/alex10000121/immich-ml-spark:<VERSION>
mkdir -p /opt/docker/immich-ml/cache
```

`<VERSION>` ist das Immich-Release des Servers, zum Beispiel `v4.0.0`. Danach
den Stack aus `docker-compose.yml` starten, direkt oder über Portainer:

```bash
IMMICH_ML_VERSION=<VERSION> docker compose up -d
```

Auf dem Immich-Server unter **Administration → Einstellungen → Machine
Learning** die URL setzen:

```text
http://<IP-der-DGX-Spark>:3003
```

> Das GHCR-Paket muss unter *Packages → `immich-ml-spark` → Package settings*
> auf **Public** stehen, damit `docker pull` ohne Anmeldung funktioniert.

## Konfiguration

Die Konfiguration steckt in [`docker-compose.yml`](docker-compose.yml) und lässt
sich über Umgebungsvariablen anpassen (in Portainer unter *Environment
variables*):

| Variable | Bedeutung | Standard |
|---|---|---|
| `IMMICH_ML_VERSION` | Image-Tag, muss zur Version des Immich-Servers passen | siehe Compose-Datei |
| `IMMICH_ML_PORT` | Host-Port, intern läuft der Dienst auf `3003` | `3003` |
| `IMMICH_ML_CACHE` | Host-Pfad des Modell-Caches, muss schreibbar sein | `/opt/docker/immich-ml/cache` |
| `HF_TOKEN` | Optional, höhere Rate-Limits beim Modell-Download von Hugging Face | leer |

Weitere Hinweise:

- Das Image läuft mit `DEVICE=cuda` und dem NVIDIA-Runtime. Ein Docker-Netzwerk
  ausserhalb des Stacks ist nicht nötig, der Immich-Server erreicht den Dienst
  über die IP der Spark und den veröffentlichten Port.
- `MACHINE_LEARNING_MODEL_TTL=0` hält die Modelle dauerhaft im GPU-Speicher.
  Wird der Speicher knapp, die Zeile entfernen (Standard: Entladen nach 300 s
  Leerlauf).
- Für den Dauerbetrieb eine feste Version statt `:latest` verwenden.
- Läuft auf dem Standardport schon ein anderer ML-Container, `IMMICH_ML_PORT`
  auf einen freien Wert setzen, zum Beispiel `3004`.

## Verifikation

Nach dem Start prüfen:

```bash
curl http://localhost:3003/ping
docker logs immich-machine-learning-spark 2>&1 | grep -i provider
docker exec immich-machine-learning-spark python -c \
  "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
nvidia-smi
```

Erwartet:

- `/ping` antwortet mit `pong` (HTTP 200)
- Provider-Liste: `['CUDAExecutionProvider', 'CPUExecutionProvider']`
- Log: `Setting execution providers to ['CUDAExecutionProvider', ...]`
- `nvidia-smi` zeigt den ML-Worker-Prozess mit GPU-Speicher; bei Inferenz steigt
  die GPU-Auslastung

Eigenständiger CUDA-Test ohne laufenden Dienst:

```bash
docker run --rm --gpus all --entrypoint python \
  ghcr.io/alex10000121/immich-ml-spark:latest /usr/src/verify-cuda.py
```

Referenzmessung (Release v4.0.0, 2026-12-19, Modell `ViT-B-32__openai`):

| Test | Ergebnis |
|---|---|
| `GET /ping` | 200 `pong` |
| Provider | `CUDAExecutionProvider`, `CPUExecutionProvider` |
| CLIP-Text und -Bild `/predict` | HTTP 200, 512 finite Embedding-Werte |
| GPU-Speicher (Container) | ca. 330 bis 380 MiB |
| GPU-Last bei erster Inferenz | bis 96 % |

## Image selbst bauen

Voraussetzung: Docker mit Zugriff auf den Docker-Daemon, Internetzugang.

```bash
./build.sh              # neueste stabile Immich-Release
./build.sh <VERSION>    # bestimmte Version, zum Beispiel v4.0.0
```

`build.sh` klont den Immich-Quellcode nach `src/` (am gewählten Tag), prüft auf
einen sauberen Checkout und baut für `linux/arm64`. Standardmässig wird
`sudo docker` verwendet; mit `DOCKER=docker ./build.sh` lässt sich das
überschreiben. Das Build-Protokoll liegt in `build.log`. Befindet sich in
`src/` bereits ein anderer Tag, muss der Ordner vor dem Neubau verschoben
werden; das Skript löscht nichts automatisch.

Das fertige Image ist etwa 6,6 GB gross.

## Automatischer Build (GitHub Actions)

Der Workflow **Build Immich ML ARM64 image** (`.github/workflows/build.yml`)
baut nativ auf `ubuntu-24.04-arm` und veröffentlicht nach GHCR:

- **Manuell** über *Actions → Run workflow*, optional mit Immich-Tag; ohne Angabe
  wird die neueste stabile Release verwendet
- **Zeitgesteuert:** Der Lauf vergleicht die neueste Release mit den Tags im
  GHCR-Paket und überspringt den Build, wenn die Version schon existiert (der
  Zeitplan steht im `cron`-Eintrag des Workflows; geplante Läufe starten nur
  auf dem Default-Branch)
- **Bei Änderungen** an `Dockerfile`, `build.sh` oder dem Workflow selbst

Der Smoke-Test auf dem Runner prüft, ob der CUDA-Provider im Image eingetragen
ist. Der Test mit echter GPU ist dort nicht möglich und erfolgt auf der Spark
(siehe [Verifikation](#verifikation)).

## Update auf ein neues Immich-Release

1. Neueste stabile Version prüfen:

   ```bash
   curl -fsSL https://api.github.com/repos/immich-app/immich/releases/latest \
     | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["tag_name"], "prerelease=", r["prerelease"])'
   ```

2. Workflow für diesen Tag laufen lassen (oder den nächsten Zeitplan abwarten)
   und auf einen grünen Lauf warten.
3. `IMMICH_ML_VERSION` auf die neue Version setzen und den Stack mit neuem
   Image deployen (in Portainer: *Pull and redeploy*).
4. Log, Provider, `/ping` und einen Smart-Search-Job prüfen.
5. **Danach** den Immich-Server auf dieselbe Version aktualisieren. Server und
   ML-Dienst sollen immer dieselbe Version haben.

## Bekannte Hinweise

- **Nur getestet auf ARM64 mit CUDA 13:** Nicht vorgesehen sind AMD64, Jetson
  (L4T), ältere Treiber und CUDA 12.
- **Meldung `No registered plugin EP device found`:** Sie wird von neueren
  ONNX-Runtime-Versionen ausgegeben. Die folgenden Sessions verwenden
  nachweislich den `CUDAExecutionProvider`, es handelt sich nicht um einen
  CPU-Fallback.
- **Memcpy-Hinweis:** ORT fügt bei einigen Graphen Kopier-Knoten zwischen CPU
  und GPU ein. Das kann die Leistung geringfügig beeinflussen.
- **Erster Modell-Download:** Modelle werden beim ersten Request von Hugging
  Face geladen. Der Cache muss dauerhaft und schreibbar sein.
- **`nvidia-smi` im Leerlauf:** Die Auslastung kann kurzzeitig 0 % anzeigen.
  Speicherbelegung und Provider-Nachweis sind zusammen zu bewerten.
- **Keine TensorRT-RTX-Optimierung:** Sie ist im Immich-CUDA-Extra nur für
  x86_64 vorgesehen und nicht installiert.

## Quellen

- [Immich Releases](https://github.com/immich-app/immich/releases)
- [Immich: ARM64-CUDA-Diskussion](https://github.com/immich-app/immich/discussions/10647)
- [NVIDIA-Forum: Immich auf DGX Spark / GB10](https://forums.developer.nvidia.com/t/immich-picture-library-alternative-to-google-photos-icloud-photos/366957)
- [ONNX Runtime Releases](https://github.com/microsoft/onnxruntime/releases)
- [PyPI: onnxruntime-gpu](https://pypi.org/project/onnxruntime-gpu/)