# Immich ML für NVIDIA DGX Spark / GB10

Eigenes ARM64-CUDA-Image für Immich Machine Learning. Das Image ist für die
NVIDIA GB10 (Blackwell, Compute Capability 12.1), Ubuntu 24.04 und CUDA 13
gebaut. Der Immich-Anwendungscode wird unverändert aus dem Release-Tag kopiert.

## Versionen

| Komponente | Version |
|---|---|
| Immich | **v4.0.0** (Commit `5442733f593aea9b5e826e476fc23ec2e21408da`) |
| Basisimage | `nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04`, ARM64 |
| CUDA / cuDNN im Basisimage | CUDA 13.0 / cuDNN 9.12 |
| ONNX Runtime | **onnxruntime-gpu 1.32.0**, offizielles `manylinux_2_34_aarch64`-Wheel |
| Python | Ubuntu 24.04, Python 3.12 |
| Image-Tags | `ghcr.io/alex10000121/immich-ml-spark:v4.0.0`, `ghcr.io/alex10000121/immich-ml-spark:latest` |

Die übrigen Python-Pakete werden mit `uv sync --frozen` aus der `uv.lock` des
Immich-Tags installiert. Nur das CUDA-Extra wird ersetzt: Das offizielle
Immich-v4.0.0-Image verwendet ORT 1.27/CUDA 12.2 und nur x86_64-GPU-Wheels.
ORT 1.32.0 liefert das benötigte ARM64-Wheel und unterstützt NVIDIA-SoC-GPUs.
Kein ORT-Source-Build ist für diesen Test nötig.

## Build

Voraussetzung: Docker mit NVIDIA Container Toolkit und Zugriff auf den
Host-Docker-Socket. In dieser Sandbox wird `sudo docker` verwendet.

```bash
cd /workspace/immich-ml
./build.sh                 # neueste stabile GitHub-Release
./build.sh v4.0.0          # ausdrücklich bestimmtes Tag
```

Das Skript klont `src/` am gewählten Tag, prüft einen sauberen Checkout und
baut für `linux/arm64`. Das Build-Protokoll liegt in `build.log`.
Bei einem anderen vorhandenen Tag in `src/` muss dieser Checkout erst
ausgewichen werden; das Skript löscht ihn nicht automatisch.

Das Image ist etwa 6,6 GB groß. Die Model-Cache liegt in `cache/`.

## Image von GHCR ziehen

Das Workflow **Build Immich ML ARM64 image** baut nativ auf `ubuntu-24.04-arm`
für `linux/arm64` und pusht nach GHCR. Auf der DGX Spark:

```bash
docker pull ghcr.io/alex10000121/immich-ml-spark:latest
# Optional eine konkrete Immich-Version:
docker pull ghcr.io/alex10000121/immich-ml-spark:v4.0.0
```

Das Paket muss unter **Settings → Packages → `immich-ml-spark` → Danger Zone →
Change visibility** auf **Public** stehen. Dann ist `docker pull` ohne Login
möglich. Der Workflow verwendet nur das automatische `GITHUB_TOKEN`.

Der Workflow kann manuell mit optionalem Immich-Tag gestartet werden. Ohne
Angabe wird das neueste stabile GitHub-Release verwendet. Ein wöchentlicher
Schedule vergleicht dieses Release mit den Tags im GHCR-Paket und überspringt
den Build, wenn die Version bereits veröffentlicht ist. Änderungen an
`Dockerfile` oder `build.sh` lösen ebenfalls einen Build aus. Der Smoke-Test
prüft auf dem ARM-Runner mit `DEVICE=cpu`, ob `/ping` `pong` liefert; ein CUDA-
Test ist dort nicht möglich.

Der CUDA-Test erfolgt auf der Spark selbst:

```bash
docker run --rm --gpus all ghcr.io/alex10000121/immich-ml-spark:latest \
  python verify-cuda.py
```

Zum Update das neue Release in Immich installieren, `docker pull` der
versionsgebundenen GHCR-Tags ausführen und den Compose-Stack aktualisieren.
`latest` wird mit jedem erfolgreichen Build ebenfalls aktualisiert. Vor dem
produktiven Umschalten Provider, Logs, `/ping` und `/predict` testen.

## Test (Port 2285)

Der Testcontainer verwendet den **Host-Pfad** für den Cache:

```bash
sudo docker run -d --name immich-ml-spark-test-v4 \
  --platform linux/arm64 --gpus all \
  -e DEVICE=cuda \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e MACHINE_LEARNING_LOG_LEVEL=debug \
  -e MACHINE_LEARNING_WORKERS=1 \
  -p 2285:3003 \
  -v /opt/docker/immich-ml/cache:/cache \
  immich-ml-spark:v4.0.0
```

Prüfungen:

```bash
curl http://localhost:2285/ping
sudo docker logs immich-ml-spark-test-v4
sudo docker exec immich-ml-spark-test-v4 \
  /opt/venv/bin/python -c 'import onnxruntime as o; print(o.get_available_providers())'
sudo docker exec immich-ml-spark-test-v4 nvidia-smi
```

Ergebnis am 2026-12-19:

- `GET /ping`: **200 `pong`**
- `get_available_providers()`: **`['CUDAExecutionProvider', 'CPUExecutionProvider']`**
- Container-Log: `Setting execution providers to ['CUDAExecutionProvider', 'CPUExecutionProvider']`
- CLIP-Text `/predict` mit `ViT-B-32__openai`: **HTTP 200**, 512 finite Embedding-Werte
- CLIP-Bild `/predict` mit demselben Modell: **HTTP 200**, 512 finite Embedding-Werte
- Minimale ONNX-`Add`-Inferenz: CUDA-Session, Ergebnis `[4.0, 6.0]`
- `nvidia-smi`: Testcontainer **332–381 MiB** GPU-Speicher; während der ersten
  CLIP-Textinferenz **96 % GPU-Last** gemessen

Der Entrypoint bricht beim Start ab, wenn `CUDAExecutionProvider` im
Container nicht verfügbar ist. Ein stiller CPU-Fallback wird so verhindert.

## Portainer / Compose

`docker-compose.yml` ist bewusst **nicht deployed**. Sie verwendet:

- Image `ghcr.io/alex10000121/immich-ml-spark:latest`
- Port **2284:3003**
- externes Netzwerk `ai_network`
- NVIDIA Runtime und `DEVICE=cuda`
- Cache `/opt/docker/immich-ml/cache:/cache`
- `restart: unless-stopped` und Healthcheck

In Portainer das Compose-Feld mit dem Inhalt der Datei einfügen und den Stack
deployen. Vorher das GHCR-Image auf dem Host ziehen und
`/opt/docker/immich-ml/cache` anlegen. Port 2284 muss auf dem Spark frei sein.

Anschließend auf dem Immich-Server (UGREEN-NAS) unter
**Administration → Einstellungen → Machine Learning** die URL setzen:

```text
http://<IP-des-DGX-Spark>:2284
```

Der alte ML-Container soll erst nach erfolgreichem Test entfernt werden.

## Update auf ein neues Immich-Release

1. Neueste stabile Version mit der GitHub-API prüfen:

   ```bash
   curl -fsSL https://api.github.com/repos/immich-app/immich/releases/latest \
     | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["tag_name"], "prerelease=", r["prerelease"])'
   ```

2. Server und ML-Version müssen zusammenpassen. Das neue Tag in Immich auf dem
   Server installieren und den Workflow mit diesem Tag starten.
3. Die GHCR-Tags `:<version>` und `:latest` mit `docker pull` auf dem Spark
   aktualisieren.
4. Neuen Stack auf einem freien Testport starten und Provider, Logs, `/ping`
   sowie `/predict` prüfen. Erst danach den produktiven Stack umschalten.
5. `latest` wird mit jedem erfolgreichen Build aktualisiert; für Portainer ist
   der versionsgebundene Tag empfohlen.

## Bekannte Probleme und Hinweise

- **Nur ARM64/CUDA 13 getestet:** Das Image ist nicht für AMD64, Jetson/L4T,
  ältere Treiber oder CUDA 12 ausgelegt.
- **ORT-Warnung `No registered plugin EP device found`:** Diese Warnung von
  ORT 1.32 kann auftreten. Die anschließenden Sessions verwenden nachweislich
  `CUDAExecutionProvider`; sie ist kein CPU-Fallback.
- **memcpy-Hinweis:** ORT fügt für einige Graphen CUDA-Memcpy-Knoten hinzu.
  Das kann die Performance beeinflussen; die gemessene CLIP-Inferenz funktionierte.
- **Erster Modell-Download:** Hugging Face lädt Modelle beim ersten Request.
  Der Cache muss dauerhaft und schreibbar sein. Ein `HF_TOKEN` ist optional;
  keine Tokens werden in diesen Dateien gespeichert.
- **Host-Port aus Sandbox:** `localhost:2285` war aus dem Sandbox-Netz nicht
  erreichbar, `host.docker.internal:2285` und die Host-IP funktionierten.
  Auf dem Spark selbst sollte `localhost:2285` gelten.
- **Bildschirmausgabe:** `nvidia-smi` kann die GPU-Last kurzzeitig als 0 %
  melden. Speicherbelegung und Provider-/Inferenznachweise sind daher zusammen
  zu bewerten.
- **Keine TensorRT-RTX-Optimierung:** Sie ist in Immichs CUDA-Extra nur für
  x86_64 vorgesehen und wurde nicht installiert.

## Quellen

- Immich v4.0.0: https://github.com/immich-app/immich/releases/tag/v4.0.0
- Immich ARM64-CUDA-Diskussion: https://github.com/immich-app/immich/discussions/10647
- NVIDIA-Foren-Immich/GB10: https://forums.developer.nvidia.com/t/immich-picture-library-alternative-to-google-photos-icloud-photos/366957
- ONNX Runtime 1.32.0: https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0
- PyPI `onnxruntime-gpu` 1.32.0: https://pypi.org/project/onnxruntime-gpu/1.32.0/#files
