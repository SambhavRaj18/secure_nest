<div align="center">

# Secure Nest
### Edge AI–Powered Physical Security & Command Center

**Computer Vision • Embedded IoT • Real-Time Monitoring**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-111827?style=for-the-badge)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask)
![Firebase](https://img.shields.io/badge/Firebase-FFCA28?style=for-the-badge&logo=firebase&logoColor=black)
![ESP32](https://img.shields.io/badge/ESP32-E7352C?style=for-the-badge&logo=espressif&logoColor=white)

[Overview](#overview) • [Architecture](#system-architecture) • [AI Pipeline](#computer-vision-pipeline) • [Setup](#getting-started) • [Roadmap](#roadmap)

</div>

---

## Overview

Secure Nest is an edge-computing security prototype combining facial recognition, physical door control, tamper detection and a web-based command center. Camera frames are processed locally, while Firebase Realtime Database coordinates lightweight commands between a Python backend and an ESP32.

The project demonstrates the integration of computer vision, embedded systems and full-stack development into a human-supervised access management system.

## Problem & solution

Conventional locks offer limited visibility into visitor activity and physical tampering. Cloud-centric vision systems can introduce bandwidth, privacy and connectivity concerns. Secure Nest separates local visual intelligence from cloud device messaging. Recognized visitors generate notifications rather than automatically unlocking the door; an administrator retains control of the actuator.

## Core capabilities

| Capability | Description |
| --- | --- |
| Face detection | YOLOv8 locates faces in live webcam frames. |
| Face identification | LBPH compares grayscale face crops with enrolled identities. |
| Visitor notification | Recognized visitors trigger a dashboard event and three audible beeps. |
| Manual access control | The command center sends unlock requests through Flask and Firebase. |
| Automatic relocking | The documented firmware relocks after ten seconds. |
| Tamper detection | An SW420 vibration sensor triggers a local alarm and dashboard warning. |
| Live monitoring | The dashboard displays local video and hardware status. |
| Event logging | Recognized visitor events are recorded locally. |

## System architecture

```mermaid
flowchart LR
    CAM[Webcam] --> YOLO[YOLOv8 detection]
    YOLO --> LBPH[LBPH recognition]
    LBPH --> API[Python / Flask backend]
    CAM --> API
    API --> LOG[Local event log]
    UI[Web command center] <-->|Video and API requests| API
    API <-->|Commands and status| DB[(Firebase RTDB)]
    DB <--> MCU[ESP32]
    SENSOR[SW420 vibration sensor] --> MCU
    MCU --> SERVO[Servo actuator]
    MCU --> BUZZER[Piezo buzzer]
```

| Layer | Responsibility |
| --- | --- |
| Edge intelligence | Camera acquisition, detection and recognition |
| Backend | Flask endpoints, streaming and device coordination |
| Cloud messaging | Firebase command and status exchange |
| Embedded control | Sensor input, actuator control and audible alerts |
| Presentation | HTML, CSS and JavaScript command center |

## Computer vision pipeline

```mermaid
flowchart TD
    A[Capture frame] --> B[YOLOv8 face detection]
    B --> C[Crop detected face]
    C --> D[Convert to grayscale]
    D --> E[LBPH identity prediction]
    E --> F{Distance below threshold?}
    F -->|Yes| G[Recognized visitor event]
    F -->|No| H[No known identity confirmed]
    G --> I[Log event and notify dashboard]
    I --> J[Send notify_known command]
    J --> K[Audible notification]
```

- **Detection:** The YOLOv8 face model (`face.pt`) locates faces.
- **Recognition:** Local Binary Patterns Histograms represent local image texture and compare faces with enrolled examples. A lower distance indicates a closer match, not a calibrated identity probability.
- **Decision:** A threshold separates accepted matches from unconfirmed identities. Recognition alone does not authorize entry.

### Data science considerations

Representative enrollment data should cover different lighting, expressions and viewing angles. Thresholds should be evaluated on separate validation images. Relevant metrics include precision, recall, false acceptance rate, false rejection rate and inference latency. No measured accuracy or latency benchmark is claimed.

## Operational workflows

| Scenario | System response |
| --- | --- |
| Recognized visitor | Recognition → local log and dashboard notification → Firebase `notify_known` → three beeps → return to `locked`. |
| Administrator unlock | Dashboard → Flask → Firebase `unlocked` → ESP32 rotates servo 90 degrees → relocks after ten seconds. |
| Physical tampering | SW420 vibration detection → local buzzer alarm → Firebase tamper alert → dashboard warning. |

## Technology stack

| Technology | Application |
| --- | --- |
| Python | Vision and backend orchestration |
| Ultralytics YOLOv8 | Face detection |
| OpenCV / LBPH | Image processing and identification |
| Flask | Local web server and API |
| Firebase Realtime Database | Device messaging |
| HTML, CSS, JavaScript | Responsive command center |
| ESP32 / Arduino C++ | Embedded firmware |

## Hardware components

| Component | Purpose |
| --- | --- |
| ESP32 | Wi-Fi-enabled controller |
| Webcam | Video acquisition |
| Servo motor | Prototype locking actuator |
| SW420 vibration sensor | Tamper sensing |
| Piezo buzzer | Visitor notifications and alarms |
| Suitable power supply | Controller and actuator power |

## Getting started

### Prerequisites

- Python environment with Flask, Ultralytics, OpenCV contrib and the Firebase client required by the backend.
- Arduino IDE with ESP32 board support and firmware dependencies.
- Firebase Realtime Database with appropriately restricted access.
- Compatible face model weights, enrolled face data and the listed hardware.

### Setup checklist

1. Clone the repository.

   ```bash
   git clone https://github.com/SambhavRaj18/secure_nest.git
   cd secure_nest
   ```

2. Create an isolated Python environment and install backend dependencies.
3. Configure Firebase credentials locally; never commit secrets.
4. Prepare face detection weights and enrollment data.
5. Wire hardware according to firmware pin assignments and electrical ratings.
6. Configure and upload ESP32 firmware.
7. Launch the Flask application and open its configured dashboard.
8. Test notifications, manual control, relocking and tamper alerts in a supervised environment.

Exact dependency versions, entry-point commands and pin assignments should be checked against the source before deployment.

## Security, privacy & limitations

- Local processing reduces the need to transmit camera footage to cloud services.
- Firebase messaging requires connectivity and correctly configured access rules.
- Flask is an intermediary, not a guarantee of authentication or firewall protection.
- Biometric enrollment data should be protected and collected with consent.
- LBPH alone does not provide reliable liveness detection or spoof resistance.
- Vibration sensors may produce false alarms; a servo-based prototype is not a certified security lock.

Secure Nest is an engineering prototype, not a production-certified access control product.

## Validation checklist

| Test | Expected behavior |
| --- | --- |
| Enrolled face | Notification without automatic unlocking |
| Unrecognized face | No accepted known identity |
| Manual unlock | Actuator responds and relocks |
| Vibration event | Local alarm and dashboard warning |
| Network interruption | Safe failure behavior evaluated |
| Repeated requests | No unintended actuator state changes |

These are proposed acceptance tests, not reported test results.

## Roadmap

- Liveness detection and stronger biometric verification.
- Role-based dashboard access and authenticated commands.
- Structured audit logs and event analytics.
- Recognition accuracy and latency benchmarks.
- Offline-safe behavior and hardware reliability improvements.
- Multi-device management and deployment documentation.

## Author

**Sambhav Raj** — AI, computer vision and IoT project portfolio.

---

<div align="center">

**Secure Nest — Local intelligence. Connected monitoring. Human-controlled access.**

</div>
