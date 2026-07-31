# Secure Nest: Ultimate Command Center

**Project Overview & Architecture Summary**

Secure Nest is a smart, localized Edge-Computing physical security system. It combines Artificial Intelligence (AI) for facial recognition, Internet of Things (IoT) hardware for physical lock control, and a modern web dashboard for remote command and monitoring. 

Because it uses an **Edge Computing Architecture**, the heavy AI processing is done locally, ensuring zero latency, maximum privacy, and independence from expensive cloud servers.

---

## 1. Technologies Used

### Artificial Intelligence & Vision
* **OpenCV (Python):** Handles the live webcam video feed and image processing.
* **YOLOv8 (Ultralytics):** A highly advanced object detection model (`face.pt`) used to locate human faces instantly in a video frame.
* **LBPH (Local Binary Patterns Histograms):** The algorithm used to identify *who* the face belongs to by comparing the detected face against mathematical patterns of known faces.

### Internet of Things (IoT) Hardware
* **ESP32 Microcontroller:** The "brain" of the physical door. It connects to Wi-Fi to listen for commands.
* **Servo Motor:** Acts as the physical locking mechanism (actuator).
* **SW420 Vibration Sensor:** Detects physical tampering or forced entry attempts on the door.
* **Piezo Buzzer:** Provides audio feedback (e.g., alarm sirens for tampering, or distinct beeps for known visitors).
* **C++ / Arduino IDE:** The language used to program the ESP32.

### Backend & Cloud Infrastructure
* **Python Flask:** Acts as the local web server and API gateway. It hosts the dashboard and bridges the AI with the database.
* **Firebase Realtime Database:** The cloud-based message broker. It acts as the central hub where the Python backend and ESP32 hardware quickly exchange small command signals.

### Frontend Dashboard
* **HTML / CSS / Vanilla JavaScript:** Used to build a responsive, premium "Command Center" interface. It dynamically polls the Python API for live hardware data and streams the video directly from the local server.

---

## 2. Step-by-Step Workflow (How it Works)

The system runs on three parallel tracks (Threads) working together simultaneously:

### Scenario A: A Known Person Arrives at the Door (AI Flow)
1. **Detection:** The Python script continuously captures video from the webcam. The YOLOv8 model scans the frame and detects a face.
2. **Identification:** The face is cropped, converted to grayscale, and fed into the LBPH Recognizer. If the mathematical distance is below the threshold, it confirms the identity.
3. **Backend Command:** The Python script sees the match and updates the Firebase Realtime Database status to `notify_known`. It logs this event locally and pushes an alert to the dashboard.
4. **Hardware Execution:** The ESP32 sees the status change to `notify_known`. It triggers the physical buzzer to emit 3 distinct beeps, notifying the people inside, and immediately resets the database status back to `locked`.

### Scenario B: Physical Intrusion (Tamper Flow)
1. **Detection:** Someone tries to force the door open, triggering the SW420 vibration sensor attached to the ESP32.
2. **Hardware Action:** The ESP32 immediately turns on the physical buzzer to act as a loud siren.
3. **Cloud Alert:** The ESP32 pushes a tamper alert to the Firebase Database.
4. **Dashboard Response:** The Python server detects the tamper alert in Firebase and instantly flashes a red warning on the Command Center dashboard, letting the administrator know there is a breach.

### Scenario C: Manual Control (Dashboard Flow)
1. **User Action:** The administrator clicks the "Master Key" or "Unlock" button on the web dashboard.
2. **API Request:** The frontend JavaScript sends a direct API request to the local Python Flask server.
3. **Cloud Signal:** The Python server updates the Firebase Realtime Database status to `unlocked`.
4. **Hardware Execution:** The ESP32 reads the `unlocked` status, moves the servo motor 90 degrees to physically unlock the door, and then waits 10 seconds before automatically turning the servo back to securely lock the door again.

---

## 3. Why This Architecture? (The "Edge" Advantage)
* **Privacy:** Video streams are never sent to a cloud server; AI processing happens entirely on the local machine.
* **Security:** The system doesn't rely on unauthenticated Firebase web requests. The Python server acts as a secure firewall between the web interface and the physical hardware.
* **Speed:** Because AI and lock commanding happen on the local network (Intranet), response times are near-instantaneous.
