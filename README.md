# Disaster Response Sensor Intelligence & Mission-Planning Prototype

**VIT Vellore · Basic Multidisciplinary Project · 2026–2027**  
**Status: Student software prototype · simulation-focused · hardware integration not field-validated**

A Python software layer for a disaster-response concept involving an aerial drone and a ground robot. It receives sensor readings and telemetry, validates data quality, combines environmental readings, classifies situation priority, and can produce an advisory return path from a recorded position trail.

The current repository focuses on the software intelligence and decision-support layer. It is not a deployed rescue system and does not autonomously control a drone or rover.

## What the software currently does

- **Sensor packet validation:** checks packet structure, sensor names, numeric values, timestamps, and sequence ordering.
- **Data-quality checks:** marks readings as valid, missing, invalid, or stale before using them.
- **Sensor assessment:** evaluates gas level, temperature, and distance readings for hazards and nearby obstacles.
- **Priority classification:** uses Decision Tree models to produce `LOW`, `MEDIUM`, or `HIGH` priority assessments.
- **Rule-based safety floor:** prevents the ML result from lowering the priority below the configured rule-based assessment.
- **Trend-aware features:** the v2 model also uses rates of change and freshness-related features.
- **Mission-state logic:** a `MissionController` combines assessments, position history, and retreat conditions.
- **Return-path planning:** records timestamped positions and calculates reverse waypoints, distance, and bearing.
- **UDP input:** receives JSON sensor packets and returns structured JSON assessments.
- **Drone telemetry parsing:** parses MAVLink attitude, GPS position, and battery status. The bundled portfolio version is advisory/simulation-only and sends no vehicle movement commands.

## Architecture

```text
Sensor readings / JSON packets                 Drone telemetry
             |                                       |
             v                                       v
     UDP packet receiver                    Read-only MAVLink parser
             |                                       |
             v                                       v
      Packet validation                       GPS position tracker
             |                                       |
             v                                       |
       Data-quality checks                           |
             |                                       |
             v                                       |
        Sensor assessment                            |
             |                                       |
             v                                       |
     ML priority + rule floor                        |
             |                                       |
             +-------------------+-------------------+
                                 |
                                 v
                        Mission controller
                                 |
                                 v
                     Return-path planner
                                 |
                                 v
                  Advisory JSON / reverse waypoints
```

## Technology stack

| Technology | Use in this repository |
|---|---|
| Python | Core application and processing logic |
| scikit-learn | Decision Tree priority classifiers |
| Joblib | Saved model artifacts |
| pymavlink | Parsing read-only MAVLink telemetry and GPS updates |
| UDP / sockets | Receiving sensor packets |
| pytest | Automated tests |
| Mission Planner / SITL | Ground-control and simulation tools referenced in the project workflow |

## Repository layout

```text
01_Disaster_Rescue_Intelligence/
├── drone/
│   ├── drone_status.py
│   ├── gps_tracker.py
│   └── live_telemetry.py
├── intelligence/
│   ├── backtrack.py
│   ├── backtrack_demo.py
│   ├── data_validator.py
│   ├── features.py
│   ├── labels.py
│   ├── mission_controller.py
│   ├── pipeline.py
│   ├── priority_model.py
│   ├── process_packet.py
│   ├── rules.py
│   ├── scenarios.py
│   ├── sensor_fusion.py
│   ├── sensor_packet.py
│   ├── stream_processor.py
│   ├── train_priority_model.py
│   ├── train_priority_model_v2.py
│   ├── udp_receiver.py
│   ├── priority_model.joblib
│   └── priority_model_v2.joblib
├── tests/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Verified development environment

The repository's automated tests and model artifacts were checked with:

- Python 3.13.5
- scikit-learn 1.8.0
- joblib 1.5.3
- pytest 9.0.2

These versions are pinned in `requirements.txt` to keep the saved Decision Tree models compatible with the tested scikit-learn version. The `pymavlink` dependency is included for optional MAVLink telemetry connections; physical autopilot communication has not been validated as part of this verification.

## Run locally

### 1. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the end-to-end simulated return-path demonstration

```bash
python -m intelligence.backtrack_demo
```

The demonstration sends synthetic sensor readings through the actual processing, model, mission-controller, and return-path-planning modules. It checks that a high-priority assessment triggers a retreat plan and that the simulated reverse path reaches its recorded starting point.

### 4. Run the JSON sensor-processing interface

```bash
python -m intelligence.stream_processor
```

Paste one JSON packet per line. Type `exit` to stop. The expected packet structure is:

```json
{
  "sequence": 1,
  "timestamp": 123.0,
  "sensors": {
    "gas_level": 450,
    "temperature": 30.0,
    "distance": 15.0
  },
  "sensor_timestamps": {
    "gas_level": 123.0,
    "temperature": 123.0,
    "distance": 123.0
  }
}
```

The timestamps must be valid for the process's monotonic clock. For a repeatable demonstration without manually creating timestamps, use `python -m intelligence.backtrack_demo`.

### 5. Run the UDP receiver

Terminal 1:

```bash
python -m intelligence.udp_receiver --host 127.0.0.1 --port 5005 --model v1
```

Terminal 2:

```bash
python -m tests.send_udp_test_packet
```

The receiver accepts JSON sensor packets over UDP. A packet may include a `position` object with `latitude` and `longitude` so the mission controller can build an advisory reverse path. This receiver prints recommendations only; it does not send movement commands to a vehicle.

### 6. Run automated tests

```bash
python -m pytest -q
```

The GPS stream-request unit test uses a small mocked MAVLink module, so it runs even when `pymavlink` is not installed. Actual MAVLink connection support still requires the `pymavlink` dependency from `requirements.txt` and a separately configured autopilot or simulator connection.

## Machine-learning approach

The project contains two Decision Tree model artifacts:

- **v1:** uses current sensor levels, data-quality counts, obstacle/hazard flags, and optional person-detection metadata.
- **v2:** adds trend and freshness features and is used by the dedicated backtracking demonstration.

The models were trained using **synthetic project-generated data**, not a verified dataset collected from disaster locations. Any reported held-out metrics are measurements on that synthetic dataset only; they are not evidence of real-world hazard-detection accuracy or rescue performance. The person-detection fields are inputs to the decision pipeline; this repository does not contain an image-recognition model that detects people from camera footage.

The rule-based assessment is retained as a floor. The ML model may raise the reported priority, but it cannot lower it below the rule-based priority. All classifications are advisory.

## Current implementation status and limitations

- Sensor packet validation, data-quality checks, sensor assessment, priority classification, UDP handling, mission-state logic, and reverse-waypoint planning are implemented in Python.
- The backtracking demonstration uses synthetic sensor readings and simulated coordinates. Its successful run demonstrates software logic, not real vehicle navigation.
- MAVLink telemetry parsing is implemented, but successful communication with a physical drone has not been established by the included demonstration.
- The rover's physical navigation and waypoint-following integration are not included in this software repository.
- No real disaster-site dataset, field validation, obstacle-avoidance system, or safety certification is included.
- The return path is a mathematical waypoint plan. It does not account for terrain, obstacles, weather, vehicle dynamics, or communications failures beyond the checks implemented in the code.

This repository is a student prototype for software development and simulation. It must not be used as a real-world rescue or vehicle-control system.

## Project and contribution scope

This repository is part of a collaborative multidisciplinary project. It contains the Python sensor-processing, data-validation, priority-classification, mission decision-support, telemetry-parsing, and simulation code described above. Individual contributions should be stated separately and accurately in any application: distinguish code personally written, code co-developed with teammates, and components integrated from existing project work. Do not claim team members' work as an individual contribution.

**Academic context:** Multidisciplinary student project · Vellore Institute of Technology (VIT), Vellore · Academic Year 2026–2027.
