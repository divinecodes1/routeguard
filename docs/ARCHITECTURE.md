# PiCar OS architecture

## System overview

```mermaid
flowchart TB
    subgraph PHONE["Phone - browser app"]
        UI["Drive · Autopilot · AI chat & voice<br/>Map · Record · Mission · Garage"]
    end

    subgraph SERVER["server.py - Flask :8080 / :8443"]
        API["REST API<br/>Host allowlist · 1 MiB body cap · CSRF on POST<br/>PIN + lockout (E-stop on exempt) · 400 on bad/NaN input"]
        SET["settings.py<br/>validated, atomic writes"]
        SEC["secrets.py<br/>data/secrets.json, write-only"]
    end

    subgraph AI["Deliberative layer - slow, may use cloud"]
        AGENT["agent.py<br/>Claude tool use, offline parser, memory"]
        AZB["azure_brain.py<br/>Azure OpenAI driver agent"]
        SCOUT["scout.py<br/>exploration + report"]
        VLA["vla.py<br/>camera + goal → action chunks"]
        RG["routeguard/<br/>tracker → mission → decide A/B/C"]
        TEL["teleop_recorder.py<br/>10 Hz episodes"]
    end

    subgraph CONTROL["brain.py - control loop 20 Hz"]
        SENSE["Sense"] --> MODE["mode.step()<br/>modes.py: manual, explore, line, lane,<br/>follow, navigate, agent, VLA, RouteGuard"]
        MODE --> S1["1 Traffic rules"]
        S1 --> S2["2 Collision guard<br/>stop dist + TTC"]
        S2 --> S3["3 Edge guard"]
        S3 --> S4["4 Sonar-health guard"]
        S4 --> S5["5 E-STOP"]
        S5 --> ACT["hw.drive()"]
        ACT --> BEAT["watchdog.b / Air530 / sim"]
    end
eat()"]
    end

    subgraph DRIVERS["Device layer - threads"]
        HW["hardware.py<br/>Picarx, I2C lock, sonar thread,<br/>moving flag, NaN → stop"]
        CAM["camera.py<br/>front IMX500, rear OV5647<br/>stale > 2 s → None"]
        PER["perception.py<br/>objects, lane, face, colour,<br/>thermal governor"]
        BAT["battery.py<br/>SoC, charging detection"]
        GPS["gps.py<br/>phone
    subgraph HWL["Hardware"]
        HAT["Robot HAT MCU<br/>PWM - keeps last speed!"]
        MOT["Motors + servos"]
        SNS["Ultrasonic · grayscale ·<br/>cameras · mic/speaker · battery"]
    end

    subgraph CLOUD["Cloud"]
        AOAI["Azure OpenAI<br/>picar-vla · gpt-6.1-terra"]
        ASP["Azure Speech / Vision"]
        GW["RouteGuard gateway<br/>FastAPI + fusion MLP"]
        CLA["Anthropic Claude API"]
    end

    UI -- "MJPEG + JSON state" --- API
    UI -- "drive / look / estop / GPS / voice" --> API
    API --> SET
    API --> SEC
    API --> AI
    API -- "manual_drive / set_estop / set_mode" --> CONTROL

    AGENT & AZB & SCOUT & VLA & RG -- "Brain API, validated" --> MODE
    TEL -. "reads state + frames" .-> CONTROL

    SENSE --- HW
    SENSE --- PER
    SENSE --- BAT
    SENSE --- GPS
    PER --- CAM
    ACT --> HW
    HW -- "I2C" --> HAT
    HAT --> MOT
    HW --- SNS
    CAM --- SNS

    AGENT --> CLA
    AZB --> AOAI
    VLA --> AOAI
    AGENT --> ASP
    RG --> GW
```

## Motor fail-safe

```mermaid
flowchart LR
    LOOP["Control loop tick OK"] -- "beat" --> WD["LoopWatchdog<br/>failsafe.py"]
    WD -- "no beat 1.5 s while moving<br/>or 8 s any time" --> RST["Reset HAT MCU via GPIO"]
    RST --> EXIT["os._exit 70"]

    LOOP -- "WATCHDOG=1" --> SD["systemd<br/>WatchdogSec=10"]
    SD -- "process frozen" --> KILL["kill PiCar OS"]

    EXIT --> POST["ExecStopPost<br/>tools/motor_stop.py"]
    KILL --> POST
    CRASH["Crash / kill / stop"] --> POST
    POST --> RST2["Reset HAT MCU"] --> RESTART["systemd restart"]

    BOOT["Brownout reboot"] --> BOOTSVC["picar-motor-stop.service"] --> RST3["Reset HAT MCU"]
```

## One control tick

```mermaid
sequenceDiagram
    participant P as Phone / AI
    participant B as Brain 20 Hz
    participant M as Mode
    participant S as Safety layers
    participant H as Hardware
    participant W as Watchdog

    P->>B: manual_drive / agent_maneuver (clamped, NaN → 0)
    loop every 50 ms
        B->>H: read sonar, grayscale, battery
        B->>M: step(sensors)
        M-->>B: Command(speed, steer, pan, tilt)
        B->>S: traffic → collision → edge → sonar → E-stop
        S-->>B: safe Command (+ intervention reason)
        B->>H: drive(speed, steer)
        B->>W: beat()
    end
    Note over B,H: on any error: hw.stop(), telemetry speed = 0
```
